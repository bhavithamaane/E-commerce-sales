"""Automated tests for data constraints, structures, algorithms, analytics, and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.algorithms import binary_search_product, quick_sort_products, sort_products_by_id
from src.analytics import (
    DataValidationError,
    append_product,
    append_sales_transaction,
    compute_category_revenue,
    compute_kpis,
    compute_monthly_trends,
    compute_product_performance,
    filter_sales,
    get_pending_orders_records,
    load_and_validate_data,
    recommend_products,
    update_order_status,
    validate_datasets,
)
from src.auth import authenticate_user, register_customer
from src.charts import (
    plot_category_revenue,
    plot_monthly_sales_trends,
    plot_top_products,
)
from src.data_structures import PendingOrderQueue, RecentlyViewedStack


ROOT_DIR = Path(__file__).resolve().parent.parent
PRODUCTS_CSV = ROOT_DIR / "data" / "products.csv"
SALES_CSV = ROOT_DIR / "data" / "sales.csv"


def test_generated_datasets_satisfy_all_constraints():
    products_df, sales_df, summary = load_and_validate_data(PRODUCTS_CSV, SALES_CSV)

    assert summary.all_constraints_passed is True
    assert len(sales_df) >= 500
    assert products_df["product_id"].is_unique
    assert (sales_df["quantity"] > 0).all()
    assert (sales_df["unit_price"] >= 0).all()
    assert (products_df["unit_price"] >= 0).all()
    assert summary.cancelled_orders_count > 0
    assert summary.pending_orders_count > 0


def test_validation_rejects_constraint_violations():
    products_df, sales_df, _ = load_and_validate_data(PRODUCTS_CSV, SALES_CSV)

    # Fewer than 500 rows
    with pytest.raises(DataValidationError, match="Minimum 500"):
        validate_datasets(products_df, sales_df.head(100), min_transactions=500)

    # Duplicate product_id
    dup_products = pd.concat([products_df, products_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="unique"):
        validate_datasets(dup_products, sales_df)

    # Quantity <= 0
    bad_qty_sales = sales_df.copy()
    bad_qty_sales.loc[0, "quantity"] = 0
    with pytest.raises(DataValidationError, match="greater than zero"):
        validate_datasets(products_df, bad_qty_sales)

    # Negative sales price
    bad_price_sales = sales_df.copy()
    bad_price_sales.loc[0, "unit_price"] = -5.0
    with pytest.raises(DataValidationError, match="negative"):
        validate_datasets(products_df, bad_price_sales)


def test_recently_viewed_stack_lifo():
    stack = RecentlyViewedStack(max_size=3, deduplicate=False)
    assert stack.is_empty()
    assert stack.peek() is None

    stack.push("P1001")
    stack.push("P1002")
    stack.push("P1003")
    assert stack.size() == 3
    assert stack.peek() == "P1003"
    assert stack.to_list() == ["P1003", "P1002", "P1001"]

    # Exceeding max_size drops oldest bottom item
    stack.push("P1004")
    assert stack.to_list() == ["P1004", "P1003", "P1002"]

    assert stack.pop() == "P1004"
    assert stack.pop() == "P1003"
    assert stack.pop() == "P1002"
    assert stack.is_empty()

    with pytest.raises(IndexError):
        stack.pop()


def test_recently_viewed_stack_deduplicate():
    stack = RecentlyViewedStack(max_size=5, deduplicate=True)
    stack.push({"product_id": "P1001"})
    stack.push({"product_id": "P1002"})
    stack.push({"product_id": "P1001"})
    assert [x["product_id"] for x in stack.to_list()] == ["P1001", "P1002"]


def test_pending_order_queue_fifo():
    queue = PendingOrderQueue(["ORD-1", "ORD-2"])
    assert queue.size() == 2
    assert queue.peek() == "ORD-1"

    queue.enqueue("ORD-3")
    assert queue.to_list() == ["ORD-1", "ORD-2", "ORD-3"]
    assert queue.dequeue() == "ORD-1"
    assert queue.dequeue() == "ORD-2"
    assert queue.dequeue() == "ORD-3"
    assert queue.is_empty()

    with pytest.raises(IndexError):
        queue.dequeue()


def test_binary_search_product():
    catalog = [
        {"product_id": "P1010", "name": "B"},
        {"product_id": "P1001", "name": "A"},
        {"product_id": "P1040", "name": "D"},
        {"product_id": "P1020", "name": "C"},
    ]
    sorted_catalog = sort_products_by_id(catalog)

    idx, item = binary_search_product(sorted_catalog, "p1020")
    assert idx == 2
    assert item is not None and item["name"] == "C"

    idx_first, item_first = binary_search_product(sorted_catalog, "P1001")
    assert idx_first == 0
    assert item_first is not None and item_first["name"] == "A"

    idx_missing, item_missing = binary_search_product(sorted_catalog, "P9999")
    assert idx_missing == -1
    assert item_missing is None


def test_quick_sort_products():
    records = [
        {"product_id": "P1001", "total_revenue": 250.0, "units_sold": 5},
        {"product_id": "P1002", "total_revenue": 900.0, "units_sold": 3},
        {"product_id": "P1003", "total_revenue": 250.0, "units_sold": 8},
        {"product_id": "P1004", "total_revenue": 120.0, "units_sold": 10},
    ]

    by_rev = quick_sort_products(records, key="total_revenue", reverse=True)
    assert [r["product_id"] for r in by_rev] == ["P1002", "P1001", "P1003", "P1004"]

    by_units_asc = quick_sort_products(records, key="units_sold", reverse=False)
    assert [r["product_id"] for r in by_units_asc] == ["P1002", "P1001", "P1003", "P1004"]


def test_kpis_exclude_cancelled_orders_and_compute_aov_growth():
    synthetic = pd.DataFrame(
        [
            {
                "transaction_id": "TX-1",
                "order_id": "ORD-1",
                "customer_id": "C1",
                "product_id": "P1001",
                "order_date": pd.Timestamp("2026-01-10"),
                "order_month": "2026-01",
                "quantity": 2,
                "unit_price": 50.0,
                "line_revenue": 100.0,
                "order_status": "Completed",
                "category": "Electronics",
            },
            {
                "transaction_id": "TX-2",
                "order_id": "ORD-2",
                "customer_id": "C2",
                "product_id": "P1002",
                "order_date": pd.Timestamp("2026-02-15"),
                "order_month": "2026-02",
                "quantity": 1,
                "unit_price": 150.0,
                "line_revenue": 150.0,
                "order_status": "Completed",
                "category": "Electronics",
            },
            {
                "transaction_id": "TX-3",
                "order_id": "ORD-3",
                "customer_id": "C3",
                "product_id": "P1003",
                "order_date": pd.Timestamp("2026-02-18"),
                "order_month": "2026-02",
                "quantity": 5,
                "unit_price": 200.0,
                "line_revenue": 1000.0,
                "order_status": "Cancelled",
                "category": "Electronics",
            },
            {
                "transaction_id": "TX-4",
                "order_id": "ORD-4",
                "customer_id": "C4",
                "product_id": "P1004",
                "order_date": pd.Timestamp("2026-02-20"),
                "order_month": "2026-02",
                "quantity": 1,
                "unit_price": 80.0,
                "line_revenue": 80.0,
                "order_status": "Pending",
                "category": "Electronics",
            },
        ]
    )

    kpis = compute_kpis(synthetic)
    assert kpis["total_completed_revenue"] == 250.0
    assert kpis["total_units_sold"] == 3
    assert kpis["total_completed_orders"] == 2
    assert kpis["average_order_value"] == 125.0
    assert kpis["latest_mom_growth_pct"] == 50.0
    assert kpis["cancelled_revenue_excluded"] == 1000.0
    assert kpis["pending_revenue"] == 80.0


def test_analytics_outputs_and_charts_end_to_end():
    products_df, sales_df, _ = load_and_validate_data(PRODUCTS_CSV, SALES_CSV)

    filtered = filter_sales(sales_df, categories=["Electronics", "Fashion"])
    assert set(filtered["category"].unique()).issubset({"Electronics", "Fashion"})

    perf_df = compute_product_performance(products_df, sales_df)
    assert len(perf_df) == len(products_df)
    assert perf_df["total_revenue"].is_monotonic_decreasing

    cat_df = compute_category_revenue(sales_df)
    assert pytest.approx(cat_df["revenue_share_pct"].sum(), abs=0.2) == 100.0

    monthly_df = compute_monthly_trends(sales_df)
    assert len(monthly_df) == 12

    pending_records = get_pending_orders_records(sales_df)
    assert len(pending_records) > 0

    recs = recommend_products(products_df, sales_df, target_product_id="P1001", top_n=5)
    assert len(recs) == 5
    assert "P1001" not in recs["product_id"].tolist()

    # Verify Matplotlib chart builders produce valid Figures
    figs = [
        plot_monthly_sales_trends(monthly_df),
        plot_category_revenue(cat_df),
        plot_top_products(perf_df.head(10)),
        plot_monthly_sales_trends(monthly_df.iloc[0:0]),
        plot_category_revenue(cat_df.iloc[0:0]),
        plot_top_products(perf_df.iloc[0:0]),
    ]
    for fig in figs:
        assert fig is not None
        plt.close(fig)


def test_authentication_and_customer_registration(tmp_path: Path):
    users_file = tmp_path / "users.json"

    # Admin login succeeds for admin, fails for customer portal
    ok, session, _ = authenticate_user(users_file, "admin", "admin123", expected_role="admin")
    assert ok is True
    assert session is not None and session.role == "admin"

    ok_cross, _, _ = authenticate_user(users_file, "admin", "admin123", expected_role="customer")
    assert ok_cross is False

    # Customer login succeeds
    ok_cust, cust_session, _ = authenticate_user(users_file, "customer", "cust123", expected_role="customer")
    assert ok_cust is True
    assert cust_session is not None and cust_session.customer_id == "C2001"

    # Wrong password rejected
    ok_bad, _, _ = authenticate_user(users_file, "customer", "wrongpass", expected_role="customer")
    assert ok_bad is False

    # Register new customer
    ok_reg, reg_session, _ = register_customer(users_file, "jordan", "pass1234", "Jordan Lee")
    assert ok_reg is True
    assert reg_session is not None and reg_session.customer_id == "C2201"

    ok_login_new, _, _ = authenticate_user(users_file, "jordan", "pass1234", expected_role="customer")
    assert ok_login_new is True


def test_append_product_order_and_status_update(tmp_path: Path):
    products_tmp = tmp_path / "products.csv"
    sales_tmp = tmp_path / "sales.csv"
    products_tmp.write_text(PRODUCTS_CSV.read_text(encoding="utf-8"), encoding="utf-8")
    sales_tmp.write_text(SALES_CSV.read_text(encoding="utf-8"), encoding="utf-8")

    # Add valid product
    new_prod = append_product(
        products_tmp,
        product_id="P1999",
        product_name="Smart Desk Lamp",
        category="Electronics",
        unit_price=59.99,
        stock_quantity=25,
    )
    assert new_prod["product_id"] == "P1999"

    # Reject duplicate product ID
    with pytest.raises(DataValidationError, match="unique"):
        append_product(
            products_tmp,
            product_id="P1999",
            product_name="Duplicate Lamp",
            category="Electronics",
            unit_price=20.0,
            stock_quantity=5,
        )

    # Reject quantity <= 0 and negative price
    with pytest.raises(DataValidationError, match="greater than zero"):
        append_sales_transaction(sales_tmp, products_tmp, "C2001", "P1999", quantity=0)
    with pytest.raises(DataValidationError, match="negative"):
        append_sales_transaction(sales_tmp, products_tmp, "C2001", "P1999", quantity=1, unit_price=-10.0)

    # Append valid pending order and update to Completed
    tx = append_sales_transaction(
        sales_tmp,
        products_tmp,
        customer_id="C2001",
        product_id="P1999",
        quantity=2,
        order_status="Pending",
    )
    assert tx["order_status"] == "Pending"
    assert update_order_status(sales_tmp, tx["order_id"], "Completed") == 1
