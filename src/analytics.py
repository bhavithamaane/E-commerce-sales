"""Pandas + NumPy sales analytics, validation, and recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.algorithms import quick_sort_products


class DataValidationError(ValueError):
    """Raised when product or sales datasets violate required constraints."""


@dataclass(frozen=True)
class ValidationSummary:
    """Summary of dataset constraint checks."""

    total_transactions: int
    unique_products: int
    min_quantity: int
    min_unit_price: float
    completed_orders_count: int
    pending_orders_count: int
    cancelled_orders_count: int
    all_constraints_passed: bool


def validate_datasets(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    min_transactions: int = 500,
) -> ValidationSummary:
    """Validate all project constraints on loaded Pandas DataFrames."""
    required_product_cols = {"product_id", "product_name", "category", "unit_price"}
    required_sales_cols = {
        "transaction_id",
        "order_id",
        "customer_id",
        "product_id",
        "order_date",
        "quantity",
        "unit_price",
        "order_status",
    }

    missing_p = required_product_cols - set(products_df.columns)
    if missing_p:
        raise DataValidationError(f"Products dataset missing columns: {sorted(missing_p)}")

    missing_s = required_sales_cols - set(sales_df.columns)
    if missing_s:
        raise DataValidationError(f"Sales dataset missing columns: {sorted(missing_s)}")

    if len(sales_df) < min_transactions:
        raise DataValidationError(
            f"Minimum {min_transactions} sales transactions required, found {len(sales_df)}."
        )

    if products_df["product_id"].isna().any() or not products_df["product_id"].is_unique:
        raise DataValidationError("Product ID must be non-null and strictly unique.")

    if (products_df["unit_price"] < 0).any():
        raise DataValidationError("Product unit_price cannot be negative.")

    if (sales_df["quantity"] <= 0).any():
        raise DataValidationError("Sales quantity must be greater than zero.")

    if (sales_df["unit_price"] < 0).any():
        raise DataValidationError("Sales unit_price cannot be negative.")

    unknown_pids = set(sales_df["product_id"]) - set(products_df["product_id"])
    if unknown_pids:
        raise DataValidationError(
            f"Sales reference unknown product_id(s): {sorted(unknown_pids)[:5]}"
        )

    status_counts = sales_df["order_status"].value_counts().to_dict()
    return ValidationSummary(
        total_transactions=int(len(sales_df)),
        unique_products=int(products_df["product_id"].nunique()),
        min_quantity=int(sales_df["quantity"].min()),
        min_unit_price=float(min(products_df["unit_price"].min(), sales_df["unit_price"].min())),
        completed_orders_count=int(status_counts.get("Completed", 0)),
        pending_orders_count=int(status_counts.get("Pending", 0)),
        cancelled_orders_count=int(status_counts.get("Cancelled", 0)),
        all_constraints_passed=True,
    )


def load_and_validate_data(
    products_path: str | Path,
    sales_path: str | Path,
    min_transactions: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, ValidationSummary]:
    """Load product and sales CSV files using Pandas and validate constraints."""
    products_df = pd.read_csv(products_path)
    sales_df = pd.read_csv(sales_path)

    products_df["product_id"] = products_df["product_id"].astype(str).str.strip()
    sales_df["product_id"] = sales_df["product_id"].astype(str).str.strip()
    sales_df["order_date"] = pd.to_datetime(sales_df["order_date"])

    summary = validate_datasets(products_df, sales_df, min_transactions=min_transactions)

    # Calculate line-item revenue using NumPy
    qty_arr = sales_df["quantity"].to_numpy(dtype=np.float64)
    price_arr = sales_df["unit_price"].to_numpy(dtype=np.float64)
    sales_df["line_revenue"] = np.round(np.multiply(qty_arr, price_arr), 2)

    # Enrich sales with product metadata
    enriched_sales = sales_df.merge(
        products_df[["product_id", "product_name", "category", "rating"]],
        on="product_id",
        how="left",
    )
    enriched_sales["order_month"] = enriched_sales["order_date"].dt.to_period("M").astype(str)

    return products_df, enriched_sales, summary


def filter_sales(
    sales_df: pd.DataFrame,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
    categories: list[str] | None = None,
    product_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Filter enriched sales DataFrame by date range, categories, and product IDs."""
    mask = pd.Series(True, index=sales_df.index)

    if start_date is not None:
        mask &= sales_df["order_date"] >= pd.to_datetime(start_date)
    if end_date is not None:
        mask &= sales_df["order_date"] <= pd.to_datetime(end_date)
    if categories:
        mask &= sales_df["category"].isin(categories)
    if product_ids:
        mask &= sales_df["product_id"].isin(product_ids)

    return sales_df.loc[mask].copy()


def filter_products(
    products_df: pd.DataFrame,
    categories: list[str] | None = None,
    product_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Filter products DataFrame to match selected categories and product IDs."""
    mask = pd.Series(True, index=products_df.index)
    if categories:
        mask &= products_df["category"].isin(categories)
    if product_ids:
        mask &= products_df["product_id"].isin(product_ids)
    return products_df.loc[mask].copy()


def compute_kpis(sales_df: pd.DataFrame) -> dict[str, Any]:
    """Use NumPy to compute revenue, average order value (AOV), and sales growth.

    Cancelled orders (and Pending orders) are strictly excluded from completed-sales revenue.
    """
    completed = sales_df[sales_df["order_status"] == "Completed"]
    cancelled = sales_df[sales_df["order_status"] == "Cancelled"]
    pending = sales_df[sales_df["order_status"] == "Pending"]

    completed_rev_arr = completed["line_revenue"].to_numpy(dtype=np.float64)
    completed_qty_arr = completed["quantity"].to_numpy(dtype=np.int64)
    cancelled_rev_arr = cancelled["line_revenue"].to_numpy(dtype=np.float64)
    pending_rev_arr = pending["line_revenue"].to_numpy(dtype=np.float64)

    total_completed_revenue = float(np.sum(completed_rev_arr)) if completed_rev_arr.size else 0.0
    total_units_sold = int(np.sum(completed_qty_arr)) if completed_qty_arr.size else 0
    total_completed_orders = int(completed["order_id"].nunique()) if not completed.empty else 0

    # Average Order Value across completed orders via NumPy
    if not completed.empty:
        order_totals = (
            completed.groupby("order_id", sort=False)["line_revenue"]
            .sum()
            .to_numpy(dtype=np.float64)
        )
        average_order_value = float(np.mean(order_totals))
    else:
        average_order_value = 0.0

    # Monthly sales growth via NumPy
    monthly = compute_monthly_trends(sales_df)
    if len(monthly) >= 2:
        monthly_rev = monthly["revenue"].to_numpy(dtype=np.float64)
        prev_rev = monthly_rev[-2]
        curr_rev = monthly_rev[-1]
        latest_mom_growth_pct = (
            float(((curr_rev - prev_rev) / prev_rev) * 100.0) if prev_rev > 0 else 0.0
        )

        # Second-half vs first-half growth across selected period
        mid = len(monthly_rev) // 2
        first_half = float(np.sum(monthly_rev[:mid]))
        second_half = float(np.sum(monthly_rev[mid:]))
        period_growth_pct = (
            float(((second_half - first_half) / first_half) * 100.0) if first_half > 0 else 0.0
        )
    else:
        latest_mom_growth_pct = 0.0
        period_growth_pct = 0.0

    return {
        "total_completed_revenue": round(total_completed_revenue, 2),
        "total_units_sold": total_units_sold,
        "total_completed_orders": total_completed_orders,
        "total_completed_transactions": int(len(completed)),
        "average_order_value": round(average_order_value, 2),
        "latest_mom_growth_pct": round(latest_mom_growth_pct, 2),
        "period_growth_pct": round(period_growth_pct, 2),
        "cancelled_transactions": int(len(cancelled)),
        "cancelled_revenue_excluded": round(
            float(np.sum(cancelled_rev_arr)) if cancelled_rev_arr.size else 0.0, 2
        ),
        "pending_transactions": int(len(pending)),
        "pending_revenue": round(
            float(np.sum(pending_rev_arr)) if pending_rev_arr.size else 0.0, 2
        ),
    }


def compute_product_performance(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    rank_by: str = "total_revenue",
) -> pd.DataFrame:
    """Compute per-product completed sales and rank them using Quick Sort."""
    completed = sales_df[sales_df["order_status"] == "Completed"]

    if completed.empty:
        agg = pd.DataFrame(
            columns=["product_id", "units_sold", "total_revenue", "order_count"]
        )
    else:
        agg = (
            completed.groupby("product_id", as_index=False)
            .agg(
                units_sold=("quantity", "sum"),
                total_revenue=("line_revenue", "sum"),
                order_count=("order_id", "nunique"),
            )
        )

    merged = products_df[
        ["product_id", "product_name", "category", "unit_price", "stock_quantity", "rating"]
    ].merge(agg, on="product_id", how="left")

    merged["units_sold"] = merged["units_sold"].fillna(0).astype(int)
    merged["total_revenue"] = merged["total_revenue"].fillna(0.0).round(2)
    merged["order_count"] = merged["order_count"].fillna(0).astype(int)

    records = merged.to_dict(orient="records")
    ranked_records = quick_sort_products(records, key=rank_by, reverse=True)
    ranked_df = pd.DataFrame(ranked_records)
    if not ranked_df.empty:
        ranked_df.insert(0, "rank", np.arange(1, len(ranked_df) + 1))
    return ranked_df


def compute_category_revenue(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Compute category-wise completed revenue, units sold, and revenue share."""
    completed = sales_df[sales_df["order_status"] == "Completed"]
    if completed.empty:
        return pd.DataFrame(
            columns=["category", "revenue", "units_sold", "orders", "revenue_share_pct"]
        )

    cat_df = (
        completed.groupby("category", as_index=False)
        .agg(
            revenue=("line_revenue", "sum"),
            units_sold=("quantity", "sum"),
            orders=("order_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )

    rev_arr = cat_df["revenue"].to_numpy(dtype=np.float64)
    total_rev = float(np.sum(rev_arr))
    cat_df["revenue"] = np.round(rev_arr, 2)
    cat_df["revenue_share_pct"] = (
        np.round((rev_arr / total_rev) * 100.0, 2) if total_rev > 0 else 0.0
    )
    return cat_df


def compute_monthly_trends(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly completed sales trends and MoM growth using NumPy."""
    completed = sales_df[sales_df["order_status"] == "Completed"]
    if completed.empty:
        return pd.DataFrame(
            columns=["order_month", "revenue", "units_sold", "orders", "mom_growth_pct"]
        )

    monthly_df = (
        completed.groupby("order_month", as_index=False)
        .agg(
            revenue=("line_revenue", "sum"),
            units_sold=("quantity", "sum"),
            orders=("order_id", "nunique"),
        )
        .sort_values("order_month")
        .reset_index(drop=True)
    )

    rev_arr = monthly_df["revenue"].to_numpy(dtype=np.float64)
    monthly_df["revenue"] = np.round(rev_arr, 2)

    mom_growth = np.full(len(rev_arr), np.nan, dtype=np.float64)
    if len(rev_arr) > 1:
        prev = rev_arr[:-1]
        curr = rev_arr[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            growth_vals = np.where(prev > 0, ((curr - prev) / prev) * 100.0, np.nan)
        mom_growth[1:] = np.round(growth_vals, 2)

    monthly_df["mom_growth_pct"] = mom_growth
    return monthly_df


def get_pending_orders_records(sales_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate pending sales transactions into FIFO-ordered order records."""
    pending = sales_df[sales_df["order_status"] == "Pending"]
    if pending.empty:
        return []

    grouped = (
        pending.sort_values(["order_date", "transaction_id"])
        .groupby("order_id", as_index=False, sort=False)
        .agg(
            order_date=("order_date", "min"),
            customer_id=("customer_id", "first"),
            items_count=("quantity", "sum"),
            order_total=("line_revenue", "sum"),
            products=("product_name", lambda s: ", ".join(s.astype(str).tolist())),
        )
    )
    grouped["order_date"] = grouped["order_date"].dt.strftime("%Y-%m-%d")
    grouped["order_total"] = grouped["order_total"].round(2)
    return grouped.to_dict(orient="records")


def recommend_products(
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    target_product_id: str | None = None,
    recently_viewed_ids: list[str] | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Recommend products using order co-purchase affinity, category match, and sales rank."""
    completed = sales_df[sales_df["order_status"] == "Completed"]
    perf_df = compute_product_performance(products_df, sales_df, rank_by="total_revenue")
    if perf_df.empty:
        return perf_df

    seed_ids: list[str] = []
    if target_product_id:
        seed_ids.append(str(target_product_id).strip().upper())
    if recently_viewed_ids:
        for pid in recently_viewed_ids:
            norm = str(pid).strip().upper()
            if norm not in seed_ids:
                seed_ids.append(norm)

    if not seed_ids:
        top = perf_df.head(top_n).copy()
        top["recommendation_reason"] = "Top-performing store bestseller"
        return top

    primary_pid = seed_ids[0]
    seed_rows = products_df[products_df["product_id"].str.upper().isin(seed_ids)]
    seed_categories = set(seed_rows["category"].tolist())

    # Co-purchase frequency across shared order_ids and customer_ids
    order_co_counts: dict[str, int] = {}
    customer_co_counts: dict[str, int] = {}

    if not completed.empty:
        seed_orders = completed.loc[
            completed["product_id"].str.upper().isin(seed_ids), "order_id"
        ].unique()
        if len(seed_orders) > 0:
            co_order_rows = completed[
                completed["order_id"].isin(seed_orders)
                & ~completed["product_id"].str.upper().isin(seed_ids)
            ]
            order_co_counts = co_order_rows.groupby("product_id")["order_id"].nunique().to_dict()

        seed_customers = completed.loc[
            completed["product_id"].str.upper() == primary_pid, "customer_id"
        ].unique()
        if len(seed_customers) > 0:
            co_cust_rows = completed[
                completed["customer_id"].isin(seed_customers)
                & ~completed["product_id"].str.upper().isin(seed_ids)
            ]
            customer_co_counts = (
                co_cust_rows.groupby("product_id")["customer_id"].nunique().to_dict()
            )

    candidates = perf_df[~perf_df["product_id"].str.upper().isin(seed_ids)].copy()
    if candidates.empty:
        return candidates

    max_rev = float(candidates["total_revenue"].max()) or 1.0
    scores: list[float] = []
    reasons: list[str] = []

    for row in candidates.itertuples(index=False):
        pid = str(row.product_id)
        co_orders = int(order_co_counts.get(pid, 0))
        co_custs = int(customer_co_counts.get(pid, 0))
        same_cat = 1 if row.category in seed_categories else 0
        rev_norm = float(row.total_revenue) / max_rev
        rating_norm = float(row.rating) / 5.0

        score = (co_orders * 4.0) + (co_custs * 1.5) + (same_cat * 2.5) + rev_norm + rating_norm
        scores.append(round(score, 3))

        if co_orders > 0:
            reasons.append(f"Frequently bought together ({co_orders} shared orders)")
        elif co_custs > 0:
            reasons.append(f"Purchased by {co_custs} similar customers")
        elif same_cat:
            reasons.append(f"Popular in {row.category}")
        else:
            reasons.append("High-rated bestseller")

    candidates["affinity_score"] = scores
    candidates["recommendation_reason"] = reasons
    return (
        candidates.sort_values(["affinity_score", "total_revenue"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )


def append_product(
    products_path: str | Path,
    product_id: str,
    product_name: str,
    category: str,
    unit_price: float,
    stock_quantity: int,
    rating: float = 4.5,
) -> dict[str, Any]:
    """Validate and append a new product to `products.csv`."""
    pid = str(product_id).strip().upper()
    name = str(product_name).strip()
    cat = str(category).strip()

    if not pid:
        raise DataValidationError("Product ID cannot be empty.")
    if not name:
        raise DataValidationError("Product name cannot be empty.")
    if not cat:
        raise DataValidationError("Category cannot be empty.")
    if float(unit_price) < 0:
        raise DataValidationError("Product unit_price cannot be negative.")
    if int(stock_quantity) < 0:
        raise DataValidationError("Stock quantity cannot be negative.")

    products_df = pd.read_csv(products_path)
    products_df["product_id"] = products_df["product_id"].astype(str).str.strip().str.upper()
    if pid in set(products_df["product_id"]):
        raise DataValidationError(f"Product ID '{pid}' already exists. Product ID must be unique.")

    new_row = {
        "product_id": pid,
        "product_name": name,
        "category": cat,
        "unit_price": round(float(unit_price), 2),
        "stock_quantity": int(stock_quantity),
        "rating": round(float(rating), 1),
    }
    updated = pd.concat([products_df, pd.DataFrame([new_row])], ignore_index=True)
    updated.to_csv(products_path, index=False)
    return new_row


def append_sales_transaction(
    sales_path: str | Path,
    products_path: str | Path,
    customer_id: str,
    product_id: str,
    quantity: int,
    unit_price: float | None = None,
    order_date: str | None = None,
    order_status: str = "Pending",
    order_id: str | None = None,
) -> dict[str, Any]:
    """Validate constraints and append a new sales transaction to `sales.csv`."""
    pid = str(product_id).strip().upper()
    cid = str(customer_id).strip().upper()
    status = str(order_status).strip().title()

    if not cid:
        raise DataValidationError("Customer ID cannot be empty.")
    if int(quantity) <= 0:
        raise DataValidationError("Product quantity must be greater than zero.")
    if status not in {"Completed", "Pending", "Cancelled"}:
        raise DataValidationError("Order status must be Completed, Pending, or Cancelled.")

    products_df = pd.read_csv(products_path)
    products_df["product_id"] = products_df["product_id"].astype(str).str.strip().str.upper()
    matched = products_df[products_df["product_id"] == pid]
    if matched.empty:
        raise DataValidationError(f"Unknown Product ID '{pid}'.")

    resolved_price = float(matched.iloc[0]["unit_price"]) if unit_price is None else float(unit_price)
    if resolved_price < 0:
        raise DataValidationError("Sales unit_price cannot be negative.")

    sales_df = pd.read_csv(sales_path)
    tx_nums = (
        sales_df["transaction_id"]
        .astype(str)
        .str.extract(r"TX-(\d+)")[0]
        .dropna()
        .astype(int)
    )
    next_tx = int(tx_nums.max()) + 1 if not tx_nums.empty else len(sales_df) + 1

    if not order_id:
        ord_nums = (
            sales_df["order_id"]
            .astype(str)
            .str.extract(r"ORD-(\d+)")[0]
            .dropna()
            .astype(int)
        )
        next_ord = int(ord_nums.max()) + 1 if not ord_nums.empty else 10001
        resolved_order_id = f"ORD-{next_ord}"
    else:
        resolved_order_id = str(order_id).strip().upper()

    resolved_date = (
        pd.Timestamp.today().strftime("%Y-%m-%d")
        if not order_date
        else pd.to_datetime(order_date).strftime("%Y-%m-%d")
    )

    new_tx = {
        "transaction_id": f"TX-{next_tx:05d}",
        "order_id": resolved_order_id,
        "customer_id": cid,
        "product_id": pid,
        "order_date": resolved_date,
        "quantity": int(quantity),
        "unit_price": round(resolved_price, 2),
        "order_status": status,
    }
    updated = pd.concat([sales_df, pd.DataFrame([new_tx])], ignore_index=True)
    updated.to_csv(sales_path, index=False)
    return new_tx


def update_order_status(
    sales_path: str | Path,
    order_id: str,
    new_status: str = "Completed",
) -> int:
    """Update order_status for all transactions belonging to `order_id`."""
    if new_status not in {"Completed", "Pending", "Cancelled"}:
        raise DataValidationError("Invalid order status.")

    sales_df = pd.read_csv(sales_path)
    mask = sales_df["order_id"].astype(str).str.strip().str.upper() == str(order_id).strip().upper()
    updated_count = int(mask.sum())
    if updated_count > 0:
        sales_df.loc[mask, "order_status"] = new_status
        sales_df.to_csv(sales_path, index=False)
    return updated_count
