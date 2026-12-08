"""Streamlit E-Commerce Sales Analysis, Storefront & Recommendation Web App."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.algorithms import binary_search_product, sort_products_by_id
from src.analytics import (
    DataValidationError,
    append_product,
    append_sales_transaction,
    compute_category_revenue,
    compute_kpis,
    compute_monthly_trends,
    compute_product_performance,
    filter_products,
    filter_sales,
    get_pending_orders_records,
    load_and_validate_data,
    recommend_products,
    update_order_status,
)
from src.auth import UserSession, authenticate_user, register_customer
from src.charts import (
    plot_category_revenue,
    plot_monthly_sales_trends,
    plot_top_products,
)
from src.data_structures import PendingOrderQueue, RecentlyViewedStack
from src.ui_styles import inject_custom_css, render_hero, render_product_card


DATA_DIR = Path(__file__).resolve().parent / "data"
PRODUCTS_CSV = DATA_DIR / "products.csv"
SALES_CSV = DATA_DIR / "sales.csv"
USERS_JSON = DATA_DIR / "users.json"


@st.cache_data
def get_validated_datasets():
    return load_and_validate_data(PRODUCTS_CSV, SALES_CSV, min_transactions=500)


def _init_session_state(sales_df: pd.DataFrame) -> None:
    if "auth_user" not in st.session_state:
        st.session_state.auth_user = None
    if "viewed_stack" not in st.session_state:
        st.session_state.viewed_stack = RecentlyViewedStack(max_size=15, deduplicate=True)
    if "pending_queue" not in st.session_state:
        st.session_state.pending_queue = PendingOrderQueue(get_pending_orders_records(sales_df))
    if "processed_orders" not in st.session_state:
        st.session_state.processed_orders = []
    if "last_lookup_result" not in st.session_state:
        st.session_state.last_lookup_result = None


def render_login_page() -> None:
    """Render an attractive role-based Login & Customer Registration page."""
    render_hero(
        "NovaCart E-Commerce Platform",
        "Sign in as a Customer to shop, place orders, and explore personalized recommendations — or as an Admin to analyze revenue, trends, and fulfillment.",
        badge_text="Customer & Admin Portal",
        badge_role="admin",
    )

    col_info, col_auth = st.columns([1.05, 1.15], gap="large")

    with col_info:
        st.subheader("Platform Highlights")
        st.markdown(
            """
            - **Customer Storefront**: Binary Search product lookup, interactive ordering, LIFO Recently Viewed history, and smart co-purchase recommendations.
            - **Admin Analytics**: NumPy-powered KPIs (Revenue, AOV, MoM Growth), Quick Sort product rankings, Matplotlib trend charts, and FIFO Pending Order fulfillment.
            - **Live Persistence**: New products and customer orders validate all business rules and update analytics in real time.
            """
        )
        st.markdown(
            """
            <div class="auth-info-box">
                <strong>Demo Credentials</strong><br>
                • <strong>Admin</strong>: username <code>admin</code> / password <code>admin123</code><br>
                • <strong>Customer</strong>: username <code>customer</code> / password <code>cust123</code> (Customer ID <code>C2001</code>)<br>
                • <strong>Customer 2</strong>: username <code>maya</code> / password <code>maya123</code> (Customer ID <code>C2002</code>)
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_auth:
        tab_cust, tab_admin, tab_signup = st.tabs(
            ["Customer Login", "Admin Login", "New Customer Sign Up"]
        )

        with tab_cust:
            with st.form("customer_login_form"):
                c_user = st.text_input("Customer Username", placeholder="e.g. customer")
                c_pass = st.text_input("Password", type="password", placeholder="Enter password")
                c_submit = st.form_submit_button("Sign In as Customer", type="primary", width="stretch")

            if c_submit:
                ok, session, msg = authenticate_user(USERS_JSON, c_user, c_pass, expected_role="customer")
                if ok and session is not None:
                    st.session_state.auth_user = session
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        with tab_admin:
            with st.form("admin_login_form"):
                a_user = st.text_input("Admin Username", placeholder="e.g. admin")
                a_pass = st.text_input("Password", type="password", placeholder="Enter password")
                a_submit = st.form_submit_button("Sign In as Admin", type="primary", width="stretch")

            if a_submit:
                ok, session, msg = authenticate_user(USERS_JSON, a_user, a_pass, expected_role="admin")
                if ok and session is not None:
                    st.session_state.auth_user = session
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        with tab_signup:
            with st.form("customer_signup_form"):
                s_name = st.text_input("Full Name", placeholder="e.g. Jordan Lee")
                s_user = st.text_input("Choose Username", placeholder="e.g. jordan_lee")
                s_pass = st.text_input("Choose Password", type="password", placeholder="Minimum 4 characters")
                s_submit = st.form_submit_button("Create Customer Account", type="primary", width="stretch")

            if s_submit:
                ok, session, msg = register_customer(USERS_JSON, s_user, s_pass, s_name)
                if ok and session is not None:
                    st.session_state.auth_user = session
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)


def render_customer_portal(
    user: UserSession,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
) -> None:
    """Render the interactive Customer Storefront, Ordering & Recommendation portal."""
    customer_id = user.customer_id or "C2001"
    stack: RecentlyViewedStack = st.session_state.viewed_stack
    queue: PendingOrderQueue = st.session_state.pending_queue

    # Sidebar Profile & Filters
    st.sidebar.markdown(
        f"**Signed in as:** {user.display_name}  \n"
        f"`CUSTOMER` • `{customer_id}`"
    )
    if st.sidebar.button("Logout", width="stretch"):
        st.session_state.auth_user = None
        st.session_state.last_lookup_result = None
        st.rerun()

    st.sidebar.divider()
    st.sidebar.header("Shop Filters")
    all_categories = sorted(products_df["category"].unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Category",
        options=all_categories,
        default=all_categories,
    )
    max_catalog_price = float(products_df["unit_price"].max())
    price_limit = st.sidebar.slider(
        "Max Price ($)",
        min_value=10.0,
        max_value=max(50.0, round(max_catalog_price + 10.0, 0)),
        value=max(50.0, round(max_catalog_price + 10.0, 0)),
        step=5.0,
    )
    sort_choice = st.sidebar.radio(
        "Sort Catalog By (Quick Sort)",
        options=["total_revenue", "units_sold"],
        format_func=lambda m: "Most Popular (Revenue)" if m == "total_revenue" else "Best Selling (Units)",
    )

    render_hero(
        f"Welcome back, {user.display_name}!",
        "Browse products, look up items instantly with Binary Search, place orders, and discover personalized recommendations.",
        badge_text=f"Customer Storefront • {customer_id}",
        badge_role="customer",
    )

    perf_df = compute_product_performance(products_df, sales_df, rank_by=sort_choice)
    filtered_catalog = perf_df[
        perf_df["category"].isin(selected_categories) & (perf_df["unit_price"] <= price_limit)
    ].reset_index(drop=True)

    tab_shop, tab_order, tab_recs, tab_my_orders = st.tabs(
        [
            "Browse & Search Store",
            "Place an Order",
            "Recently Viewed & Recommendations",
            "My Order History",
        ]
    )

    # Tab 1: Browse & Binary Search
    with tab_shop:
        col_bs, col_kw = st.columns([1, 1.2])
        with col_bs:
            with st.form("cust_binary_search"):
                pid_query = st.text_input("Quick Lookup by Product ID (Binary Search)", value="P1001")
                bs_btn = st.form_submit_button("Find Product", width="stretch")

            if bs_btn:
                sorted_catalog = sort_products_by_id(perf_df.to_dict(orient="records"))
                idx, found = binary_search_product(sorted_catalog, pid_query)
                if found is not None:
                    st.session_state.last_lookup_result = {"index": idx, **found}
                    stack.push(
                        {
                            "product_id": found["product_id"],
                            "product_name": found["product_name"],
                            "category": found["category"],
                            "unit_price": found["unit_price"],
                        }
                    )
                    st.success(f"Found {found['product_id']} ({found['product_name']}) at sorted index {idx}!")
                else:
                    st.warning(f"Product ID '{pid_query.strip()}' not found.")

        with col_kw:
            keyword = st.text_input("Filter Catalog by Name or Keyword", placeholder="e.g. Headphones, Yoga, Espresso...")
            if keyword.strip():
                filtered_catalog = filtered_catalog[
                    filtered_catalog["product_name"].str.contains(keyword.strip(), case=False, na=False)
                ].reset_index(drop=True)

        if st.session_state.last_lookup_result:
            lk = st.session_state.last_lookup_result
            st.info(
                f"Currently Viewing: **{lk['product_id']} — {lk['product_name']}** | "
                f"{lk['category']} | **${lk['unit_price']:,.2f}** | ★ {lk['rating']:.1f}"
            )

        st.subheader(f"Product Catalog ({len(filtered_catalog)} items)")
        if filtered_catalog.empty:
            st.warning("No products match your current filters.")
        else:
            cols = st.columns(3)
            for idx, row in enumerate(filtered_catalog.itertuples(index=False)):
                with cols[idx % 3]:
                    render_product_card(
                        product_id=row.product_id,
                        product_name=row.product_name,
                        category=row.category,
                        unit_price=float(row.unit_price),
                        rating=float(row.rating),
                        extra_badge=f"Stock: {row.stock_quantity}",
                    )
                    if st.button(f"View {row.product_id}", key=f"view_{row.product_id}", width="stretch"):
                        stack.push(
                            {
                                "product_id": row.product_id,
                                "product_name": row.product_name,
                                "category": row.category,
                                "unit_price": float(row.unit_price),
                            }
                        )
                        st.session_state.last_lookup_result = {
                            "index": idx,
                            "product_id": row.product_id,
                            "product_name": row.product_name,
                            "category": row.category,
                            "unit_price": float(row.unit_price),
                            "rating": float(row.rating),
                            "units_sold": int(row.units_sold),
                            "total_revenue": float(row.total_revenue),
                        }
                        st.toast(f"Added {row.product_name} to Recently Viewed Stack!")

    # Tab 2: Place Order (Customer Input)
    with tab_order:
        st.subheader("Place a New Order")
        product_choices = [
            f"{r.product_id} - {r.product_name} (${r.unit_price:.2f})"
            for r in products_df.sort_values("product_id").itertuples(index=False)
        ]

        default_index = 0
        if st.session_state.last_lookup_result:
            target_pid = st.session_state.last_lookup_result["product_id"]
            for i, label in enumerate(product_choices):
                if label.startswith(target_pid):
                    default_index = i
                    break

        with st.form("customer_place_order_form"):
            selected_label = st.selectbox("Choose Product", options=product_choices, index=default_index)
            col_q1, col_q2 = st.columns(2)
            with col_q1:
                order_qty = st.number_input("Quantity", min_value=1, max_value=50, value=1, step=1)
            with col_q2:
                order_date = st.date_input("Order Date", value=pd.Timestamp.today().date())

            submit_order = st.form_submit_button("Submit Order", type="primary", width="stretch")

        chosen_pid = selected_label.split(" - ", 1)[0]
        chosen_prod = products_df[products_df["product_id"] == chosen_pid].iloc[0]
        est_total = float(np.multiply(float(chosen_prod["unit_price"]), int(order_qty)))
        st.caption(f"Estimated Order Total: **${est_total:,.2f}** (Status starts as **Pending** in fulfillment queue)")

        if submit_order:
            try:
                new_tx = append_sales_transaction(
                    sales_path=SALES_CSV,
                    products_path=PRODUCTS_CSV,
                    customer_id=customer_id,
                    product_id=chosen_pid,
                    quantity=int(order_qty),
                    unit_price=float(chosen_prod["unit_price"]),
                    order_date=str(order_date),
                    order_status="Pending",
                )
                queue.enqueue(
                    {
                        "order_id": new_tx["order_id"],
                        "order_date": new_tx["order_date"],
                        "customer_id": new_tx["customer_id"],
                        "items_count": new_tx["quantity"],
                        "order_total": round(new_tx["quantity"] * new_tx["unit_price"], 2),
                        "products": str(chosen_prod["product_name"]),
                    }
                )
                get_validated_datasets.clear()
                st.success(
                    f"Order `{new_tx['order_id']}` placed successfully for {order_qty}x "
                    f"{chosen_prod['product_name']} (${est_total:,.2f}) and queued for fulfillment!"
                )
            except DataValidationError as exc:
                st.error(f"Order validation error: {exc}")

    # Tab 3: Recently Viewed Stack + Recommendations
    with tab_recs:
        col_stk, col_rec = st.columns([1, 1.35])
        with col_stk:
            st.subheader(f"Recently Viewed Stack (LIFO: {stack.size()})")
            b1, b2 = st.columns(2)
            if b1.button("Pop Most Recent", disabled=stack.is_empty(), width="stretch"):
                popped = stack.pop()
                st.info(f"Popped `{popped['product_id']} - {popped['product_name']}`")
            if b2.button("Clear History", disabled=stack.is_empty(), width="stretch"):
                stack.clear()
                st.info("Recently Viewed Stack cleared.")

            if stack.is_empty():
                st.info("Click 'View' on any product in Browse & Search to build your stack.")
            else:
                top_item = stack.peek()
                st.caption(f"Top of Stack: **{top_item['product_id']} - {top_item['product_name']}**")
                st.dataframe(pd.DataFrame(stack.to_list()), width="stretch", hide_index=True)

        with col_rec:
            st.subheader("Recommended For You")
            viewed_ids = [item["product_id"] for item in stack.to_list()]
            anchor_pid = (
                st.session_state.last_lookup_result["product_id"]
                if st.session_state.last_lookup_result
                else (viewed_ids[0] if viewed_ids else None)
            )
            recs_df = recommend_products(
                products_df,
                sales_df,
                target_product_id=anchor_pid,
                recently_viewed_ids=viewed_ids,
                top_n=6,
            )
            if anchor_pid:
                st.caption(f"Personalized from your interest in **{anchor_pid}** and recently viewed items.")
            else:
                st.caption("Store bestsellers & top-rated picks.")

            for row in recs_df.itertuples(index=False):
                render_product_card(
                    product_id=row.product_id,
                    product_name=row.product_name,
                    category=row.category,
                    unit_price=float(row.unit_price),
                    rating=float(row.rating),
                    extra_badge=row.recommendation_reason,
                )

    # Tab 4: Customer's Own Order History
    with tab_my_orders:
        st.subheader(f"Order History for {user.display_name} ({customer_id})")
        my_sales = sales_df[sales_df["customer_id"].str.upper() == customer_id.upper()].copy()

        if my_sales.empty:
            st.info("You haven't placed any orders yet. Head to 'Place an Order' to get started!")
        else:
            completed_my = my_sales[my_sales["order_status"] == "Completed"]
            pending_my = my_sales[my_sales["order_status"] == "Pending"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Completed Spend", f"${float(np.sum(completed_my['line_revenue'].to_numpy(dtype=float))):,.2f}")
            m2.metric("Completed Items", f"{int(np.sum(completed_my['quantity'].to_numpy(dtype=int))):,}")
            m3.metric("Pending Orders", f"{pending_my['order_id'].nunique()}")

            display_cols = [
                "order_id",
                "order_date",
                "product_id",
                "product_name",
                "quantity",
                "unit_price",
                "line_revenue",
                "order_status",
            ]
            st.dataframe(
                my_sales.sort_values("order_date", ascending=False)[display_cols],
                width="stretch",
                hide_index=True,
            )


def render_admin_portal(
    user: UserSession,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    validation_summary,
) -> None:
    """Render the full Admin Sales Analytics, Data Entry & Operations Dashboard."""
    st.sidebar.markdown(
        f"**Signed in as:** {user.display_name}  \n"
        f"`ADMIN` • `{user.username}`"
    )
    if st.sidebar.button("Logout", width="stretch"):
        st.session_state.auth_user = None
        st.session_state.last_lookup_result = None
        st.rerun()

    st.sidebar.divider()
    st.sidebar.header("Dashboard Filters")

    min_date = sales_df["order_date"].min().date()
    max_date = sales_df["order_date"].max().date()
    date_selection = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        start_date, end_date = date_selection
    else:
        start_date, end_date = min_date, max_date

    all_categories = sorted(products_df["category"].unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Category",
        options=all_categories,
        default=all_categories,
    )

    scoped_products = (
        products_df[products_df["category"].isin(selected_categories)]
        if selected_categories
        else products_df.iloc[0:0]
    )
    product_options = [
        f"{row.product_id} - {row.product_name}"
        for row in scoped_products.sort_values("product_id").itertuples(index=False)
    ]
    selected_product_labels = st.sidebar.multiselect(
        "Product (optional subset)",
        options=product_options,
        default=[],
        help="Leave empty to include all products in the selected categories.",
    )
    selected_product_ids = [label.split(" - ", 1)[0] for label in selected_product_labels]

    rank_metric = st.sidebar.radio(
        "Rank Products By (Quick Sort)",
        options=["total_revenue", "units_sold"],
        format_func=lambda m: "Completed Revenue ($)" if m == "total_revenue" else "Units Sold",
    )

    render_hero(
        "E-Commerce Sales Analytics & Operations Dashboard",
        "Real-time revenue KPIs, Matplotlib sales & category trends, Quick Sort product rankings, Binary Search lookup, LIFO Stack, FIFO Queue, and live data management.",
        badge_text=f"Admin Console • {user.display_name}",
        badge_role="admin",
    )

    active_categories = selected_categories if selected_categories else ["__NONE__"]
    filtered_sales = filter_sales(
        sales_df,
        start_date=start_date,
        end_date=end_date,
        categories=active_categories,
        product_ids=selected_product_ids or None,
    )
    filtered_products = filter_products(
        products_df,
        categories=active_categories,
        product_ids=selected_product_ids or None,
    )

    kpis = compute_kpis(filtered_sales)
    perf_df = compute_product_performance(filtered_products, filtered_sales, rank_by=rank_metric)
    category_df = compute_category_revenue(filtered_sales)
    monthly_df = compute_monthly_trends(filtered_sales)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Completed Revenue",
        f"${kpis['total_completed_revenue']:,.2f}",
        help="Strictly excludes Cancelled and Pending orders.",
    )
    c2.metric(
        "Total Units Sold",
        f"{kpis['total_units_sold']:,}",
        delta=f"{kpis['total_completed_orders']:,} completed orders",
        delta_color="off",
    )
    c3.metric("Average Order Value", f"${kpis['average_order_value']:,.2f}")
    c4.metric(
        "Latest MoM Sales Growth",
        f"{kpis['latest_mom_growth_pct']:+.2f}%",
        delta=f"Period 2H vs 1H: {kpis['period_growth_pct']:+.2f}%",
        delta_color="off",
    )
    c5.metric(
        "Cancelled Excluded",
        f"${kpis['cancelled_revenue_excluded']:,.2f}",
        delta=f"{kpis['cancelled_transactions']} cancelled rows",
        delta_color="off",
    )

    tab_trends, tab_products, tab_lookup, tab_queue, tab_entry, tab_audit = st.tabs(
        [
            "Trends & Categories",
            "Top, Best & Low Products",
            "Binary Search, Stack & Recommendations",
            "Pending Orders Queue",
            "Add Product / Record Sale",
            "Constraints & Data Audit",
        ]
    )

    # Tab 1: Trends & Categories
    with tab_trends:
        col_left, col_right = st.columns([1.25, 1])
        with col_left:
            st.subheader("Monthly Sales Trends")
            fig_monthly = plot_monthly_sales_trends(monthly_df)
            st.pyplot(fig_monthly)
            plt.close(fig_monthly)

            with st.expander("Monthly Sales Table", expanded=False):
                st.dataframe(monthly_df, width="stretch", hide_index=True)

        with col_right:
            st.subheader("Category-Wise Revenue")
            fig_cat = plot_category_revenue(category_df)
            st.pyplot(fig_cat)
            plt.close(fig_cat)

            st.dataframe(
                category_df.style.format(
                    {"revenue": "${:,.2f}", "revenue_share_pct": "{:.2f}%"}
                ),
                width="stretch",
                hide_index=True,
            )

    # Tab 2: Top 10, Best & Low Products
    with tab_products:
        top10_df = perf_df.head(10)
        st.subheader("Top 10 Selling Products (Ranked via Quick Sort)")
        fig_top = plot_top_products(top10_df, metric=rank_metric)
        st.pyplot(fig_top)
        plt.close(fig_top)

        st.dataframe(
            top10_df.style.format(
                {"unit_price": "${:,.2f}", "total_revenue": "${:,.2f}", "rating": "{:.1f}"}
            ),
            width="stretch",
            hide_index=True,
        )

        st.divider()
        col_best, col_low = st.columns(2)
        with col_best:
            st.subheader("Best-Performing Products (Top 5)")
            best_df = perf_df.head(5)[
                ["rank", "product_id", "product_name", "category", "units_sold", "total_revenue"]
            ]
            st.dataframe(
                best_df.style.format({"total_revenue": "${:,.2f}"}),
                width="stretch",
                hide_index=True,
            )

        with col_low:
            st.subheader("Low-Performing Products (Bottom 5)")
            low_df = (
                perf_df.tail(5)
                .sort_values([rank_metric, "product_id"], ascending=[True, True])[
                    ["rank", "product_id", "product_name", "category", "units_sold", "total_revenue"]
                ]
            )
            st.dataframe(
                low_df.style.format({"total_revenue": "${:,.2f}"}),
                width="stretch",
                hide_index=True,
            )

    # Tab 3: Binary Search + Recently Viewed Stack + Recommendations
    with tab_lookup:
        sorted_catalog = sort_products_by_id(
            compute_product_performance(products_df, filtered_sales, rank_by="total_revenue").to_dict(
                orient="records"
            )
        )
        stack: RecentlyViewedStack = st.session_state.viewed_stack

        col_search, col_stack = st.columns([1.2, 1])

        with col_search:
            st.subheader("Product Lookup (Binary Search by Product ID)")
            with st.form("binary_search_form"):
                default_pid = (
                    st.session_state.last_lookup_result["product_id"]
                    if st.session_state.last_lookup_result
                    else "P1001"
                )
                pid_input = st.text_input(
                    "Enter Product ID (e.g. P1001 to P1040)",
                    value=default_pid,
                )
                submitted = st.form_submit_button("Search & View Product", type="primary")

            if submitted:
                idx, found = binary_search_product(sorted_catalog, pid_input)
                if found is not None:
                    st.session_state.last_lookup_result = {"index": idx, **found}
                    stack.push(
                        {
                            "product_id": found["product_id"],
                            "product_name": found["product_name"],
                            "category": found["category"],
                            "unit_price": found["unit_price"],
                        }
                    )
                    st.success(
                        f"Found `{found['product_id']}` at sorted index `{idx}` and pushed to Recently Viewed Stack."
                    )
                else:
                    st.warning(f"Product ID `{pid_input.strip()}` was not found.")

            lookup = st.session_state.last_lookup_result
            if lookup:
                st.markdown(f"**{lookup['product_id']} — {lookup['product_name']}**")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Category", lookup["category"])
                m2.metric("List Price", f"${lookup['unit_price']:,.2f}")
                m3.metric("Filtered Units", f"{lookup['units_sold']:,}")
                m4.metric("Filtered Revenue", f"${lookup['total_revenue']:,.2f}")

        with col_stack:
            st.subheader(f"Recently Viewed Products (LIFO Stack: {stack.size()})")
            b1, b2 = st.columns(2)
            if b1.button("Pop Most Recent", disabled=stack.is_empty(), width="stretch"):
                popped = stack.pop()
                st.info(f"Popped `{popped['product_id']} - {popped['product_name']}` from stack top.")
            if b2.button("Clear Stack", disabled=stack.is_empty(), width="stretch"):
                stack.clear()
                st.info("Cleared Recently Viewed Stack.")

            if stack.is_empty():
                st.info("Stack is empty. Search and view a product on the left to push it here.")
            else:
                top_item = stack.peek()
                st.caption(f"Top of Stack (Next to Pop): **{top_item['product_id']} - {top_item['product_name']}**")
                st.dataframe(pd.DataFrame(stack.to_list()), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Recommended Products")
        viewed_ids = [item["product_id"] for item in stack.to_list()]
        anchor_pid = (
            st.session_state.last_lookup_result["product_id"]
            if st.session_state.last_lookup_result
            else (viewed_ids[0] if viewed_ids else None)
        )
        recs_df = recommend_products(
            products_df,
            filtered_sales if not filtered_sales.empty else sales_df,
            target_product_id=anchor_pid,
            recently_viewed_ids=viewed_ids,
            top_n=5,
        )
        if not recs_df.empty:
            st.dataframe(
                recs_df[
                    [
                        "product_id",
                        "product_name",
                        "category",
                        "unit_price",
                        "rating",
                        "total_revenue",
                        "recommendation_reason",
                    ]
                ].style.format({"unit_price": "${:,.2f}", "total_revenue": "${:,.2f}", "rating": "{:.1f}"}),
                width="stretch",
                hide_index=True,
            )

    # Tab 4: Pending Orders Queue (FIFO)
    with tab_queue:
        queue: PendingOrderQueue = st.session_state.pending_queue
        st.subheader(f"Pending Orders Fulfillment Queue (FIFO — {queue.size()} orders waiting)")

        q_col1, q_col2 = st.columns([1.3, 1])

        with q_col1:
            next_order = queue.peek()
            if next_order is not None:
                st.info(
                    f"**Next in Queue (Front):** `{next_order['order_id']}` | "
                    f"Date: {next_order['order_date']} | Customer: {next_order['customer_id']} | "
                    f"Total: ${next_order['order_total']:,.2f}"
                )
            else:
                st.success("All pending orders have been processed!")

            act1, act2 = st.columns(2)
            if act1.button("Process Next Order (Dequeue -> Complete)", disabled=queue.is_empty(), width="stretch"):
                processed = queue.dequeue()
                update_order_status(SALES_CSV, processed["order_id"], new_status="Completed")
                get_validated_datasets.clear()
                st.session_state.processed_orders.insert(0, processed)
                st.success(f"Dequeued & completed order `{processed['order_id']}`.")
                st.rerun()

            if act2.button("Reload Queue from Dataset", width="stretch"):
                get_validated_datasets.clear()
                _, fresh_sales, _ = get_validated_datasets()
                st.session_state.pending_queue = PendingOrderQueue(
                    get_pending_orders_records(fresh_sales)
                )
                st.session_state.processed_orders = []
                st.rerun()

            if not queue.is_empty():
                st.dataframe(pd.DataFrame(queue.to_list()), width="stretch", hide_index=True)

        with q_col2:
            st.markdown("**Enqueue New Pending Order**")
            with st.form("admin_enqueue_order_form"):
                new_cust_id = st.text_input("Customer ID", value="C2050")
                prod_choice = st.selectbox(
                    "Product",
                    options=[
                        f"{r.product_id} - {r.product_name} (${r.unit_price:.2f})"
                        for r in products_df.sort_values("product_id").itertuples(index=False)
                    ],
                )
                new_qty = st.number_input("Quantity", min_value=1, max_value=50, value=1)
                enqueue_btn = st.form_submit_button("Enqueue Order (FIFO Back)")

            if enqueue_btn:
                chosen_pid = prod_choice.split(" - ", 1)[0]
                chosen_row = products_df[products_df["product_id"] == chosen_pid].iloc[0]
                try:
                    new_tx = append_sales_transaction(
                        sales_path=SALES_CSV,
                        products_path=PRODUCTS_CSV,
                        customer_id=new_cust_id,
                        product_id=chosen_pid,
                        quantity=int(new_qty),
                        unit_price=float(chosen_row["unit_price"]),
                        order_status="Pending",
                    )
                    queue.enqueue(
                        {
                            "order_id": new_tx["order_id"],
                            "order_date": new_tx["order_date"],
                            "customer_id": new_tx["customer_id"],
                            "items_count": new_tx["quantity"],
                            "order_total": round(new_tx["quantity"] * new_tx["unit_price"], 2),
                            "products": str(chosen_row["product_name"]),
                        }
                    )
                    get_validated_datasets.clear()
                    st.success(f"Enqueued `{new_tx['order_id']}` at back of queue.")
                    st.rerun()
                except DataValidationError as exc:
                    st.error(str(exc))

            if st.session_state.processed_orders:
                st.markdown("**Recently Completed (Dequeued) Orders**")
                st.dataframe(
                    pd.DataFrame(st.session_state.processed_orders),
                    width="stretch",
                    hide_index=True,
                )

    # Tab 5: Admin Live Data Entry
    with tab_entry:
        st.subheader("Add New Products & Record Sales Transactions")
        col_add_p, col_add_s = st.columns(2, gap="large")

        with col_add_p:
            st.markdown("#### Add New Product")
            existing_nums = [
                int(pid[1:])
                for pid in products_df["product_id"].astype(str)
                if pid.startswith("P") and pid[1:].isdigit()
            ]
            suggested_pid = f"P{max(existing_nums, default=1040) + 1}"

            with st.form("admin_add_product_form"):
                p_id = st.text_input("Product ID (must be unique)", value=suggested_pid)
                p_name = st.text_input("Product Name", placeholder="e.g. Smart Desk Lamp")
                p_cat = st.selectbox("Category", options=all_categories)
                p_price = st.number_input("Unit Price ($)", min_value=0.0, value=49.99, step=1.0)
                p_stock = st.number_input("Stock Quantity", min_value=0, value=50, step=5)
                p_rating = st.slider("Initial Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
                add_p_btn = st.form_submit_button("Add Product", type="primary", width="stretch")

            if add_p_btn:
                try:
                    created = append_product(
                        PRODUCTS_CSV,
                        product_id=p_id,
                        product_name=p_name,
                        category=p_cat,
                        unit_price=float(p_price),
                        stock_quantity=int(p_stock),
                        rating=float(p_rating),
                    )
                    get_validated_datasets.clear()
                    st.success(f"Added product `{created['product_id']} - {created['product_name']}`!")
                    st.rerun()
                except DataValidationError as exc:
                    st.error(f"Validation failed: {exc}")

        with col_add_s:
            st.markdown("#### Record Sales Transaction")
            with st.form("admin_add_sale_form"):
                s_cust = st.text_input("Customer ID", value="C2001")
                s_prod = st.selectbox(
                    "Product",
                    options=[
                        f"{r.product_id} - {r.product_name} (${r.unit_price:.2f})"
                        for r in products_df.sort_values("product_id").itertuples(index=False)
                    ],
                )
                s_qty = st.number_input("Quantity (> 0)", min_value=1, max_value=100, value=2, step=1)
                s_price = st.number_input("Unit Price ($ >= 0)", min_value=0.0, value=49.99, step=1.0)
                s_date = st.date_input("Order Date", value=pd.Timestamp.today().date())
                s_status = st.selectbox("Order Status", options=["Completed", "Pending", "Cancelled"])
                add_s_btn = st.form_submit_button("Record Transaction", type="primary", width="stretch")

            if add_s_btn:
                s_pid = s_prod.split(" - ", 1)[0]
                try:
                    tx = append_sales_transaction(
                        sales_path=SALES_CSV,
                        products_path=PRODUCTS_CSV,
                        customer_id=s_cust,
                        product_id=s_pid,
                        quantity=int(s_qty),
                        unit_price=float(s_price),
                        order_date=str(s_date),
                        order_status=s_status,
                    )
                    if s_status == "Pending":
                        prod_name = products_df.loc[products_df["product_id"] == s_pid, "product_name"].iloc[0]
                        st.session_state.pending_queue.enqueue(
                            {
                                "order_id": tx["order_id"],
                                "order_date": tx["order_date"],
                                "customer_id": tx["customer_id"],
                                "items_count": tx["quantity"],
                                "order_total": round(tx["quantity"] * tx["unit_price"], 2),
                                "products": str(prod_name),
                            }
                        )
                    get_validated_datasets.clear()
                    st.success(f"Recorded `{tx['transaction_id']}` ({tx['order_id']} • {tx['order_status']})!")
                    st.rerun()
                except DataValidationError as exc:
                    st.error(f"Validation failed: {exc}")

    # Tab 6: Constraints & Data Audit
    with tab_audit:
        st.subheader("Dataset Constraints & Validation Summary")
        audit_rows = [
            {
                "Constraint": "Minimum 500 sales transactions",
                "Observed": f"{validation_summary.total_transactions:,} transactions",
                "Status": "PASS" if validation_summary.total_transactions >= 500 else "FAIL",
            },
            {
                "Constraint": "Product ID must be unique",
                "Observed": f"{validation_summary.unique_products} unique product IDs",
                "Status": "PASS",
            },
            {
                "Constraint": "Product quantity > 0",
                "Observed": f"Minimum quantity = {validation_summary.min_quantity}",
                "Status": "PASS" if validation_summary.min_quantity > 0 else "FAIL",
            },
            {
                "Constraint": "Sales price cannot be negative",
                "Observed": f"Minimum unit price = ${validation_summary.min_unit_price:.2f}",
                "Status": "PASS" if validation_summary.min_unit_price >= 0 else "FAIL",
            },
            {
                "Constraint": "Cancelled orders excluded from completed-sales revenue",
                "Observed": (
                    f"{validation_summary.cancelled_orders_count} cancelled rows excluded "
                    f"(${kpis['cancelled_revenue_excluded']:,.2f} in current filter)"
                ),
                "Status": "PASS",
            },
        ]
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

        with st.expander("Preview Filtered Sales Transactions (First 100 rows)"):
            st.dataframe(filtered_sales.head(100), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="NovaCart E-Commerce Sales & Recommendation Portal",
        page_icon="🛍️",
        layout="wide",
    )
    inject_custom_css()

    try:
        products_df, sales_df, validation_summary = get_validated_datasets()
    except Exception as exc:
        st.error(f"Dataset loading or validation failed: {exc}")
        st.stop()

    _init_session_state(sales_df)

    auth_user: UserSession | None = st.session_state.auth_user
    if auth_user is None:
        render_login_page()
    elif auth_user.role == "admin":
        render_admin_portal(auth_user, products_df, sales_df, validation_summary)
    else:
        render_customer_portal(auth_user, products_df, sales_df)


if __name__ == "__main__":
    main()
