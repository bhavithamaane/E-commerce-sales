# Project 6: E-Commerce Sales Analysis & Product Recommendation Dashboard

An end-to-end e-commerce sales analytics and product recommendation system built with **Pandas**, **NumPy**, **Matplotlib**, **Streamlit**, and custom Python implementations of **Stack (LIFO)**, **Queue (FIFO)**, **Binary Search**, and **Quick Sort**.

## Project Structure

- `data/generate_data.py` — Deterministic dataset generator creating `data/products.csv` (40 unique products) and `data/sales.csv` (900 transactions).
- `src/data_structures.py` — `RecentlyViewedStack` (LIFO) and `PendingOrderQueue` (FIFO).
- `src/algorithms.py` — `binary_search_product` and `quick_sort_products`.
- `src/analytics.py` — Pandas loading & constraint validation, NumPy KPIs (revenue, AOV, sales growth), monthly/category/product aggregations, and co-purchase product recommendations.
- `src/charts.py` — Matplotlib figures for monthly sales trends, category-wise revenue, and top selling products.
- `src/auth.py` — PBKDF2-hashed role-based login & registration for Admin and Customer accounts (`data/users.json`).
- `src/ui_styles.py` — Custom CSS theme, gradient hero headers, role badges, and product cards.
- `app.py` — Interactive Streamlit web app with a Login/Sign-Up landing page, Customer Storefront & Ordering Portal, and Admin Analytics & Operations Console.
- `tests/test_core.py` — Automated pytest suite covering constraints, data structures, algorithms, analytics, auth, live inputs, and charts.

## Demo Login Credentials

- **Admin**: `admin` / `admin123`
- **Customer**: `customer` / `cust123` (Customer ID `C2001`) or `maya` / `maya123` (`C2002`), or create a new customer via **New Customer Sign Up**.

## Setup & Usage

1. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Regenerate datasets:
   ```bash
   python data/generate_data.py
   ```
3. Run the automated test suite:
   ```bash
   python -m pytest -v
   ```
4. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```
