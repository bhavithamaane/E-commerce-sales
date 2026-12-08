"""Deterministic synthetic e-commerce dataset generator.

Generates `products.csv` and `sales.csv` satisfying all project constraints:
- Minimum 500 sales transactions (generates 900 transactions)
- Unique product_id values
- Quantity strictly > 0
- Sales unit_price >= 0
- Includes Completed, Pending, and Cancelled orders
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


PRODUCTS_CATALOG = [
    # Electronics (8)
    ("P1001", "Wireless Noise-Cancelling Headphones", "Electronics", 149.99, 120, 4.7, 3.2),
    ("P1002", "4K USB-C Docking Station", "Electronics", 89.50, 85, 4.5, 2.4),
    ("P1003", "Mechanical Gaming Keyboard", "Electronics", 119.00, 95, 4.6, 2.8),
    ("P1004", "Ergonomic Wireless Mouse", "Electronics", 49.99, 180, 4.4, 3.0),
    ("P1005", "Smart Fitness Watch Pro", "Electronics", 199.00, 65, 4.6, 2.9),
    ("P1006", "Portable SSD 1TB", "Electronics", 109.99, 110, 4.8, 2.7),
    ("P1007", "Webcam HD 1080p", "Electronics", 59.99, 70, 4.1, 0.9),
    ("P1008", "Bluetooth Mini Projector", "Electronics", 229.00, 35, 3.9, 0.4),
    # Home & Kitchen (7)
    ("P1009", "Programmable Espresso Maker", "Home & Kitchen", 179.99, 55, 4.7, 2.6),
    ("P1010", "Digital Air Fryer 5L", "Home & Kitchen", 99.95, 90, 4.6, 3.1),
    ("P1011", "Stainless Steel Electric Kettle", "Home & Kitchen", 42.50, 140, 4.5, 2.2),
    ("P1012", "HEPA Air Purifier", "Home & Kitchen", 139.00, 60, 4.5, 1.8),
    ("P1013", "Non-Stick Cookware Set (8-Pc)", "Home & Kitchen", 129.99, 45, 4.4, 1.6),
    ("P1014", "Bamboo Spice Rack Organizer", "Home & Kitchen", 28.00, 110, 4.0, 0.6),
    ("P1015", "Manual Herb Grinder Mill", "Home & Kitchen", 19.50, 95, 3.7, 0.3),
    # Fashion (7)
    ("P1016", "Merino Wool Crewneck Sweater", "Fashion", 79.99, 130, 4.6, 2.3),
    ("P1017", "Waterproof Travel Backpack", "Fashion", 68.00, 150, 4.7, 2.9),
    ("P1018", "Classic Polarized Sunglasses", "Fashion", 45.00, 160, 4.3, 1.9),
    ("P1019", "Slim-Fit Stretch Chinos", "Fashion", 54.99, 140, 4.4, 2.1),
    ("P1020", "Leather Minimalist Wallet", "Fashion", 39.95, 175, 4.5, 2.0),
    ("P1021", "Canvas Weekender Tote", "Fashion", 52.00, 80, 4.0, 0.7),
    ("P1022", "Silk Patterned Pocket Square", "Fashion", 22.00, 75, 3.8, 0.25),
    # Sports & Fitness (6)
    ("P1023", "Adjustable Dumbbell Set (24kg)", "Sports & Fitness", 165.00, 40, 4.8, 2.5),
    ("P1024", "Non-Slip TPE Yoga Mat", "Sports & Fitness", 34.99, 200, 4.6, 2.7),
    ("P1025", "Insulated Stainless Water Bottle", "Sports & Fitness", 27.50, 220, 4.7, 3.0),
    ("P1026", "Resistance Bands 5-Pack", "Sports & Fitness", 24.99, 190, 4.5, 2.2),
    ("P1027", "Foam Muscle Roller", "Sports & Fitness", 29.99, 125, 4.2, 0.8),
    ("P1028", "Weighted Jump Rope", "Sports & Fitness", 18.99, 145, 3.9, 0.35),
    # Books & Stationery (6)
    ("P1029", "Data Science Handbook", "Books & Stationery", 48.00, 110, 4.8, 2.1),
    ("P1030", "Hardcover Dotted Bullet Journal", "Books & Stationery", 19.99, 240, 4.6, 2.5),
    ("P1031", "Fountain Pen Gift Set", "Books & Stationery", 36.50, 95, 4.4, 1.3),
    ("P1032", "Ergonomic Desk Pad Mat", "Books & Stationery", 26.00, 160, 4.5, 1.8),
    ("P1033", "Acrylic Desktop File Tray", "Books & Stationery", 24.00, 85, 3.9, 0.45),
    ("P1034", "Calligraphy Practice Workbook", "Books & Stationery", 15.50, 100, 3.8, 0.25),
    # Beauty & Personal Care (6)
    ("P1035", "Vitamin C Brightening Serum", "Beauty & Personal Care", 32.00, 170, 4.7, 2.8),
    ("P1036", "Ionic Hair Dryer Pro", "Beauty & Personal Care", 84.99, 75, 4.5, 1.9),
    ("P1037", "Hydrating Hyaluronic Moisturizer", "Beauty & Personal Care", 29.50, 185, 4.6, 2.4),
    ("P1038", "Electric Sonic Toothbrush", "Beauty & Personal Care", 64.00, 110, 4.7, 2.2),
    ("P1039", "Cedarwood Beard Grooming Kit", "Beauty & Personal Care", 38.00, 90, 4.1, 0.75),
    ("P1040", "Mineral Exfoliating Foot Scrub", "Beauty & Personal Care", 16.99, 130, 3.7, 0.3),
]

# Affinity clusters encourage realistic co-purchases in multi-item orders.
AFFINITY_GROUPS = [
    ["P1001", "P1003", "P1004", "P1006", "P1032"],
    ["P1002", "P1004", "P1006", "P1007", "P1029"],
    ["P1009", "P1010", "P1011", "P1012"],
    ["P1016", "P1017", "P1018", "P1019", "P1020"],
    ["P1005", "P1023", "P1024", "P1025", "P1026"],
    ["P1029", "P1030", "P1031", "P1032"],
    ["P1035", "P1036", "P1037", "P1038"],
]


def generate_datasets(
    output_dir: Path,
    num_transactions: int = 900,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and save `products.csv` and `sales.csv`."""
    if num_transactions < 500:
        raise ValueError("num_transactions must be at least 500.")

    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    products_df = pd.DataFrame(
        PRODUCTS_CATALOG,
        columns=[
            "product_id",
            "product_name",
            "category",
            "unit_price",
            "stock_quantity",
            "rating",
            "_demand_weight",
        ],
    )

    weights = products_df["_demand_weight"].to_numpy(dtype=float)
    probs = weights / weights.sum()
    product_ids = products_df["product_id"].tolist()
    price_map = dict(zip(products_df["product_id"], products_df["unit_price"]))

    # Month weights (Jan..Dec 2026) showing growth and Q4 peak
    month_weights = np.array(
        [0.055, 0.058, 0.066, 0.070, 0.076, 0.080, 0.084, 0.088, 0.092, 0.098, 0.118, 0.115]
    )
    month_weights = month_weights / month_weights.sum()
    month_starts = pd.date_range("2026-01-01", "2026-12-01", freq="MS")
    month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 5]  # up to Dec 5, 2026

    customer_pool = [f"C{2001 + i}" for i in range(180)]
    affinity_lookup: dict[str, list[str]] = {}
    for group in AFFINITY_GROUPS:
        for pid in group:
            affinity_lookup.setdefault(pid, []).extend([g for g in group if g != pid])

    rows = []
    tx_counter = 1
    order_counter = 1

    while len(rows) < num_transactions:
        order_id = f"ORD-{10000 + order_counter}"
        order_counter += 1
        customer_id = str(rng.choice(customer_pool))

        month_idx = int(rng.choice(len(month_starts), p=month_weights))
        day_offset = int(rng.integers(0, month_days[month_idx]))
        order_date = (month_starts[month_idx] + pd.Timedelta(days=day_offset)).strftime("%Y-%m-%d")

        # Pending orders occur mostly in recent months (Nov/Dec)
        if month_idx >= 10:
            status = str(rng.choice(["Completed", "Pending", "Cancelled"], p=[0.74, 0.18, 0.08]))
        else:
            status = str(rng.choice(["Completed", "Pending", "Cancelled"], p=[0.86, 0.06, 0.08]))

        # Multi-item baskets (1 to 3 items per order)
        remaining = num_transactions - len(rows)
        basket_size = min(int(rng.choice([1, 2, 3], p=[0.58, 0.30, 0.12])), remaining)

        anchor_pid = str(rng.choice(product_ids, p=probs))
        basket_pids = [anchor_pid]
        while len(basket_pids) < basket_size:
            candidates = affinity_lookup.get(anchor_pid, [])
            if candidates and rng.random() < 0.70:
                next_pid = str(rng.choice(candidates))
            else:
                next_pid = str(rng.choice(product_ids, p=probs))
            if next_pid not in basket_pids:
                basket_pids.append(next_pid)
            else:
                # Fallback to any unused product
                unused = [p for p in product_ids if p not in basket_pids]
                if not unused:
                    break
                basket_pids.append(str(rng.choice(unused)))

        for pid in basket_pids:
            base_price = float(price_map[pid])
            # Occasional small discount (0%, 5%, 10%) keeping price strictly >= 0
            discount = float(rng.choice([1.0, 0.95, 0.90], p=[0.75, 0.15, 0.10]))
            unit_price = round(max(0.01, base_price * discount), 2)
            quantity = int(rng.choice([1, 2, 3, 4], p=[0.62, 0.24, 0.10, 0.04]))

            rows.append(
                {
                    "transaction_id": f"TX-{tx_counter:05d}",
                    "order_id": order_id,
                    "customer_id": customer_id,
                    "product_id": pid,
                    "order_date": order_date,
                    "quantity": quantity,
                    "unit_price": unit_price,
                    "order_status": status,
                }
            )
            tx_counter += 1

    products_out = products_df.drop(columns=["_demand_weight"])
    sales_out = pd.DataFrame(rows).sort_values(["order_date", "transaction_id"]).reset_index(drop=True)

    products_out.to_csv(output_dir / "products.csv", index=False)
    sales_out.to_csv(output_dir / "sales.csv", index=False)
    return products_out, sales_out


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    products, sales = generate_datasets(base_dir)
    print(f"Generated {len(products)} products and {len(sales)} sales transactions in {base_dir}")
