"""Matplotlib visualization builders for sales trends, categories, and product rankings."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def plot_monthly_sales_trends(monthly_df: pd.DataFrame) -> Figure:
    """Create a Matplotlib dual-panel chart for Monthly Revenue and MoM Sales Growth."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]}
    )

    if monthly_df.empty:
        ax1.text(0.5, 0.5, "No completed sales in selected range", ha="center", va="center")
        ax1.axis("off")
        ax2.axis("off")
        fig.tight_layout()
        return fig

    months = monthly_df["order_month"].tolist()
    revenues = monthly_df["revenue"].to_numpy(dtype=float)
    growth = monthly_df["mom_growth_pct"].to_numpy(dtype=float)
    x = np.arange(len(months))

    # Top panel: Revenue bars + trend line
    bars = ax1.bar(x, revenues, width=0.58, color="#2563EB", alpha=0.82, label="Monthly Revenue")
    ax1.plot(x, revenues, color="#0F172A", marker="o", linewidth=2, markersize=5, label="Trend")
    ax1.set_title("Monthly Completed Sales Revenue & Growth Trend", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Revenue ($)")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    _apply_clean_style(ax1)
    ax1.legend(loc="upper left", frameon=False)

    for bar, val in zip(bars, revenues):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val,
            f"${val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1E293B",
        )

    # Bottom panel: MoM Growth %
    valid_growth = np.nan_to_num(growth, nan=0.0)
    colors = ["#16A34A" if v >= 0 else "#DC2626" for v in valid_growth]
    ax2.bar(x, valid_growth, width=0.52, color=colors, alpha=0.85)
    ax2.axhline(0, color="#64748B", linewidth=1)
    ax2.set_ylabel("MoM Growth (%)")
    ax2.set_xlabel("Month")
    ax2.set_xticks(x)
    ax2.set_xticklabels(months, rotation=30, ha="right")
    _apply_clean_style(ax2)

    for idx, raw_g in enumerate(growth):
        if not np.isnan(raw_g):
            va = "bottom" if raw_g >= 0 else "top"
            ax2.text(idx, raw_g, f"{raw_g:+.1f}%", ha="center", va=va, fontsize=8)

    fig.tight_layout()
    return fig


def plot_category_revenue(category_df: pd.DataFrame) -> Figure:
    """Create a Matplotlib horizontal bar chart for category-wise completed revenue."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))

    if category_df.empty:
        ax.text(0.5, 0.5, "No category sales data available", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig

    ordered = category_df.sort_values("revenue", ascending=True)
    categories = ordered["category"].tolist()
    revenues = ordered["revenue"].to_numpy(dtype=float)
    shares = ordered["revenue_share_pct"].to_numpy(dtype=float)

    palette = plt.cm.Blues(np.linspace(0.45, 0.88, len(categories)))
    bars = ax.barh(categories, revenues, color=palette, height=0.6)

    ax.set_title("Category-Wise Completed Revenue", fontsize=12, fontweight="bold")
    ax.set_xlabel("Completed Revenue ($)")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_xlim(0, max(revenues) * 1.22 if len(revenues) else 1)

    for bar, rev, share in zip(bars, revenues, shares):
        ax.text(
            rev + (max(revenues) * 0.015),
            bar.get_y() + bar.get_height() / 2,
            f"${rev:,.0f} ({share:.1f}%)",
            va="center",
            fontsize=8.5,
            color="#1E293B",
        )

    fig.tight_layout()
    return fig


def plot_top_products(top_df: pd.DataFrame, metric: str = "total_revenue") -> Figure:
    """Create a Matplotlib horizontal bar chart for Top 10 selling products."""
    fig, ax = plt.subplots(figsize=(9, 5))

    if top_df.empty:
        ax.text(0.5, 0.5, "No product sales data available", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig

    ordered = top_df.iloc[::-1]
    labels = [f"{pid} - {name[:26]}" for pid, name in zip(ordered["product_id"], ordered["product_name"])]
    values = ordered[metric].to_numpy(dtype=float)

    bars = ax.barh(labels, values, color="#0D9488", alpha=0.88, height=0.62)
    is_currency = metric == "total_revenue"
    title_metric = "Revenue" if is_currency else "Units Sold"
    ax.set_title(f"Top {len(ordered)} Selling Products (Ranked by {title_metric})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Completed Revenue ($)" if is_currency else "Units Sold")
    if is_currency:
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_xlim(0, (max(values) * 1.18) if max(values) > 0 else 1)

    for bar, val in zip(bars, values):
        label = f"${val:,.0f}" if is_currency else f"{int(val):,} units"
        ax.text(
            val + ((max(values) * 0.015) if max(values) > 0 else 0.05),
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=8.5,
            color="#0F172A",
        )

    fig.tight_layout()
    return fig
