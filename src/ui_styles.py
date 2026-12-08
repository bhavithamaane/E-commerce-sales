"""Custom CSS and HTML card helpers for an attractive Streamlit web interface."""

from __future__ import annotations

import html
import streamlit as st


def inject_custom_css() -> None:
    """Inject modern glassmorphic & e-commerce UI styles into Streamlit."""
    st.markdown(
        """
        <style>
        /* Main container spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #1E1B4B 0%, #312E81 48%, #0284C7 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 18px;
            box-shadow: 0 12px 30px rgba(30, 27, 75, 0.22);
            margin-bottom: 1.4rem;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.95rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.98rem;
            color: rgba(255, 255, 255, 0.88);
        }

        /* Role Badges */
        .role-pill {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
        }
        .role-admin {
            background: linear-gradient(90deg, #4F46E5, #7C3AED);
            color: #FFFFFF;
        }
        .role-customer {
            background: linear-gradient(90deg, #059669, #0D9488);
            color: #FFFFFF;
        }

        /* Metric & Feature Cards */
        div[data-testid="stMetric"] {
            background: rgba(99, 102, 241, 0.06);
            border: 1px solid rgba(99, 102, 241, 0.22);
            padding: 0.9rem 1rem;
            border-radius: 14px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        }

        /* Product Cards */
        .product-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 16px;
            padding: 1.1rem 1.2rem;
            margin-bottom: 0.75rem;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        .product-card:hover {
            border-color: #6366F1;
        }
        .product-cat {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #38BDF8;
            margin-bottom: 0.25rem;
        }
        .product-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .product-meta {
            font-size: 0.88rem;
            opacity: 0.85;
        }
        .product-price {
            font-size: 1.25rem;
            font-weight: 800;
            color: #10B981;
            margin-top: 0.45rem;
        }

        /* Login Showcase Cards */
        .auth-info-box {
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-top: 0.85rem;
            font-size: 0.88rem;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 8px 16px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badge_text: str = "", badge_role: str = "admin") -> None:
    """Render a styled gradient hero header."""
    badge_html = ""
    if badge_text:
        cls = "role-admin" if badge_role == "admin" else "role-customer"
        badge_html = f'<div class="role-pill {cls}">{html.escape(badge_text)}</div>'

    st.markdown(
        f"""
        <div class="hero-banner">
            {badge_html}
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_product_card(
    product_id: str,
    product_name: str,
    category: str,
    unit_price: float,
    rating: float,
    extra_badge: str = "",
) -> None:
    """Render an attractive e-commerce product card."""
    badge_line = f" • {html.escape(extra_badge)}" if extra_badge else ""
    st.markdown(
        f"""
        <div class="product-card">
            <div class="product-cat">{html.escape(category)} • {html.escape(product_id)}</div>
            <div class="product-title">{html.escape(product_name)}</div>
            <div class="product-meta">Rating: ★ {rating:.1f} / 5.0{badge_line}</div>
            <div class="product-price">${unit_price:,.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
