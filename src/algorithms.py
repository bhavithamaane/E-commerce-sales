"""Custom Binary Search and Quick Sort implementations."""

from __future__ import annotations

from typing import Any, Sequence


def sort_products_by_id(products: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return products sorted ascending by normalized product_id for binary search."""
    return sorted(products, key=lambda item: str(item["product_id"]).strip().upper())


def binary_search_product(
    sorted_products: Sequence[dict[str, Any]],
    target_product_id: str,
) -> tuple[int, dict[str, Any] | None]:
    """Locate a product by product_id using iterative binary search.

    Args:
        sorted_products: Sequence of product dicts sorted ascending by `product_id`.
        target_product_id: Product ID to locate (case-insensitive, trimmed).

    Returns:
        Tuple of `(index, product_dict)` if found, else `(-1, None)`.
    """
    target = str(target_product_id).strip().upper()
    if not target or not sorted_products:
        return -1, None

    low = 0
    high = len(sorted_products) - 1

    while low <= high:
        mid = (low + high) // 2
        mid_id = str(sorted_products[mid]["product_id"]).strip().upper()
        if mid_id == target:
            return mid, sorted_products[mid]
        if mid_id < target:
            low = mid + 1
        else:
            high = mid - 1

    return -1, None


def quick_sort_products(
    products: Sequence[dict[str, Any]],
    key: str = "total_revenue",
    reverse: bool = True,
) -> list[dict[str, Any]]:
    """Rank products based on sales metrics using 3-way Quick Sort.

    Args:
        products: Sequence of product performance dictionaries.
        key: Numeric field name to rank by (e.g. 'total_revenue' or 'units_sold').
        reverse: When True, sorts descending (highest sales first).

    Returns:
        New list of product dictionaries sorted by `(item[key], item['product_id'])`.
    """
    items = list(products)
    if len(items) <= 1:
        return items

    pivot_item = items[len(items) // 2]
    pivot_val = float(pivot_item.get(key, 0.0))

    lower: list[dict[str, Any]] = []
    equal: list[dict[str, Any]] = []
    higher: list[dict[str, Any]] = []

    for item in items:
        val = float(item.get(key, 0.0))
        if val < pivot_val:
            lower.append(item)
        elif val > pivot_val:
            higher.append(item)
        else:
            equal.append(item)

    # Deterministic tie-breaking by product_id ascending
    equal.sort(key=lambda item: str(item.get("product_id", "")))

    if reverse:
        return (
            quick_sort_products(higher, key=key, reverse=True)
            + equal
            + quick_sort_products(lower, key=key, reverse=True)
        )
    return (
        quick_sort_products(lower, key=key, reverse=False)
        + equal
        + quick_sort_products(higher, key=key, reverse=False)
    )
