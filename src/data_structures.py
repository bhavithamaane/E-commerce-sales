"""Custom Stack (LIFO) and Queue (FIFO) data structures."""

from __future__ import annotations

from collections import deque
from typing import Any


class RecentlyViewedStack:
    """LIFO Stack to maintain recently viewed products."""

    def __init__(self, max_size: int | None = 20, deduplicate: bool = False) -> None:
        if max_size is not None and max_size <= 0:
            raise ValueError("max_size must be positive when provided.")
        self._items: list[Any] = []
        self.max_size = max_size
        self.deduplicate = deduplicate

    def push(self, item: Any) -> None:
        """Push a product onto the top of the stack."""
        if self.deduplicate:
            item_key = item.get("product_id") if isinstance(item, dict) else item
            self._items = [
                existing
                for existing in self._items
                if (existing.get("product_id") if isinstance(existing, dict) else existing)
                != item_key
            ]

        self._items.append(item)
        if self.max_size is not None and len(self._items) > self.max_size:
            self._items.pop(0)

    def pop(self) -> Any:
        """Remove and return the most recently viewed product."""
        if self.is_empty():
            raise IndexError("Cannot pop from an empty stack.")
        return self._items.pop()

    def peek(self) -> Any | None:
        """Return the most recently viewed product without removing it."""
        if self.is_empty():
            return None
        return self._items[-1]

    def is_empty(self) -> bool:
        """Return True when no items are in the stack."""
        return len(self._items) == 0

    def size(self) -> int:
        """Return the number of items currently in the stack."""
        return len(self._items)

    def clear(self) -> None:
        """Remove all items from the stack."""
        self._items.clear()

    def to_list(self) -> list[Any]:
        """Return items from most recently viewed (top) to oldest (bottom)."""
        return list(reversed(self._items))


class PendingOrderQueue:
    """FIFO Queue to maintain and process pending orders."""

    def __init__(self, initial_orders: list[Any] | None = None) -> None:
        self._queue: deque[Any] = deque()
        if initial_orders:
            for order in initial_orders:
                self.enqueue(order)

    def enqueue(self, order: Any) -> None:
        """Add a pending order to the back of the queue."""
        self._queue.append(order)

    def dequeue(self) -> Any:
        """Remove and return the oldest pending order from the front of the queue."""
        if self.is_empty():
            raise IndexError("Cannot dequeue from an empty queue.")
        return self._queue.popleft()

    def peek(self) -> Any | None:
        """Return the next pending order at the front without removing it."""
        if self.is_empty():
            return None
        return self._queue[0]

    def is_empty(self) -> bool:
        """Return True when no pending orders remain in the queue."""
        return len(self._queue) == 0

    def size(self) -> int:
        """Return the number of pending orders in the queue."""
        return len(self._queue)

    def clear(self) -> None:
        """Remove all orders from the queue."""
        self._queue.clear()

    def to_list(self) -> list[Any]:
        """Return pending orders in FIFO order (front to back)."""
        return list(self._queue)
