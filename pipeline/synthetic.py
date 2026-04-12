"""Synthetic baskets for tests and benchmarks without external CSV."""

from __future__ import annotations

import random
from collections.abc import Sequence


def make_synthetic_baskets(
    n_transactions: int,
    n_items: int,
    avg_basket_size: int,
    seed: int = 42,
) -> list[frozenset[int]]:
    rng = random.Random(seed)
    out: list[frozenset[int]] = []
    for _ in range(n_transactions):
        size = max(2, int(rng.gauss(avg_basket_size, 1.5)))
        size = min(size, n_items)
        items = rng.sample(range(1, n_items + 1), k=size)
        out.append(frozenset(items))
    return out


def trivial_id_map(transactions: Sequence[frozenset[int]]) -> tuple[dict[int, str], dict[str, int]]:
    items = sorted({i for t in transactions for i in t})
    id_to_name = {i: f"item_{i}" for i in items}
    name_to_id = {f"item_{i}": i for i in items}
    return id_to_name, name_to_id
