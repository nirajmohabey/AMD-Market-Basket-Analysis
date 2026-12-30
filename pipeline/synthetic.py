"""Synthetic baskets for tests and benchmarks without external CSV."""

from __future__ import annotations

import random
from collections.abc import Sequence
from itertools import combinations


def make_synthetic_baskets(
    n_transactions: int,
    n_items: int,
    avg_basket_size: int,
    seed: int = 42,
    groups: Sequence[Sequence[int]] = (),
    group_rate: float = 0.02,
) -> list[frozenset[int]]:
    """Draw items at random, and add each group of related items to a share of the baskets.

    Without groups no real association exists, and every rule found is chance. That is fine for
    timing the algorithms. With groups there is a known answer to look for.
    """
    if any(item not in range(1, n_items + 1) for group in groups for item in group):
        raise ValueError("Planted items must be among the drawn items")
    rng = random.Random(seed)
    out: list[frozenset[int]] = []
    for _ in range(n_transactions):
        size = max(2, int(rng.gauss(avg_basket_size, 1.5)))
        size = min(size, n_items)
        items = set(rng.sample(range(1, n_items + 1), k=size))
        for group in groups:
            if rng.random() < group_rate:
                items.update(group)
        out.append(frozenset(items))
    return out


def trivial_id_map(transactions: Sequence[frozenset[int]]) -> tuple[dict[int, str], dict[str, int]]:
    items = sorted({i for t in transactions for i in t})
    id_to_name = {i: f"item_{i}" for i in items}
    name_to_id = {f"item_{i}": i for i in items}
    return id_to_name, name_to_id


def group_recovery(
    pair_support: dict[frozenset[int], int],
    singleton_support: dict[int, int],
    n_transactions: int,
    groups: Sequence[Sequence[int]],
) -> dict[str, int | float]:
    """Compare the strongest pairs, by lift, with the pairs that were planted."""
    planted = {frozenset(pair) for group in groups for pair in combinations(group, 2)}

    def lift(pair: frozenset[int]) -> float:
        a, b = pair
        return pair_support[pair] * n_transactions / (singleton_support[a] * singleton_support[b])

    ranked = sorted(pair_support, key=lambda pair: (-lift(pair), sorted(pair)))
    found = planted & set(ranked[: len(planted)])
    others = [lift(pair) for pair in ranked if pair not in planted]
    return {
        "planted_pairs": len(planted),
        "found_at_the_top": len(found),
        "lowest_planted_lift": round(min((lift(pair) for pair in planted & set(ranked)), default=0.0), 2),
        "highest_other_lift": round(max(others, default=0.0), 2),
    }
