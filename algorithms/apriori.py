from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterable, Sequence

FrequentItemsets = dict[frozenset[int], int]


def _count_itemsets(
    transactions: Sequence[frozenset[int]],
    candidates: Iterable[frozenset[int]],
) -> dict[frozenset[int], int]:
    candidates = list(candidates)
    if not candidates:
        return {}
    counts: dict[frozenset[int], int] = {c: 0 for c in candidates}
    for basket in transactions:
        for c in candidates:
            if c <= basket:
                counts[c] += 1
    return {c: v for c, v in counts.items() if v > 0}


def _join_and_prune(
    prev_frequent: Sequence[frozenset[int]],
) -> list[frozenset[int]]:
    """Generate candidate k-itemsets from frequent (k-1)-itemsets (Apriori join + prune)."""
    # Lexicographic sort so the double loop visits every unordered pair of (k-1)-itemsets once.
    prev_list = sorted(sorted(fs) for fs in prev_frequent)
    prev_set = set(prev_frequent)
    k = len(prev_list[0]) + 1 if prev_list else 0
    if k <= 1:
        return []

    candidates: list[frozenset[int]] = []
    for i in range(len(prev_list)):
        for j in range(i + 1, len(prev_list)):
            if prev_list[i][:-1] != prev_list[j][:-1]:
                continue
            if prev_list[i][-1] >= prev_list[j][-1]:
                continue
            new_items = prev_list[i] + [prev_list[j][-1]]
            c = frozenset(new_items)
            if len(c) != k:
                continue
            ok = True
            for subset in itertools.combinations(sorted(c), k - 1):
                if frozenset(subset) not in prev_set:
                    ok = False
                    break
            if ok:
                candidates.append(c)
    return candidates


def mine_apriori(
    transactions: Sequence[frozenset[int]],
    min_support: int,
    max_itemset_size: int = 3,
) -> FrequentItemsets:
    """
    Apriori over baskets (as frozensets of item ids). Returns all frequent itemsets
    from size 1 through max_itemset_size (inclusive), keyed by frozenset.
    """
    if min_support < 1:
        raise ValueError("min_support must be at least 1")
    if max_itemset_size < 1:
        raise ValueError("max_itemset_size must be at least 1")

    n_tx = len(transactions)
    if n_tx == 0:
        return {}

    singleton_counts: Counter[int] = Counter()
    for basket in transactions:
        for item in basket:
            singleton_counts[item] += 1

    current: list[frozenset[int]] = [
        frozenset([item]) for item, c in singleton_counts.items() if c >= min_support
    ]
    result: FrequentItemsets = {
        frozenset([item]): singleton_counts[item]
        for item, c in singleton_counts.items()
        if c >= min_support
    }

    for k in range(2, max_itemset_size + 1):
        if not current:
            break
        candidates = _join_and_prune(current)
        if not candidates:
            break
        counts = _count_itemsets(transactions, candidates)
        current = [c for c, v in counts.items() if v >= min_support]
        for c in current:
            result[c] = counts[c]

    return result
