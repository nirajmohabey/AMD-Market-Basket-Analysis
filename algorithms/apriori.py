from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from math import comb

FrequentItemsets = dict[frozenset[int], int]


MAX_CANDIDATES = 200_000
MAX_LEVEL_VISITS = 2_000_000
MAX_ITEMSET_SIZE = 5


def _count_level(transactions, previous, k):
    # Enumerate only candidates present in a basket. Bound the number of
    # combinations before iterating and keep counts only for viable subsets.
    visits = sum(comb(len(basket), k) for basket in transactions)
    if visits > MAX_LEVEL_VISITS:
        raise ValueError("Apriori level work limit exceeded")
    prefixes = Counter(tuple(sorted(items))[:-1] for items in previous)
    possible_joins = sum(comb(size, 2) for size in prefixes.values())
    if min(visits, possible_joins) > MAX_CANDIDATES:
        raise ValueError("Apriori candidate limit exceeded")
    counts = Counter()
    for basket in transactions:
        for items in itertools.combinations(basket, k):
            if k > 2 and any(
                frozenset(subset) not in previous
                for subset in itertools.combinations(items, k - 1)
            ):
                continue
            candidate = frozenset(items)
            if candidate not in counts and len(counts) >= MAX_CANDIDATES:
                raise ValueError("Apriori candidate limit exceeded")
            counts[candidate] += 1
    return counts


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
    if not 1 <= max_itemset_size <= MAX_ITEMSET_SIZE:
        raise ValueError(f"max_itemset_size must be between 1 and {MAX_ITEMSET_SIZE}")

    singletons = Counter(item for basket in transactions for item in basket)
    frequent = {item for item, count in singletons.items() if count >= min_support}
    if len(frequent) > MAX_CANDIDATES:
        raise ValueError("Apriori singleton limit exceeded")
    result = {frozenset([item]): singletons[item] for item in frequent}
    previous = set(result)
    filtered = [basket.intersection(frequent) for basket in transactions]
    for k in range(2, max_itemset_size + 1):
        if len(previous) < k:
            break
        counts = _count_level(filtered, previous, k)
        previous = {items for items, count in counts.items() if count >= min_support}
        if len(result) + len(previous) > MAX_CANDIDATES:
            raise ValueError("Apriori result limit exceeded")
        result.update({items: counts[items] for items in previous})
        del counts
    return result
