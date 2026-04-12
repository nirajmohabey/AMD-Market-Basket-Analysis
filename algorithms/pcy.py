from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations

import numpy as np

from algorithms.hashing import pair_bucket

FrequentPairs = dict[frozenset[int], int]
FrequentSingletons = dict[int, int]


def mine_pcy_pairs(
    transactions: Sequence[frozenset[int]],
    min_support: int,
    num_buckets: int,
) -> tuple[FrequentSingletons, FrequentPairs]:
    """
    PCY for frequent pairs: pass 1 counts singletons and hashes pairs into buckets;
    pass 2 counts only pairs whose bucket is frequent (bitmap) and both ends frequent.
    """
    if min_support < 1:
        raise ValueError("min_support must be at least 1")

    singleton_counts: dict[int, int] = defaultdict(int)
    bucket_counts = np.zeros(num_buckets, dtype=np.int64)

    for basket in transactions:
        items = list(basket)
        for item in items:
            singleton_counts[item] += 1
        for a, b in combinations(sorted(items), 2):
            idx = pair_bucket(a, b, num_buckets)
            bucket_counts[idx] += 1

    frequent_items = {i: c for i, c in singleton_counts.items() if c >= min_support}
    bitmap = bucket_counts >= min_support

    pair_counts: dict[frozenset[int], int] = defaultdict(int)
    freq_set = frequent_items

    for basket in transactions:
        items = sorted(i for i in basket if i in freq_set)
        for a, b in combinations(items, 2):
            if not bitmap[pair_bucket(a, b, num_buckets)]:
                continue
            key = frozenset((a, b))
            pair_counts[key] += 1

    frequent_pairs = {p: c for p, c in pair_counts.items() if c >= min_support}
    return frequent_items, frequent_pairs
