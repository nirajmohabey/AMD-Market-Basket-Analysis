from __future__ import annotations

from collections.abc import Mapping

from algorithms.apriori import mine_apriori


def pairs_from_itemsets(itemsets: Mapping[frozenset[int], int]) -> dict[frozenset[int], int]:
    return {fs: c for fs, c in itemsets.items() if len(fs) == 2}


def singletons_from_itemsets(itemsets: Mapping[frozenset[int], int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for fs, c in itemsets.items():
        if len(fs) == 1:
            out[next(iter(fs))] = c
    return out


def compare_pair_mining(
    apriori_pairs: Mapping[frozenset[int], int],
    other_pairs: Mapping[frozenset[int], int],
) -> tuple[bool, list[str]]:
    """Return (ok, messages)."""
    msgs: list[str] = []
    if apriori_pairs.keys() != other_pairs.keys():
        only_a = set(apriori_pairs) - set(other_pairs)
        only_b = set(other_pairs) - set(apriori_pairs)
        if only_a:
            msgs.append(f"Only in Apriori: {len(only_a)} pairs (sample: {next(iter(only_a))})")
        if only_b:
            msgs.append(f"Only in other: {len(only_b)} pairs (sample: {next(iter(only_b))})")
    mismatched = [
        k
        for k in apriori_pairs
        if k in other_pairs and apriori_pairs[k] != other_pairs[k]
    ]
    if mismatched:
        k = mismatched[0]
        msgs.append(
            f"Count mismatch on {k}: apriori={apriori_pairs[k]} other={other_pairs[k]}"
        )
    ok = not msgs
    return ok, msgs


def compare_itemsets(
    a: Mapping[frozenset[int], int],
    b: Mapping[frozenset[int], int],
) -> tuple[bool, list[str]]:
    """Two mining results should agree on keys and supports (e.g. Apriori vs FP-Growth)."""
    msgs: list[str] = []
    keys_a, keys_b = set(a), set(b)
    if keys_a != keys_b:
        only_a = keys_a - keys_b
        only_b = keys_b - keys_a
        if only_a:
            msgs.append(f"Only in first: {len(only_a)} (e.g. {next(iter(only_a))})")
        if only_b:
            msgs.append(f"Only in second: {len(only_b)} (e.g. {next(iter(only_b))})")
    for k in keys_a & keys_b:
        if a[k] != b[k]:
            msgs.append(f"Support mismatch {k}: first={a[k]} second={b[k]}")
    ok = not msgs
    return ok, msgs


def apriori_pairs_reference(
    transactions: list[frozenset[int]],
    min_support: int,
) -> dict[frozenset[int], int]:
    itemsets = mine_apriori(transactions, min_support, max_itemset_size=2)
    return pairs_from_itemsets(itemsets)
