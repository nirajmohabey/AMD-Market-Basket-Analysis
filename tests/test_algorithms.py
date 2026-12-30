from __future__ import annotations

import pytest

from algorithms.apriori import mine_apriori
from algorithms import fp_growth
from algorithms.fp_growth import mine_fp_growth
from algorithms.hashing import pair_bucket
from algorithms.pcy import mine_pcy_pairs
from evaluation.correctness import compare_itemsets, compare_pair_mining, pairs_from_itemsets
from pipeline.synthetic import make_synthetic_baskets


def test_pair_bucket_deterministic() -> None:
    assert pair_bucket(3, 7, 1000) == pair_bucket(7, 3, 1000)
    a = pair_bucket(1, 2, 1_000_003)
    b = pair_bucket(1, 2, 1_000_003)
    assert a == b


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_apriori_pcy_fp_agree(seed: int) -> None:
    txs = make_synthetic_baskets(400, n_items=80, avg_basket_size=6, seed=seed)
    ms = 5
    buckets = 50021
    ap = mine_apriori(txs, ms, max_itemset_size=3)
    fp = mine_fp_growth(txs, ms, max_itemset_size=3)
    ok, msgs = compare_itemsets(ap, fp)
    assert ok, msgs

    pairs_ap = pairs_from_itemsets(ap)
    _, pairs_pcy = mine_pcy_pairs(txs, ms, buckets)
    ok2, msgs2 = compare_pair_mining(pairs_ap, pairs_pcy)
    assert ok2, msgs2


def test_apriori_pairs_only_matches_fp_size2() -> None:
    txs = make_synthetic_baskets(200, n_items=40, avg_basket_size=5, seed=99)
    ms = 4
    ap2 = mine_apriori(txs, ms, max_itemset_size=2)
    fp2 = mine_fp_growth(txs, ms, max_itemset_size=2)
    ok, msgs = compare_itemsets(ap2, fp2)
    assert ok, msgs


def test_fp_tree_shares_prefixes_of_common_items(monkeypatch: pytest.MonkeyPatch) -> None:
    """Common items go nearest the root. The other order builds almost one path per basket."""
    created = 0
    node = fp_growth.FPNode

    def counting(*args):
        nonlocal created
        created += 1
        return node(*args)

    monkeypatch.setattr(fp_growth, "FPNode", counting)
    # Item 0 is in every basket. Each basket also has its own pair of rarer items.
    baskets = [frozenset({0, 1 + i % 20, 100 + i % 5}) for i in range(200)]
    fp_growth.mine_fp_growth(baskets, min_support=2, max_itemset_size=1)
    root, common, middle, rare = 1, 1, 5, 20
    assert created == root + common + middle + rare


def test_small_tree_order_example() -> None:
    baskets = [frozenset(b) for b in ({1, 2, 3}, {1, 2}, {1, 3}, {1}, {2, 3})]
    assert mine_fp_growth(baskets, 2, 3) == {
        frozenset({1}): 4, frozenset({2}): 3, frozenset({3}): 3,
        frozenset({1, 2}): 2, frozenset({1, 3}): 2, frozenset({2, 3}): 2,
    }
