from __future__ import annotations

import pytest

from algorithms.apriori import mine_apriori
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
