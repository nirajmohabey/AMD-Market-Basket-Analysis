"""The default data has a known answer, and the algorithms must find it."""
import pytest

from algorithms.apriori import mine_apriori
from algorithms.pcy import mine_pcy_pairs
from configs.settings import load_settings
from evaluation.correctness import pairs_from_itemsets
from pipeline.synthetic import group_recovery, make_synthetic_baskets

GROUPS = [[5, 6, 7], [20, 40]]


def mine(groups):
    baskets = make_synthetic_baskets(3000, 100, 6, seed=3, groups=groups, group_rate=0.03)
    itemsets = mine_apriori(baskets, 8, max_itemset_size=2)
    singles = {item: count for key, count in itemsets.items() if len(key) == 1 for item in key}
    return baskets, pairs_from_itemsets(itemsets), singles


def test_planted_pairs_are_the_strongest():
    baskets, pairs, singles = mine(GROUPS)
    result = group_recovery(pairs, singles, len(baskets), GROUPS)
    assert result["planted_pairs"] == result["found_at_the_top"] == 4
    assert result["lowest_planted_lift"] > 1.5 * result["highest_other_lift"]
    assert mine_pcy_pairs(baskets, 8, 10_007)[1] == pairs


def test_random_baskets_have_nothing_to_find():
    baskets, pairs, singles = mine([])
    assert group_recovery(pairs, singles, len(baskets), GROUPS)["found_at_the_top"] <= 1


def test_groups_must_use_known_items():
    with pytest.raises(ValueError, match="Planted"):
        make_synthetic_baskets(10, 5, 3, groups=[[4, 6]])


def test_default_config_plants_groups():
    synthetic = load_settings().synthetic
    assert synthetic.planted_groups and max(map(max, synthetic.planted_groups)) <= synthetic.n_items
