"""Mining and lookup agree on which names are the same item."""
import json

import pytest

from algorithms.apriori import mine_apriori
from evaluation.correctness import pairs_from_itemsets, singletons_from_itemsets
from pipeline.basket_builder import build_baskets_from_actors_csv
from recommendation.engine import RecommendationEngine


def engine_for(tmp_path, text, min_support):
    source = tmp_path / "actors.csv"
    source.write_text(text, encoding="utf-8")
    data = build_baskets_from_actors_csv(source)
    sets = mine_apriori(data.transactions, min_support, max_itemset_size=2)
    engine = RecommendationEngine(data.id_to_name, singletons_from_itemsets(sets),
                                  pairs_from_itemsets(sets), len(data.transactions))
    return data, engine


def test_two_baskets_share_support_across_spellings(tmp_path):
    data, engine = engine_for(tmp_path, "id,name\n1,Alice\n1,Bob\n2,ALICE\n2,bob \n", 2)
    assert data.id_to_name == {1: "Alice", 2: "Bob"}
    path = tmp_path / "model.json"
    RecommendationEngine.save(engine, path)
    for model in (engine, RecommendationEngine.load(path)):
        for query in ("alice", " ALICE "):
            (rule,) = model.recommend(query)
            assert (rule.consequent, rule.support, rule.confidence) == ("Bob", 2, 1.0)


def test_spellings_in_one_basket_are_one_item(tmp_path):
    data, _ = engine_for(tmp_path, "id,name\n1,Alice\n1,alice\n2,Straße\n2,STRASSE\n2,Bob\n", 1)
    # The first basket holds one item, so it falls below the minimum basket size.
    assert [len(b) for b in data.transactions] == [2]


def test_old_model_with_split_names_is_refused(tmp_path):
    _, engine = engine_for(tmp_path, "id,name\n1,Alice\n1,Bob\n", 1)
    path = tmp_path / "model.json"
    RecommendationEngine.save(engine, path)
    payload = json.loads(path.read_text())
    payload["id_to_name"]["9"] = "ALICE"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mine"):
        RecommendationEngine.load(path)
