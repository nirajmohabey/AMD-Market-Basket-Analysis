from __future__ import annotations

from recommendation.engine import RecommendationEngine


def test_recommendation_engine() -> None:
    id_to_name = {1: "Alice", 2: "Bob", 3: "Carol"}
    singletons = {1: 100, 2: 80, 3: 60}
    pairs = {
        frozenset((1, 2)): 40,
        frozenset((1, 3)): 30,
    }
    eng = RecommendationEngine(
        id_to_name=id_to_name,
        singleton_support=singletons,
        pair_support=pairs,
        n_transactions=200,
        min_confidence=0.25,
    )
    rules = eng.recommend("Alice", top_k=5)
    assert len(rules) >= 1
    names = {r.consequent for r in rules}
    assert "Bob" in names or "Carol" in names
