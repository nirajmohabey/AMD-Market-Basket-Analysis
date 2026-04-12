from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from recommendation.engine import RecommendationEngine


def test_recommend_endpoint() -> None:
    id_to_name = {1: "Alice", 2: "Bob"}
    singletons = {1: 100, 2: 90}
    pairs = {frozenset((1, 2)): 50}
    eng = RecommendationEngine(
        id_to_name=id_to_name,
        singleton_support=singletons,
        pair_support=pairs,
        n_transactions=100,
        min_confidence=0.3,
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.json"
        RecommendationEngine.save(eng, p)
        app = create_app(p)
        client = TestClient(app)
        r = client.get("/health")
        assert r.status_code == 200
        r2 = client.get("/recommend", params={"item": "Alice"})
        assert r2.status_code == 200
        body = r2.json()
        assert body["query"] == "Alice"
        assert len(body["rules"]) >= 1
