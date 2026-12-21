import csv

import pytest
from fastapi.testclient import TestClient

import main
from algorithms import apriori
from api.app import create_app
from pipeline import basket_builder
from recommendation.engine import RecommendationEngine


@pytest.fixture
def model(tmp_path):
    engine = RecommendationEngine(
        {1: "Actor A", 2: "Actor B"}, {1: 2, 2: 3}, {frozenset((1, 2)): 2}, 4
    )
    path = tmp_path / "model.json"
    RecommendationEngine.save(engine, path)
    return path


def test_lookup_is_bounded_and_resolves_once(model, monkeypatch):
    calls = []
    resolve = RecommendationEngine.resolve_item

    def counted(self, item):
        calls.append(item)
        return resolve(self, item)

    monkeypatch.setattr(RecommendationEngine, "resolve_item", counted)
    with TestClient(create_app(model)) as client:
        for item in ["", "   ", "x" * 129]:
            assert client.get("/recommend", params={"item": item}).status_code == 422
        assert client.get("/recommend", params={"item": "a" * 2048}).status_code == 414
        assert not calls
        response = client.get("/recommend", params={"item": "Actor"})
        assert response.status_code == 404 and response.json() == {"detail": "Unknown item"}
        assert client.get("/recommend", params={"item": " actor A "}).status_code == 200
        assert calls == ["Actor", "actor A"]


@pytest.mark.parametrize("name", ["A\x00B", "A\x1bB", "A\x90B", "A\u202eB", "A\nB", "A" * 129])
def test_item_labels_must_be_printable_and_bounded(tmp_path, name):
    path = tmp_path / "items.csv"
    with path.open("w", encoding="utf-8", newline="") as target:
        csv.writer(target).writerows([["id", "name"], [1, name]])
    with pytest.raises(ValueError, match="item name"):
        basket_builder.build_baskets_from_actors_csv(path)


@pytest.mark.parametrize("limit", ["MAX_CSV_BYTES", "MAX_ROWS", "MAX_ITEMS", "MAX_BASKETS", "MAX_BASKET_SIZE"])
def test_csv_limits_apply_before_sampling(tmp_path, monkeypatch, limit):
    path = tmp_path / "items.csv"
    path.write_text("id,name\n1,A\n1,B\n2,C\n")
    monkeypatch.setattr(basket_builder, limit, 1)
    with pytest.raises(ValueError, match="limit|too many"):
        basket_builder.build_baskets_from_actors_csv(path, sample_fraction=0)


def test_candidate_and_work_budgets(monkeypatch):
    baskets = [frozenset(range(5))]
    monkeypatch.setattr(apriori, "MAX_CANDIDATES", 6)
    with pytest.raises(ValueError, match="candidate limit"):
        apriori.mine_apriori(baskets, min_support=1)
    monkeypatch.setattr(apriori, "MAX_LEVEL_VISITS", 3)
    with pytest.raises(ValueError, match="work limit"):
        apriori.mine_apriori(baskets, min_support=1)


def test_cli_escapes_legacy_labels(model, monkeypatch, capsys):
    engine = RecommendationEngine.load(model)
    engine._id_to_name[2] = "B\nC\u202e"
    monkeypatch.setattr(main, "ROOT", model.parent)
    RecommendationEngine.save(engine, model.parent / "outputs" / "recommendation_model.json")
    assert main.cmd_recommend("Actor A", 1, None) == 0
    output = capsys.readouterr().out
    assert output.count("\n") == 1
    assert r"B\nC\u202e" in output
