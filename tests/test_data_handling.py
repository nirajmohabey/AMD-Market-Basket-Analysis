from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from pipeline.basket_builder import build_baskets_from_actors_csv
from pipeline.data_contract import missing_csv_message


def test_missing_csv_message_mentions_synthetic_and_no_download() -> None:
    p = Path("/nonexistent/data/raw/actors.csv")
    msg = missing_csv_message(p)
    assert "does not download" in msg.lower() or "not download" in msg.lower()
    assert "python main.py mine" in msg
    assert "--csv" in msg


def test_build_baskets_rejects_missing_columns(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        build_baskets_from_actors_csv(bad)


def test_build_baskets_happy_path(tmp_path: Path) -> None:
    good = tmp_path / "actors.csv"
    pd.DataFrame({"id": [1, 1, 2], "name": ["A", "B", "B"]}).to_csv(
        good, index=False
    )
    ds = build_baskets_from_actors_csv(good, min_basket_size=2)
    assert len(ds.transactions) == 1
    assert len(ds.transactions[0]) == 2
