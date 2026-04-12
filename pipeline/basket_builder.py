from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pipeline.data_contract import REQUIRED_COLUMNS, missing_csv_message, validate_actors_columns_present


@dataclass(frozen=True)
class BasketDataset:
    """Movies as baskets of actor ids (integers)."""

    transactions: list[frozenset[int]]
    id_to_name: dict[int, str]
    name_to_id: dict[str, int]
    n_movies: int

    def as_list_baskets(self) -> list[list[int]]:
        return [sorted(b) for b in self.transactions]


def build_baskets_from_actors_csv(
    csv_path: Path,
    sample_fraction: float = 1.0,
    random_seed: int = 42,
    min_basket_size: int = 2,
) -> BasketDataset:
    """
    Load actors/basket CSV per README data contract: columns `id` (basket), `name` (item).
    Rows are grouped by `id` into one basket (set of items). No network I/O.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(missing_csv_message(csv_path))

    try:
        df = pd.read_csv(csv_path, usecols=list(REQUIRED_COLUMNS))
    except ValueError as e:
        probe = pd.read_csv(csv_path, nrows=0)
        try:
            validate_actors_columns_present(list(probe.columns))
        except ValueError as ve:
            raise ValueError(f"{csv_path}: {ve}") from ve
        raise ValueError(
            f"Could not read columns {list(REQUIRED_COLUMNS)} from {csv_path}: {e}"
        ) from e
    df = df.dropna(subset=["id", "name"])
    df["id"] = df["id"].astype(int)
    df["name"] = df["name"].astype(str).str.strip()
    df = df[df["name"] != ""]

    unique_names = df["name"].unique()
    name_to_id = {name: i + 1 for i, name in enumerate(unique_names)}
    id_to_name = {i + 1: name for i, name in enumerate(unique_names)}
    df["actor_id"] = df["name"].map(name_to_id)

    basket_series = df.groupby("id")["actor_id"].apply(lambda s: frozenset(s.tolist()))
    basket_df = basket_series.reset_index(name="basket")

    if sample_fraction < 1.0:
        basket_df = basket_df.sample(
            frac=sample_fraction, random_state=random_seed
        ).reset_index(drop=True)

    transactions = [
        row["basket"]
        for _, row in basket_df.iterrows()
        if len(row["basket"]) >= min_basket_size
    ]

    return BasketDataset(
        transactions=transactions,
        id_to_name=id_to_name,
        name_to_id=name_to_id,
        n_movies=len(transactions),
    )
