from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pipeline.data_contract import MAX_NAME_LENGTH, item_key, missing_csv_message, validate_actors_columns_present

MAX_CSV_BYTES = 8 * 1024 * 1024
MAX_ROWS = 100_000
MAX_ITEMS = 10_000
MAX_BASKETS = 20_000
MAX_BASKET_SIZE = 32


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

    # Read one bounded snapshot. In particular, never infer compression from
    # the filename or normalize control characters before checking the label.
    with csv_path.open("rb") as source:
        data = source.read(MAX_CSV_BYTES + 1)
    if len(data) > MAX_CSV_BYTES:
        raise ValueError("CSV byte limit exceeded")

    def bounded_lines():
        for line in io.StringIO(data.decode("utf-8-sig"), newline=""):
            if len(line) > 4096:
                raise ValueError("CSV line too long")
            yield line

    keys: dict[str, int] = {}
    id_to_name: dict[int, str] = {}  # The first spelling seen is the one shown.
    baskets: dict[int, set[int]] = {}
    try:
        rows = csv.DictReader(bounded_lines(), strict=True)
        validate_actors_columns_present(rows.fieldnames or [])
        for count, row in enumerate(rows, 1):
            if count > MAX_ROWS:
                raise ValueError("CSV row limit exceeded")
            name = row.get("name") or ""
            if len(name) > MAX_NAME_LENGTH or not name.isprintable():
                raise ValueError("Invalid item name")
            name = name.strip()
            raw_id = (row.get("id") or "").strip()
            if not name or not raw_id:
                continue
            try:
                basket_id = int(raw_id)
            except ValueError:
                raise ValueError("Invalid basket id") from None
            item = keys.setdefault(item_key(name), len(keys) + 1)
            id_to_name.setdefault(item, name)
            basket = baskets.setdefault(basket_id, set())
            basket.add(item)
            if len(keys) > MAX_ITEMS or len(baskets) > MAX_BASKETS:
                raise ValueError("CSV item or basket count limit exceeded")
            if len(basket) > MAX_BASKET_SIZE:
                raise ValueError("Basket contains too many distinct items")
    except (csv.Error, UnicodeDecodeError):
        raise ValueError("Invalid UTF-8 CSV") from None

    series = pd.Series([frozenset(baskets[key]) for key in sorted(baskets)], dtype=object)
    if sample_fraction < 1.0:
        series = series.sample(frac=sample_fraction, random_state=random_seed)
    transactions = [items for items in series if len(items) >= min_basket_size]
    return BasketDataset(
        transactions=transactions,
        id_to_name=id_to_name,
        name_to_id={name: item for item, name in id_to_name.items()},
        n_movies=len(transactions),
    )
