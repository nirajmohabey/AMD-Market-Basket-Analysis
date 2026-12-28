"""Shared documentation and validation for the actors / basket CSV contract."""

from __future__ import annotations

from pathlib import Path

# Expected filename relative to project root unless overridden in config.
DEFAULT_ACTORS_FILENAME = "actors.csv"

REQUIRED_COLUMNS: tuple[str, ...] = ("id", "name")
MAX_NAME_LENGTH = 128


def item_key(name: str) -> str:
    """The one rule for when two names are the same item: ignore case and outer spaces.

    Mining and lookup must share it. Otherwise spellings split support between items
    that a search cannot tell apart.
    """
    return name.strip().casefold()


DATA_CONTRACT_SUMMARY = (
    f"Required file: data/raw/{DEFAULT_ACTORS_FILENAME} (or paths.actors_csv in YAML). "
    f"Required columns: {', '.join(REQUIRED_COLUMNS)}. "
    "Each row is one (basket_id, item_name) pair; baskets are grouped by `id`."
)


def missing_csv_message(csv_path: Path) -> str:
    """User-facing error when CSV mode is requested but the file is absent."""
    return (
        f"Actors CSV not found:\n"
        f"  Expected path: {csv_path.resolve()}\n\n"
        "This repository does not download data. Choose one:\n"
        "  1) Default (no file):  python main.py mine\n"
        "     Uses deterministic synthetic baskets (reproducible via configs/default.yaml random_seed).\n"
        "  2) Your own CSV:       Place a file at the path above (see README: Data contract), then run:\n"
        "                         python main.py mine --csv\n\n"
        f"Config key: paths.actors_csv (relative to project root unless absolute)."
    )


def validate_actors_columns_present(columns: list[str] | tuple[str, ...]) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {missing}. "
            f"Required: {list(REQUIRED_COLUMNS)}. "
            f"Found columns: {list(columns)}."
        )
