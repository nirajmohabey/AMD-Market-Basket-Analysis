from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def itemsets_to_jsonable(
    itemsets: dict[frozenset[int], int],
    id_to_name: dict[int, str],
    max_size: int | None = 3,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fs, sup in sorted(itemsets.items(), key=lambda x: (-x[1], len(x[0]))):
        if max_size is not None and len(fs) > max_size:
            continue
        names = [id_to_name.get(i, str(i)) for i in sorted(fs)]
        rows.append({"items": names, "support": sup, "size": len(fs)})
        if limit is not None and len(rows) >= limit:
            break
    return rows
