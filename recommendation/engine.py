from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pipeline.data_contract import MAX_NAME_LENGTH, item_key


@dataclass(frozen=True)
class Rule:
    antecedent: str
    consequent: str
    support: int
    confidence: float
    lift: float


def _lookup(id_to_name: dict[int, str]) -> dict[str, int]:
    keys: dict[str, int] = {}
    for item_id, name in id_to_name.items():
        if keys.setdefault(item_key(name), item_id) != item_id:
            raise ValueError("Item names differ only by case. Run `python main.py mine` again.")
    return keys


class RecommendationEngine:
    """
    Association-rule recommendations from frequent pairs + singleton supports.
    Interprets rules as: users who care about antecedent (actor) may also care about consequent.
    """

    def __init__(
        self,
        id_to_name: dict[int, str],
        singleton_support: dict[int, int],
        pair_support: dict[frozenset[int], int],
        n_transactions: int,
        min_confidence: float = 0.08,
    ) -> None:
        self._id_to_name = id_to_name
        self._name_to_id = _lookup(id_to_name)
        self._n = max(1, n_transactions)
        self._min_confidence = min_confidence
        self._forward: dict[int, list[tuple[int, float, int, float]]] = {}
        self._build_index(singleton_support, pair_support)

    def _build_index(
        self,
        singleton_support: dict[int, int],
        pair_support: dict[frozenset[int], int],
    ) -> None:
        for pair, sup_ab in pair_support.items():
            a, b = sorted(pair)
            sup_a = singleton_support.get(a, 0)
            sup_b = singleton_support.get(b, 0)
            if sup_a <= 0 or sup_b <= 0:
                continue
            p_b = sup_b / self._n
            conf_ab = sup_ab / sup_a
            conf_ba = sup_ab / sup_b
            lift_ab = conf_ab / p_b if p_b > 0 else 0.0
            lift_ba = conf_ba / (sup_a / self._n) if sup_a > 0 else 0.0

            if conf_ab >= self._min_confidence:
                self._forward.setdefault(a, []).append((b, conf_ab, sup_ab, lift_ab))
            if conf_ba >= self._min_confidence:
                self._forward.setdefault(b, []).append((a, conf_ba, sup_ab, lift_ba))

        for k in self._forward:
            self._forward[k].sort(key=lambda x: (-x[1], -x[3], x[0]))

    def resolve_item(self, name: str) -> int | None:
        if len(name) > MAX_NAME_LENGTH or not name.strip():
            return None
        return self._name_to_id.get(item_key(name))

    def recommend(self, item_name: str, top_k: int = 15) -> list[Rule]:
        item_id = self.resolve_item(item_name)
        if item_id is None:
            return []
        return self.recommend_by_id(item_id, top_k)

    def recommend_by_id(self, item_id: int, top_k: int = 15) -> list[Rule]:
        cands = self._forward.get(item_id, [])[:top_k]
        ant_name = self._id_to_name.get(item_id, str(item_id))
        rules: list[Rule] = []
        for cons_id, conf, sup_ab, lift in cands:
            cons_name = self._id_to_name.get(cons_id, str(cons_id))
            rules.append(
                Rule(
                    antecedent=ant_name,
                    consequent=cons_name,
                    support=sup_ab,
                    confidence=round(conf, 4),
                    lift=round(lift, 4),
                )
            )
        return rules

    @staticmethod
    def save(engine: RecommendationEngine, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "id_to_name": {str(k): v for k, v in engine._id_to_name.items()},
            "name_to_id": engine._name_to_id,
            "n_transactions": engine._n,
            "min_confidence": engine._min_confidence,
            "forward": {
                str(k): [
                    {"consequent": c, "confidence": conf, "support": sup, "lift": lift}
                    for c, conf, sup, lift in v
                ]
                for k, v in engine._forward.items()
            },
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> RecommendationEngine:
        with path.open("r", encoding="utf-8") as f:
            payload: dict[str, Any] = json.load(f)
        id_to_name = {int(k): v for k, v in payload["id_to_name"].items()}
        n = int(payload["n_transactions"])
        min_c = float(payload["min_confidence"])
        forward_raw = payload["forward"]
        eng = object.__new__(cls)
        eng._id_to_name = id_to_name
        eng._name_to_id = _lookup(id_to_name)
        eng._n = n
        eng._min_confidence = min_c
        eng._forward = {}
        for ks, lst in forward_raw.items():
            eng._forward[int(ks)] = [
                (int(x["consequent"]), float(x["confidence"]), int(x["support"]), float(x["lift"]))
                for x in lst
            ]
        return eng

    def rules_as_dicts(self, item_name: str, top_k: int = 15) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.recommend(item_name, top_k=top_k)]
