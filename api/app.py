from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from recommendation.engine import RecommendationEngine, Rule


def create_app(model_path: Path) -> FastAPI:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Recommendation model not found: {model_path}. Run: python main.py mine"
        )
    engine = RecommendationEngine.load(model_path)

    app = FastAPI(
        title="Market Basket Mining — Recommendations",
        version="1.0.0",
        description="Actor co-occurrence recommendations from frequent itemset mining.",
    )

    class RecommendResponse(BaseModel):
        query: str
        rules: list[Rule]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/recommend", response_model=RecommendResponse)
    def recommend(
        item: str = Query(..., min_length=1, description="Actor or item name"),
        top_k: int = Query(15, ge=1, le=100),
    ) -> RecommendResponse:
        rules = engine.recommend(item, top_k=top_k)
        if not rules and engine.resolve_item(item) is None:
            raise HTTPException(status_code=404, detail=f"Unknown item: {item!r}")
        return RecommendResponse(query=item, rules=rules)

    return app
