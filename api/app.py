from __future__ import annotations

from collections import deque
from pathlib import Path
from time import monotonic

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from recommendation.engine import RecommendationEngine, Rule
from pipeline.data_contract import MAX_NAME_LENGTH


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

    requests = deque(maxlen=120)

    @app.middleware("http")
    async def limit_queries(request: Request, call_next):
        if len(request.scope["query_string"]) > 2048:
            return JSONResponse({"detail": "Query too long"}, status_code=414)
        if request.url.path == "/recommend":
            now = monotonic()
            if len(requests) == requests.maxlen and now - requests[0] < 60:
                return JSONResponse({"detail": "Try again later"}, status_code=429)
            requests.append(now)
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/recommend", response_model=RecommendResponse)
    def recommend(
        item: str = Query(..., min_length=1, max_length=MAX_NAME_LENGTH, description="Actor or item name"),
        top_k: int = Query(15, ge=1, le=100),
    ) -> RecommendResponse:
        item = item.strip()
        if not item:
            raise HTTPException(status_code=422, detail="Item required")
        item_id = engine.resolve_item(item)
        if item_id is None:
            raise HTTPException(status_code=404, detail="Unknown item")
        return RecommendResponse(query=item, rules=engine.recommend_by_id(item_id, top_k))

    return app
