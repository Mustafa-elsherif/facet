"""Facet REST API — diamond price intelligence."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from .model import get_model
from .schemas import (
    DealResponse, Diamond, Explanation, Prediction, SearchRequest, SearchResponse, Stone,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()  # warm artifacts + catalog at startup
    yield


app = FastAPI(
    title="Facet API",
    version="1.0.0",
    description="Diamond price intelligence — valuation, explainability, and deal discovery.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}


@app.get("/meta", tags=["meta"])
def meta() -> dict:
    m = get_model()
    return {"metadata": m.metadata, "metrics": m.metrics}


@app.post("/predict", response_model=Prediction, tags=["valuation"])
def predict(stone: Diamond) -> Prediction:
    return Prediction(**get_model().predict(stone.model_dump(mode="json")))


@app.post("/explain", response_model=Explanation, tags=["valuation"])
def explain(stone: Diamond) -> Explanation:
    return Explanation(**get_model().explain(stone.model_dump(mode="json")))


@app.post("/similar", response_model=list[Stone], tags=["discovery"])
def similar(stone: Diamond, k: int = Query(8, ge=1, le=40)) -> list[Stone]:
    return [Stone(**s) for s in get_model().similar(stone.model_dump(mode="json"), k)]


@app.get("/deals", response_model=DealResponse, tags=["discovery"])
def deals(
    limit: int = Query(20, ge=1, le=100),
    min_carat: float = Query(0.0, ge=0),
    max_price: int = Query(1_000_000, ge=1),
    cut: str | None = None,
    color: str | None = None,
    clarity: str | None = None,
) -> DealResponse:
    stones = get_model().deals(limit, min_carat, max_price, cut, color, clarity)
    return DealResponse(count=len(stones), stones=[Stone(**s) for s in stones])


@app.post("/search", response_model=SearchResponse, tags=["discovery"])
def search(req: SearchRequest) -> SearchResponse:
    res = get_model().search(req.query, req.limit)
    return SearchResponse(query=res["query"], parsed=res["parsed"],
                          count=res["count"], stones=[Stone(**s) for s in res["stones"]])
