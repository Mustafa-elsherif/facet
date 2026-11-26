"""Facet REST API — diamond price intelligence."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from .model import get_model
from .schemas import (
    ChatRequest, ChatResponse, DealResponse, Diamond, Explanation, Prediction,
    SearchRequest, SearchResponse, Stone,
)

# Gemini is strictly backend-only: the key lives in a server environment variable
# and is never sent to, or stored in, the browser.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")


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


def _grounding() -> str:
    """Factual block the assistant is restricted to — all drawn from artifacts."""
    m = get_model()
    p = m.metrics["primary"]
    b = m.metrics["baseline"]
    ref = m.metadata.get("reference", {})
    deals = m.deals(limit=5, min_carat=0.0, max_price=1_000_000, cut=None, color=None, clarity=None)
    deal_lines = "; ".join(
        f"{d['carat']}ct {d['cut']} {d['color']}/{d['clarity']} listed ${d['price']}, "
        f"modelled ${d['predicted']}, value_index {d['ratio']}"
        for d in deals
    )
    return "\n".join([
        f"Model: {p['algorithm']}, trained on {m.metadata.get('n_total')} graded diamonds.",
        f"Held-out metrics: R2={p['r2']}, MAPE={p['mape']}%, MAE=${p['mae']}. "
        f"Linear baseline R2={b['r2']}.",
        f"Dataset median price: ${ref.get('median_price')}. Mean carat: {ref.get('carat_mean')}.",
        "Value index = listed price / modelled worth; below 1.00 means under-priced.",
        f"Current best values: {deal_lines}.",
        "Ordinal scales (worst to best) — cut: Fair<Good<Very Good<Premium<Ideal; "
        "colour: J<I<H<G<F<E<D; clarity: I1<SI2<SI1<VS2<VS1<VVS2<VVS1<IF.",
    ])


@app.post("/chat", response_model=ChatResponse, tags=["assistant"])
def chat(req: ChatRequest) -> ChatResponse:
    """Grounded assistant. Uses Gemini when a server key is configured, else
    reports that the offline (in-browser) engine should be used instead."""
    if not GEMINI_API_KEY:
        return ChatResponse(
            reply="The language assistant is not configured on this server; "
                  "the grounded offline engine answers these questions.",
            source="offline",
        )

    import httpx

    system = (
        "You are the Facet assistant for a diamond price-intelligence app. "
        "Detect the language of the user's message and reply in that same language. "
        "Answer only questions about diamonds, their valuation, price drivers, the four Cs, "
        "the catalogue, deals, and Facet's model. If asked anything off that topic, briefly "
        "decline in the user's language and steer back to diamonds. Use only the figures in the "
        "data below; never invent numbers. Keep answers concise and plain. Money is in USD.\n\n"
        f"DATA:\n{_grounding()}"
    )
    contents = [
        {"role": "user" if t.role == "user" else "model", "parts": [{"text": t.text}]}
        for t in req.history[-6:]
    ]
    contents.append({"role": "user", "parts": [{"text": req.message}]})

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    try:
        res = httpx.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
            },
            timeout=30.0,
        )
        res.raise_for_status()
        data = res.json()
        parts = data["candidates"][0]["content"]["parts"]
        reply = "".join(part.get("text", "") for part in parts).strip()
        if not reply:
            raise ValueError("empty response")
        return ChatResponse(reply=reply, source="gemini")
    except Exception:
        return ChatResponse(
            reply="The assistant is briefly unavailable; the grounded offline engine "
                  "can answer valuation, driver, deal, and model questions.",
            source="offline",
        )
