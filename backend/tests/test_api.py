"""API tests for the Facet backend."""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

IDEAL = {"carat": 1.0, "cut": "Ideal", "color": "F", "clarity": "VS1",
         "depth": 61.5, "table": 57, "x": 0, "y": 0, "z": 0}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_meta_has_metrics():
    r = client.get("/meta").json()
    assert r["metrics"]["primary"]["r2"] > 0.9


def test_predict_reasonable():
    r = client.post("/predict", json=IDEAL).json()
    assert 3000 < r["price"] < 12000
    assert r["low"] < r["price"] < r["high"]
    assert r["currency"] == "USD"


def test_bigger_diamond_costs_more():
    small = client.post("/predict", json={**IDEAL, "carat": 0.4}).json()["price"]
    big = client.post("/predict", json={**IDEAL, "carat": 1.5}).json()["price"]
    assert big > small * 2


def test_validation_rejects_bad_enum():
    bad = {**IDEAL, "cut": "Sparkly"}
    assert client.post("/predict", json=bad).status_code == 422


def test_validation_rejects_out_of_range():
    assert client.post("/predict", json={**IDEAL, "carat": 99}).status_code == 422


def test_explain_contributions_sum_direction():
    r = client.post("/explain", json=IDEAL).json()
    assert len(r["contributions"]) == 9
    # carat/size should be the dominant positive driver for a 1ct stone
    top = r["contributions"][0]["feature"]
    assert top in ("carat", "x", "y", "z")


def test_similar_returns_k():
    r = client.post("/similar?k=6", json=IDEAL).json()
    assert len(r) == 6
    assert all("price" in s for s in r)


def test_deals_sorted_by_value():
    r = client.get("/deals?limit=10&max_price=5000").json()
    assert r["count"] == 10
    ratios = [s["ratio"] for s in r["stones"]]
    assert ratios == sorted(ratios)


def test_search_parses_nl():
    r = client.post("/search", json={"query": "1 carat ideal under 7000", "limit": 8}).json()
    assert r["parsed"].get("cut") == "Ideal"
    assert r["parsed"].get("max_price") == 7000
    assert all(s["price"] <= 7000 for s in r["stones"])


def test_chat_offline_without_key():
    r = client.post("/chat", json={"message": "what drives price", "history": []})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] in ("offline", "gemini")
    assert body["reply"]


def test_chat_rejects_empty_message():
    assert client.post("/chat", json={"message": "", "history": []}).status_code == 422
