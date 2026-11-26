"""Model service: loads pre-trained artifacts once and serves inference.

Everything heavy happens at import/startup. Request handlers only do lookups and
cheap vectorised scoring — users never wait for training.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
ART = ROOT / "backend" / "artifacts"
DATA = ROOT / "data" / "diamonds.csv"

CUT = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
FEATURES = NUMERIC + ["cut", "color", "clarity"]


class FacetModel:
    def __init__(self) -> None:
        self.model = joblib.load(ART / "model.joblib")
        self.metadata = json.loads((ART / "metadata.json").read_text())
        self.metrics = json.loads((ART / "metrics.json").read_text())
        self.resid_std = float(self.metadata.get("log_resid_std", 0.09))
        self._explainer = None
        self._load_catalog()

    # ---- catalog (scored dataset kept in memory for deals / similar / search) ----
    def _load_catalog(self) -> None:
        df = pd.read_csv(DATA)
        if df.columns[0] in ("Unnamed: 0", ""):
            df = df.drop(columns=df.columns[0])
        df = df[(df[["x", "y", "z"]] > 0).all(axis=1)]
        df = df[(df["price"] > 0) & (df["carat"] > 0)]
        # same outlier bounds as training: drop physically impossible / mis-keyed rows
        df = df[(df["y"] < 20) & (df["z"] < 20) & (df["table"] < 80) & (df["depth"] < 80)]
        df = df[df["cut"].isin(CUT) & df["color"].isin(COLOR) & df["clarity"].isin(CLARITY)]
        df = df.drop_duplicates().reset_index(drop=True)
        enc = self._encode_frame(df)
        df["predicted"] = np.round(np.expm1(self.model.predict(enc[FEATURES].values))).astype(int)
        df["delta"] = df["price"] - df["predicted"]
        df["ratio"] = (df["price"] / df["predicted"]).round(3)
        self.catalog = df
        # standardised matrix for nearest-neighbour similarity
        self._nn_cols = ["carat", "cut_e", "color_e", "clarity_e"]
        enc_cols = enc[["carat", "cut", "color", "clarity"]].rename(
            columns={"cut": "cut_e", "color": "color_e", "clarity": "clarity_e"})
        M = enc_cols.values.astype(float)
        self._nn_mean = M.mean(axis=0)
        self._nn_std = M.std(axis=0) + 1e-9
        self._nn_matrix = (M - self._nn_mean) / self._nn_std

    @staticmethod
    def _encode_frame(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["cut"] = out["cut"].map({v: i for i, v in enumerate(CUT)})
        out["color"] = out["color"].map({v: i for i, v in enumerate(COLOR)})
        out["clarity"] = out["clarity"].map({v: i for i, v in enumerate(CLARITY)})
        return out

    def _row(self, d: dict) -> np.ndarray:
        carat = float(d["carat"])
        # estimate physical dims from carat if caller left them at 0
        diameter = 6.0 * (carat ** (1.0 / 3.0))  # empirical mm for round brilliants
        x = d.get("x") or round(diameter, 2)
        y = d.get("y") or round(diameter, 2)
        z = d.get("z") or round(diameter * (float(d.get("depth", 61.5)) / 100.0), 2)
        return np.array([[carat, float(d.get("depth", 61.5)), float(d.get("table", 57.0)),
                          x, y, z,
                          CUT.index(d["cut"]), COLOR.index(d["color"]),
                          CLARITY.index(d["clarity"])]], dtype=float)

    # ---- inference ----
    def predict(self, d: dict) -> dict:
        logp = float(self.model.predict(self._row(d))[0])
        price = np.expm1(logp)
        lo = np.expm1(logp - 1.28 * self.resid_std)   # ~80% interval
        hi = np.expm1(logp + 1.28 * self.resid_std)
        return {"price": int(round(price)), "low": int(round(lo)),
                "high": int(round(hi)), "currency": "USD"}

    def explain(self, d: dict) -> dict:
        import shap

        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.model)
        row = self._row(d)
        sv = self._explainer.shap_values(row)[0]
        base_log = float(self._explainer.expected_value)
        logp = base_log + float(sv.sum())
        price = np.expm1(logp)
        base_price = np.expm1(base_log)
        # convert additive log-space SHAP to approximate USD impact
        running = base_log
        contribs = []
        for i, feat in enumerate(FEATURES):
            before = np.expm1(running)
            running += sv[i]
            after = np.expm1(running)
            contribs.append({"feature": feat, "value": float(row[0][i]),
                             "impact_usd": round(float(after - before), 2)})
        contribs.sort(key=lambda c: abs(c["impact_usd"]), reverse=True)
        pred = self.predict(d)
        return {**pred, "base_value": int(round(base_price)), "contributions": contribs}

    def similar(self, d: dict, k: int = 8) -> list[dict]:
        q = np.array([float(d["carat"]), CUT.index(d["cut"]),
                      COLOR.index(d["color"]), CLARITY.index(d["clarity"])])
        qn = (q - self._nn_mean) / self._nn_std
        dist = np.linalg.norm(self._nn_matrix - qn, axis=1)
        idx = np.argsort(dist)[:k]
        return self._stones(self.catalog.iloc[idx])

    def deals(self, limit: int, min_carat: float, max_price: int,
              cut: str | None, color: str | None, clarity: str | None) -> list[dict]:
        df = self.catalog
        m = (df["carat"] >= min_carat) & (df["price"] <= max_price)
        if cut:
            m &= df["cut"] == cut
        if color:
            m &= df["color"] == color
        if clarity:
            m &= df["clarity"] == clarity
        # floor the value index: ratios below ~0.5 are model error / data noise,
        # not real bargains, so we surface believable deals only.
        m &= df["ratio"] >= 0.5
        sub = df[m].sort_values("ratio")  # most under-priced vs model first
        return self._stones(sub.head(limit))

    def search(self, query: str, limit: int) -> dict:
        parsed = parse_query(query)
        df = self.catalog
        m = pd.Series(True, index=df.index)
        if "max_price" in parsed:
            m &= df["price"] <= parsed["max_price"]
        if "min_price" in parsed:
            m &= df["price"] >= parsed["min_price"]
        if "min_carat" in parsed:
            m &= df["carat"] >= parsed["min_carat"]
        if "max_carat" in parsed:
            m &= df["carat"] <= parsed["max_carat"]
        for key in ("cut", "color", "clarity"):
            if key in parsed:
                m &= df[key] == parsed[key]
        if parsed.get("deals"):
            m &= df["ratio"] >= 0.5
        sub = df[m]
        sub = sub.sort_values("ratio") if parsed.get("deals") else sub.sort_values("carat", ascending=False)
        return {"query": query, "parsed": parsed, "count": int(m.sum()),
                "stones": self._stones(sub.head(limit))}

    @staticmethod
    def _stones(df: pd.DataFrame) -> list[dict]:
        cols = ["carat", "cut", "color", "clarity", "price", "predicted", "delta", "ratio"]
        return df[cols].to_dict("records")


CUT_WORDS = {"ideal": "Ideal", "premium": "Premium", "very good": "Very Good",
             "good": "Good", "fair": "Fair"}


def parse_query(q: str) -> dict:
    """Lightweight natural-language parser for diamond search."""
    s = q.lower()
    out: dict = {}
    # price: "under 5000", "below $6k", "between 2000 and 4000"
    rng = re.search(r"between\s+\$?([\d,\.k]+)\s+and\s+\$?([\d,\.k]+)", s)
    if rng:
        out["min_price"], out["max_price"] = _num(rng.group(1)), _num(rng.group(2))
    else:
        mx = re.search(r"(under|below|less than|up to|max)\s+\$?([\d,\.k]+)", s)
        if mx:
            out["max_price"] = _num(mx.group(2))
        mn = re.search(r"(over|above|more than|min)\s+\$?([\d,\.k]+)", s)
        if mn:
            out["min_price"] = _num(mn.group(2))
    car = re.search(r"([\d\.]+)\s*(?:ct|carat)", s)
    if car:
        c = float(car.group(1))
        out["min_carat"] = round(c - 0.1, 2)
        out["max_carat"] = round(c + 0.1, 2)
    for w, v in CUT_WORDS.items():
        if w in s:
            out["cut"] = v
            break
    col = re.search(r"\bcolou?r\s+([d-j])\b", s) or re.search(r"\b([d-j])\s+colou?r\b", s)
    if col:
        out["color"] = col.group(1).upper()
    for cl in ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"]:
        if cl.lower() in s:
            out["clarity"] = cl
            break
    if any(w in s for w in ("deal", "value", "bargain", "under-priced", "cheap")):
        out["deals"] = True
    return out


def _num(t: str) -> int:
    t = t.replace(",", "").strip()
    if t.endswith("k"):
        return int(float(t[:-1]) * 1000)
    return int(float(t))


@lru_cache(maxsize=1)
def get_model() -> FacetModel:
    return FacetModel()
