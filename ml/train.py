"""
Facet — training & export pipeline.

Trains a diamond price model ONCE and serializes every artifact the backend and the
web app load at startup. Users never wait for training.

Primary model: gradient-boosted trees (XGBoost) on log(price) with ordinal-encoded
cut/color/clarity. Benchmarked honestly against a regularized linear baseline.

Outputs (backend/artifacts/):
    model.joblib        pickled sklearn Pipeline (the production model)
    model.xgb.json      native XGBoost booster  (for in-browser scoring)
    metadata.json       feature schema, encodings, training config, baseline prices
    metrics.json        held-out metrics + baseline comparison + per-feature importance
    shap_global.json    mean |SHAP| global importance (computed on a test sample)

Outputs (web/data/):
    diamonds.sample.json   compact scored dataset for deal-finder / search / similar
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "diamonds.csv"
ART = ROOT / "backend" / "artifacts"
WEBDATA = ROOT / "docs" / "data"
ART.mkdir(parents=True, exist_ok=True)
WEBDATA.mkdir(parents=True, exist_ok=True)

# Ordinal quality scales (worst -> best), the industry-standard GIA ordering.
CUT = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR = ["J", "I", "H", "G", "F", "E", "D"]          # J (tinted) -> D (colorless)
CLARITY = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
FEATURES = NUMERIC + ["cut", "color", "clarity"]
SEED = 42


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    if df.columns[0].strip() in ("", "Unnamed: 0"):
        df = df.drop(columns=df.columns[0])
    # Physical impossibilities / data errors.
    df = df[(df[["x", "y", "z"]] > 0).all(axis=1)]
    df = df[(df["price"] > 0) & (df["carat"] > 0)]
    df = df[(df["y"] < 20) & (df["z"] < 20) & (df["table"] < 80) & (df["depth"] < 80)]
    df = df.drop_duplicates()
    df = df[df["cut"].isin(CUT) & df["color"].isin(COLOR) & df["clarity"].isin(CLARITY)]
    return df.reset_index(drop=True)


def encode(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cut"] = out["cut"].map({v: i for i, v in enumerate(CUT)})
    out["color"] = out["color"].map({v: i for i, v in enumerate(COLOR)})
    out["clarity"] = out["clarity"].map({v: i for i, v in enumerate(CLARITY)})
    return out


def metrics(y_true_log, y_pred_log) -> dict:
    yt, yp = np.expm1(y_true_log), np.expm1(y_pred_log)
    return {
        "r2": round(float(r2_score(yt, yp)), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
        "mape": round(float(np.mean(np.abs((yt - yp) / yt)) * 100), 2),
    }


def main() -> None:
    t0 = time.time()
    df = load_clean()
    enc = encode(df)
    X = enc[FEATURES]
    y = np.log1p(enc["price"].values)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # Production model: tuned gradient boosting on log price.
    model = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.5,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(Xtr, ytr)
    pred_te = model.predict(Xte)
    xgb_m = metrics(yte, pred_te)
    log_resid_std = float(np.std(yte - pred_te))

    # Honest baseline: standardized Ridge regression.
    base = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    base.fit(Xtr, ytr)
    base_m = metrics(yte, base.predict(Xte))

    print(f"XGBoost : {xgb_m}")
    print(f"Ridge   : {base_m}")

    # Persist production pipeline (raw-feature in -> log-price out wrapper handled in API).
    joblib.dump(model, ART / "model.joblib")
    model.get_booster().save_model(str(ART / "model.xgb.json"))

    # Baseline reference prices (median by quality) for the "typical price" context.
    ref = {
        "median_price": float(df["price"].median()),
        "carat_mean": float(df["carat"].mean()),
    }

    metadata = {
        "name": "Facet diamond valuation model",
        "target": "price_usd",
        "transform": "log1p",
        "features": FEATURES,
        "numeric": NUMERIC,
        "ordinal": {"cut": CUT, "color": COLOR, "clarity": CLARITY},
        "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC},
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "n_total": int(len(df)),
        "reference": ref,
        "log_resid_std": round(log_resid_std, 5),
        "trained_at": time.strftime("%Y-%m-%d"),
    }
    (ART / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Global feature importance (gain) + SHAP global importance on a sample.
    importance = model.get_booster().get_score(importance_type="gain")
    fmap = {f"f{i}": feat for i, feat in enumerate(FEATURES)}
    gain = {fmap.get(k, k): round(float(v), 2) for k, v in importance.items()}

    shap_global = {}
    try:
        import shap

        sample = Xte.sample(min(2000, len(Xte)), random_state=SEED)
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(sample)
        shap_global = {
            feat: round(float(np.abs(sv[:, i]).mean()), 5)
            for i, feat in enumerate(FEATURES)
        }
        (ART / "shap_base.json").write_text(
            json.dumps({"base_value": float(expl.expected_value)}, indent=2)
        )
    except Exception as exc:  # pragma: no cover
        print(f"SHAP skipped: {exc}")

    (ART / "metrics.json").write_text(
        json.dumps(
            {
                "primary": {"algorithm": "XGBoost (log-price)", **xgb_m},
                "baseline": {"algorithm": "Ridge (standardized)", **base_m},
                "importance_gain": gain,
                "shap_global": shap_global,
            },
            indent=2,
        )
    )

    # ---- Web export: scored sample for deal-finder / search / similar ----
    pred_all = np.expm1(model.predict(X))
    df_web = df.copy()
    df_web["predicted"] = np.round(pred_all).astype(int)
    df_web["delta"] = df_web["price"] - df_web["predicted"]
    # under-priced if listed well below model estimate.
    df_web["ratio"] = df_web["price"] / df_web["predicted"]
    sample = df_web.sample(min(4000, len(df_web)), random_state=SEED).copy()
    sample = sample.round({"carat": 2, "depth": 1, "table": 1, "x": 2, "y": 2, "z": 2,
                           "ratio": 3})
    records = sample[["carat", "cut", "color", "clarity", "depth", "table",
                      "x", "y", "z", "price", "predicted", "delta", "ratio"]].to_dict("records")
    (WEBDATA / "diamonds.sample.json").write_text(
        json.dumps({"count": len(records), "stones": records}, separators=(",", ":"))
    )

    # ---- Web export: the trained trees in a JS-friendly form (exact same model) ----
    booster = model.get_booster()
    cfg = json.loads(booster.save_config())
    base_score = float(
        str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]").split(",")[0]
    )
    trees = [json.loads(t) for t in booster.get_dump(dump_format="json")]
    (WEBDATA / "model.trees.json").write_text(
        json.dumps(
            {"base_score": base_score, "features": FEATURES, "transform": "log1p",
             "trees": trees},
            separators=(",", ":"),
        )
    )

    # Compact model summary for the web app (metrics + encodings + ranges + importance).
    (WEBDATA / "model.meta.json").write_text(
        json.dumps(
            {
                "metrics": {"primary": {"algorithm": "XGBoost (log-price)", **xgb_m},
                            "baseline": {"algorithm": "Ridge", **base_m}},
                "ordinal": metadata["ordinal"],
                "numeric": NUMERIC,
                "features": FEATURES,
                "ranges": metadata["ranges"],
                "importance": gain,
                "shap_global": shap_global,
                "reference": ref,
                "log_resid_std": round(log_resid_std, 5),
                "n_total": metadata["n_total"],
            },
            separators=(",", ":"),
        )
    )

    print(f"Artifacts written to {ART} and {WEBDATA} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
