<div align="center">

<img src="web/assets/logo.svg" alt="Facet" width="92" />

# Facet

### Diamond Price Intelligence

Value any diamond from its grading attributes, understand *why*, and find the market's
most under-priced stones — powered by a calibrated gradient-boosting model.

[**Live app →**](https://mustafa-elsherif.github.io/facet/) · [Model notebook](notebooks/diamonds_analysis.ipynb) · [API](#rest-api)

![Python](https://img.shields.io/badge/Python-3.12-184a40)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-184a40)
![XGBoost](https://img.shields.io/badge/XGBoost-R²_0.983-a9834e)
![Tests](https://img.shields.io/badge/tests-10_passing-184a40)

</div>

---

## What Facet does

| Feature | Description |
|---|---|
| **Instant appraisal** | Set carat, cut, colour, clarity and proportions → a fair-value estimate with an honest 80% range, updated live. |
| **Transparent reasoning** | Every estimate is decomposed into the attributes that moved the price, relative to a typical stone. |
| **Deal finder** | Scores listed stones against their modelled worth and ranks them by *value index* (listed ÷ modelled). |
| **Plain-English search** | "1 carat ideal cut under $6,000 best value" is parsed into filters and sorted by value. |
| **Similar stones** | Nearest-neighbour discovery over the catalogue from any appraisal. |

The web app runs the **exact production model client-side** — the trained XGBoost trees are
exported to the browser, so the live demo needs no server and gives the same numbers as the API.

---

## The model

A tuned **XGBoost regressor on `log(price)`**, with cut/colour/clarity ordinal-encoded on the
GIA quality scale. Benchmarked honestly against a standardized Ridge baseline and explained with SHAP.

| Model | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Ridge (baseline) | 0.9492 | $460 | $890 | 11.6% |
| **XGBoost (shipped)** | **0.9832** | **$259** | **$512** | **6.2%** |

Training is offline and one-shot: [`ml/train.py`](ml/train.py) serializes the model, metrics,
SHAP importance and the browser bundle into `backend/artifacts/` and `web/data/`. The API and the
web app only ever **load** artifacts — nobody waits for training. The full CRISP-DM analysis lives
in [`notebooks/diamonds_analysis.ipynb`](notebooks/diamonds_analysis.ipynb) and matches the shipped model exactly.

---

## Project structure

```
facet/
├── ml/train.py              # one-shot training + artifact/browser export
├── backend/
│   ├── app/                 # FastAPI service (model, schemas, routes)
│   ├── artifacts/           # serialized model, metrics, metadata, SHAP
│   ├── tests/               # pytest API suite
│   └── Dockerfile
├── web/                     # static editorial dashboard (GitHub Pages)
│   ├── index.html
│   ├── assets/              # styles.css, app.js, model.js (in-browser scorer)
│   └── data/                # model trees + scored sample (exported)
├── notebooks/               # CRISP-DM analysis (live-defense notebook)
└── data/diamonds.csv        # dataset
```

---

## Run it locally

**Train (optional — artifacts are committed):**
```bash
pip install -r requirements.txt
python ml/train.py
```

**API:**
```bash
pip install -r backend/requirements.txt
cd backend && uvicorn app.main:app --reload
# docs at http://localhost:8000/docs
```

**Web app:**
```bash
cd web && python -m http.server 8080   # http://localhost:8080
```

**Tests:**
```bash
cd backend && pytest -q
```

---

## REST API

Interactive docs at `/docs`. Core endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Fair value + 80% range for a diamond |
| `POST` | `/explain` | Prediction + per-feature SHAP contributions |
| `GET`  | `/deals` | Under-priced stones, ranked by value index |
| `POST` | `/search` | Natural-language catalogue search |
| `POST` | `/similar` | Nearest stones to a given diamond |
| `GET`  | `/meta` · `/health` | Model metadata/metrics · liveness |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"carat":1.0,"cut":"Ideal","color":"F","clarity":"VS1","depth":61.5,"table":57}'
# {"price":5091,"low":4541,"high":5707,"currency":"USD"}
```

---

## Deployment

The web app deploys to **GitHub Pages** automatically via
[`.github/workflows/pages.yml`](.github/workflows/pages.yml). The API is containerized
([`backend/Dockerfile`](backend/Dockerfile)) and deploy-ready. See
[DEPLOYMENT.md](DEPLOYMENT.md) for the one remaining host step.

---

<div align="center">
<sub>Estimates are decision support, not a certified appraisal.</sub>
</div>
