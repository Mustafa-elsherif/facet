# Deployment

Facet has two deployable pieces: the **static web app** (fully self-contained, runs the model
in-browser) and the **containerized API** (for programmatic/integration use).

---

## 1 · Web app → GitHub Pages

The entire app lives in [`docs/`](docs) as static files (a `.nojekyll` marker disables Jekyll so
every file is served verbatim). GitHub Pages serves it directly from the branch — no build step.

**Settings → Pages → Build and deployment → Source = "Deploy from a branch", Branch = `main` / `docs`.**

(Or via CLI, once:)
```bash
gh api -X POST repos/:owner/:repo/pages -f 'source[branch]=main' -f 'source[path]=/docs'
```

The app is then live at `https://<owner>.github.io/facet/`. No backend is required — the trained
model ships with the page and scores every estimate client-side, so updating the site is just a push.

---

## 2 · API → container (one remaining host step)

The image is defined in [`backend/Dockerfile`](backend/Dockerfile) and bakes in the artifacts and
dataset, so it loads at startup and never trains on request.

```bash
# from the repo root
docker build -t facet-api -f backend/Dockerfile .
docker run -p 8000:8000 facet-api
# verify
curl localhost:8000/health        # {"status":"ok"}
```

### The one host step
Push the image to any container host and expose port `8000`. Examples:

**Fly.io**
```bash
fly launch --dockerfile backend/Dockerfile --internal-port 8000 --now
```

**Google Cloud Run**
```bash
gcloud run deploy facet-api --source . --port 8000 --allow-unauthenticated
```

**Render / Railway:** point the service at this repo, Dockerfile path `backend/Dockerfile`, port `8000`.

That is the only remaining manual step — everything else (build, artifact loading, health check) is
already wired. CORS is open, so once the API has a public URL the web app can call it directly if you
later choose to swap in server-side scoring.

---

### Optional: multilingual assistant (Gemini, backend-only)
The web app's assistant runs fully offline in the browser by default and needs nothing. To add
free-form multilingual replies, deploy the API with a **server-side** key — never in the browser:

```bash
docker run -p 8000:8000 -e GEMINI_API_KEY=your_key facet-api
```

`POST /chat` then uses it; with no key set the endpoint simply reports that the offline engine
should answer. To point the live web app at that API, set a global before the app script loads:

```html
<script>window.FACET_API_BASE = "https://your-api-host";</script>
```

Leaving it unset (the default on GitHub Pages) keeps the assistant 100% offline, with no key UI.

---

## Notes
- No secrets are required or stored in this project; nothing sensitive is committed. The optional
  `GEMINI_API_KEY` is read only from the server environment and is never sent to the browser.
- Re-training is optional: run `python ml/train.py` to regenerate every artifact and the browser bundle.
