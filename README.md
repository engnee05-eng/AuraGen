# AuraGen — Adaptive Insurance UI & Cognitive-Load Engine

**Live Demo:** https://auragen-ycuq.onrender.com/

AuraGen is a privacy-first adaptive UI demonstration built around a 25-field insurance proposal form (26 controls including declaration consent). It detects genuine user struggle (vs. deliberate pauses or fast navigation) using calibrated `HistGradientBoosting` models, streams AST-verified wizard layouts over WebSockets using local Ollama (`auragen-ui`) or Gemini (`gemini-2.5-flash`), runs deterministic local underwriting (`LOCAL_ENGINE`) stored in SQLite (`data/auragen.db`), and exports a client-side PDF receipt.

> **Demo Notice:** Do not enter real PAN, Aadhaar, health, financial, or contact details. Nothing is submitted to an insurer; only sanitized structural DOM/telemetry metadata is sent to AI providers.

---

## Project Layout

- `server.py` — FastAPI server, HTTP/WS endpoints, security middleware, AST HTML validator, contextual fallbacks, and LLM routing (`auto`, `ollama`, `gemini`, `fallback`).
- `core.py` — Validated runtime config (`AppSettings`), structured JSON logging with secret/PII redaction, LRU/TTL caches, circuit breakers, rate limiter, Pydantic schemas, and WAL SQLite persistence.
- `cognitive.py` — Unified cognitive-load ML pipeline: telemetry schema, causal zero-leakage windowing (`NaN`-preserving), dataset loaders (TutorTrace/UNIVERSE/CLARE/CSV/JSONL), LOSO evaluation, `HistGradientBoosting` trigger bundle + snapshot fallback, and proactive trigger policy engine.
- `index.html` — Single-file frontend, instant 26-field Copilot with real-time error coaching, quick Guided Steps switch, and PDF receipt generator.
- `data/` — SQLite DB (`auragen.db`) and trained model artifacts (`cognitive_trigger_bundle.joblib`, `cognitive_load_model.joblib`).
- `ollama/` — Custom `auragen-ui` GGUF adapter (`auragen-qwen2.5-1.5b-lora.gguf`), `Modelfile.adapter`, Kaggle QLoRA notebook, and SFT/evaluation CLI (`generate_dataset.py`).
- `tests/test_auragen.py` — Unified test suite covering web endpoints, AST validation, ML pipeline, Ollama streaming, assistance coach, and hardening.

---

## Quick Start (Windows)

Double-click `run.bat` to create `.venv` (if needed), install `requirements.txt`, and launch on `http://127.0.0.1:8765/`.

Or from PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -B -m uvicorn server:app --host 127.0.0.1 --port 8765
```

Copy `.env.example` to `env.env` (or `.env`) to configure Ollama/Gemini keys, rate limits, CORS, and timeouts.

---

## Local Ollama & Model Training

```powershell
# Load fine-tuned local Ollama adapter model
ollama serve
ollama create auragen-ui -f ollama/Modelfile.adapter

# Generate AST-verified SFT dataset or evaluate live Ollama output
.\.venv\Scripts\python.exe -B ollama\generate_dataset.py
.\.venv\Scripts\python.exe -B ollama\generate_dataset.py --eval auragen-ui

# Retrain HistGradientBoosting trigger models (bootstrap or custom CSV/JSONL) or snapshot classifier
.\.venv\Scripts\python.exe -B cognitive.py
.\.venv\Scripts\python.exe -B cognitive.py --snapshot
.\.venv\Scripts\python.exe -B cognitive.py --csv path\to\workload.csv

# Run the full test suite. pytest.ini and tests/conftest.py configure
# workspace-local fixtures for managed Windows environments.
\.venv\Scripts\python.exe -B -m pytest -q
```

---

## API Endpoints

- `GET /` — Frontend UI (`index.html`)
- `GET /health` — Server status, active LLM backend, fields discovered, and model metrics
- `GET /ready` — Readiness probe verifying SQLite WAL connection, schema, and ML bundle
- `GET /api/field-guidance` — AI or fallback guidance for a form control
- `POST /api/cognitive-score` — Real-time struggle/workload scoring (`shouldAssist`, `issue_probability`, `cognitive_load`)
- `POST /api/assist-feedback` — Records `accepted`, `dismissed`, `ignored`, or `helpful` feedback for backoff policy
- `POST /api/adapt` — Returns AST-verified adaptive wizard or universal assist panel HTML
- `POST /api/proposals/submit` (or `/api/submit`) — Validates form, computes local quote, and persists to `data/auragen.db`
- `WS /ws/telemetry` — Bidirectional guidance, cognitive scoring, feedback, and streamed UI adaptation
