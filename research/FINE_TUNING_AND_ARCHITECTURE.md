# AuraResolve Fine-Tuning Readiness & Research Architecture Report

## 1. Current Hardware & Deployment Reality
- **Host CPU/RAM:** Intel Core i3-7100U (`2` physical / `4` logical cores), `11.90 GB` total RAM (`~2.45 GB` free during probe), **no CUDA/NVIDIA GPU** accessible to Ollama.
- **Execution Modes (`runtime_engine.py`):**
  1. `local_lightweight` (`qwen2.5:0.5b`): CPU-safe default (`19.24 s` cold, `16.66 s` warm P50, `14.12 tok/s`).
  2. `local_quality` (`qwen2.5:1.5b`): Selected when GPU is available or RAM/latency budget permit (`32.43 s` cold, `19.82 s` warm P50, `10.71 tok/s`).
  3. `remote_gpu`: Optional `REMOTE_OLLAMA_URL` with **HTTPS enforcement** (plain `http://` blocked for non-localhost), optional **Bearer token auth** (`REMOTE_OLLAMA_API_KEY`), and explicit **user consent** (`REMOTE_INFERENCE_CONSENT=true`). *Note: Remote GPU mode has NOT been live-tested against an external server.*

## 2. Fine-Tuning Readiness (`research/export_sft_dataset.py`)
- **Dataset hygiene implemented:**
  - Strict origin tagging (`real_user` vs. `runtime_telemetry_unverified`).
  - Regex PII scrubbing (emails, PAN-like IDs, 12-digit IDs, Indian mobile numbers).
  - Content-hash duplicate detection and removal.
  - Deterministic **70/15/15 group-hash split by `session_id`** to prevent participant/session leakage.
  - SHA-256 manifest verification.
- **Eligibility vs. Sufficiency:** The exporter gates `training_eligible_for_gpu_qlora = (verified_real_human_records >= 200)`. **200 verified human records is only an initial eligibility gate, NOT proof of statistical sufficiency.**
- **Current status:** `0` verified real human records — **do NOT fine-tune on the current CPU-only laptop.**

## 3. External GPU QLoRA Execution Plan (Once Eligible)
1. Collect `>= 200` (ideally `500–1,000+`) consented human-study episodes via `/api/study/*`.
2. Export clean splits: `python -B research/export_sft_dataset.py` (produces `.train.jsonl`, `.val.jsonl`, `.test.jsonl`, and `.manifest.json`).
3. Upload **only anonymized splits** to a GPU host (e.g., Colab/Kaggle T4 16 GB) using the existing `ollama/kaggle_finetune_auragen.ipynb` notebook (4-bit NF4 QLoRA, LoRA rank 16).
4. Evaluate **three baselines head-to-head on held-out `test.jsonl`**: (a) Base `qwen2.5:0.5b` / `1.5b`, (b) Prompt + RAG enhanced base model, (c) QLoRA fine-tuned model. Retain fine-tuning only if it yields statistically significant gains in grounding accuracy, schema compliance, and strategy selection.

## 4. Five-Tier Evidence Classification
| Category | Status in AuraResolve |
|---|---|
| **1. Implemented functionality** | `cognitive.py`, `adaptation.py`, `runtime_engine.py`, `study.py`, `server.py`, `index.html`, `export_sft_dataset.py` |
| **2. Verified functionality** | Live Chromium E2E (Phase 1 + Phase 2 `Ollama · qwen2.5:0.5b`), `57+` automated tests, API preferences/withdrawal/export, hardware probe |
| **3. Simulation-based evidence** | Primary 2,175-window ML CV, LinUCB policy convergence (`5 seeds × 350 ep.`), scenario & personalization benchmarks |
| **4. Pending human validation** | Real NASA-TLX, real task completion time, human diagnosis acceptance (`study.py` ready; `0` real participants) |
| **5. Hardware-dependent capabilities** | Sub-second local LLM inference, remote GPU endpoint live check, external GPU QLoRA retraining |
