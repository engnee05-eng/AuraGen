"""Apples-to-apples Ollama Diagnosis Benchmark: Cold-start, Warm-start, TTFT, tok/s & accuracy.

Tests lightweight models (qwen2.5:0.5b, qwen2.5:1.5b, auragen-ui:latest) with optimized
compact prompt, num_ctx=512, num_predict=130, num_thread=4, and keep_alive='15m'.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "research" / "results" / "ollama_diagnosis_bench.json"

STRATS = [
    "guided_wizard",
    "single_column_focus",
    "progressive_disclosure",
    "contextual_guided_input",
    "error_correction_workflow",
    "contextual_explanation",
]

SYS_COMPACT = (
    "Return JSON only: "
    '{"cause":"short root cause","component":"sec:field","evidence":["s1"],'
    '"alt":["other"],"conf":0.8,"strategy":"one of ' + ",".join(STRATS) + '"}. No emotion claims.'
)

CASES = [
    ("validation_fmt", "kyc:idNumber", "validation_format_struggle", "err30=0.45,churn=0.38,idle=5.2s", "error_correction_workflow"),
    ("hesitation", "policy:startDate", "hesitation_stall", "err_idle=8.1s,err30=0.10,d_idle=+3.2s", "contextual_guided_input"),
    ("nav_loop", "contact:pincode", "navigation_loop_confusion", "revisit=0.46,switches=7,err30=0.04", "single_column_focus"),
    ("rage_click", "kyc:agree", "rage_repeat_failure", "retries=4,misclick=0.31,bursts=2.5", "guided_wizard"),
]


def stream_once(model: str, case: tuple[str, str, str, str, str]) -> dict:
    cid, comp, cat, ev, expected_strat = case
    user_p = f"comp={comp} cat={cat} sig={ev}"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYS_COMPACT}, {"role": "user", "content": user_p}],
        "format": "json",
        "stream": True,
        "keep_alive": "15m",
        "options": {"temperature": 0.1, "num_ctx": 512, "num_predict": 130, "num_thread": 4},
    }
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = []
    eval_count = 0
    eval_dur_ns = 0
    try:
        with httpx.stream("POST", "http://127.0.0.1:11434/api/chat", json=payload, timeout=180.0) as r:
            for line in r.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                txt = (obj.get("message") or {}).get("content", "")
                if txt and ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if txt:
                    chunks.append(txt)
                if obj.get("done"):
                    eval_count = int(obj.get("eval_count") or 0)
                    eval_dur_ns = int(obj.get("eval_duration") or 0)
                    break
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        raw = "".join(chunks).strip()
        tps = round(eval_count / (eval_dur_ns / 1e9), 2) if eval_dur_ns > 0 else None
        json_ok = False
        strat_ok = False
        strat_match = False
        parsed = {}
        try:
            parsed = json.loads(raw)
            json_ok = isinstance(parsed, dict) and bool(parsed.get("cause"))
            s_val = parsed.get("strategy")
            strat_ok = s_val in STRATS
            strat_match = (s_val == expected_strat)
        except Exception:
            pass
        return {
            "case": cid,
            "total_ms": total_ms,
            "ttft_ms": ttft_ms,
            "eval_tokens": eval_count,
            "tok_per_sec": tps,
            "json_valid": json_ok,
            "strategy_valid": strat_ok,
            "expected_strategy_match": strat_match,
            "predicted_strategy": parsed.get("strategy"),
            "cause": str(parsed.get("cause", ""))[:120],
        }
    except Exception as exc:
        return {"case": cid, "error": f"{type(exc).__name__}: {exc}", "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def main() -> None:
    tags = httpx.get("http://127.0.0.1:11434/api/tags", timeout=10.0).json()
    installed = [m["name"] for m in tags.get("models", [])]
    targets = [m for m in ("qwen2.5:0.5b", "qwen2.5:1.5b", "auragen-ui:latest") if m in installed]
    print("Benchmarking models:", targets, flush=True)

    results = {"installed": installed, "models": {}}
    for m in targets:
        print(f"\n=== {m} ===", flush=True)
        # First call is COLD (unload others implicitly by keep_alive=0 check first)
        runs = []
        for idx, c in enumerate(CASES):
            res = stream_once(m, c)
            tag = "COLD" if idx == 0 else "WARM"
            print(f"  [{tag}] {c[0]}: total={res.get('total_ms')}ms ttft={res.get('ttft_ms')}ms "
                  f"tps={res.get('tok_per_sec')} json={res.get('json_valid')} strat={res.get('predicted_strategy')}", flush=True)
            runs.append(res)
        warm = runs[1:]
        warm_lats = [r["total_ms"] for r in warm if "total_ms" in r]
        warm_ttfts = [r["ttft_ms"] for r in warm if r.get("ttft_ms") is not None]
        tps_list = [r["tok_per_sec"] for r in warm if r.get("tok_per_sec") is not None]
        results["models"][m] = {
            "cold_total_ms": runs[0].get("total_ms"),
            "cold_ttft_ms": runs[0].get("ttft_ms"),
            "warm_p50_ms": round(statistics.median(warm_lats), 1) if warm_lats else None,
            "warm_p95_ms": round(max(warm_lats), 1) if warm_lats else None,
            "warm_ttft_p50_ms": round(statistics.median(warm_ttfts), 1) if warm_ttfts else None,
            "warm_tok_per_sec": round(statistics.mean(tps_list), 2) if tps_list else None,
            "json_valid_rate": round(sum(1 for r in runs if r.get("json_valid")) / len(runs), 3),
            "strategy_valid_rate": round(sum(1 for r in runs if r.get("strategy_valid")) / len(runs), 3),
            "expected_match_rate": round(sum(1 for r in runs if r.get("expected_strategy_match")) / len(runs), 3),
            "runs": runs,
        }
        # Unload model cleanly before benchmarking the next one so RAM stays free
        try:
            httpx.post("http://127.0.0.1:11434/api/generate", json={"model": m, "keep_alive": 0}, timeout=10.0)
        except Exception:
            pass

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark to {OUT}", flush=True)


if __name__ == "__main__":
    main()
