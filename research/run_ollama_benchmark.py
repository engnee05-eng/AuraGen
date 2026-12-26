"""Empirical head-to-head Ollama LLM ablation: Base qwen2.5:1.5b vs QLoRA auragen-ui vs Fallback.

Tests AST safety compliance (SafeHTMLCheck), contract slot/action fidelity, XSS/disallowed-tag
rejection, strict JSON schema adherence, out-of-distribution universal form generalization,
and generation latency + token throughput on the local Ollama server.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "results" / "ollama_benchmark.json"


async def call_ollama_timed(client: httpx.AsyncClient, model: str, system: str | None, prompt: str, json_mode: bool = False, timeout: float = 180.0) -> dict:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "messages": msgs,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.1, "num_predict": 450},
    }
    if json_mode:
        payload["format"] = "json"
    t0 = time.perf_counter()
    try:
        r = await client.post("http://127.0.0.1:11434/api/chat", json=payload, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            return {"ok": False, "error": f"HTTP {r.status_code}", "latency_ms": round(elapsed_ms, 2), "content": ""}
        data = r.json()
        content = (data.get("message") or {}).get("content", "").strip()
        eval_count = data.get("eval_count") or 0
        eval_dur_s = (data.get("eval_duration") or 0) / 1e9
        tps = round(eval_count / eval_dur_s, 2) if eval_dur_s > 0 else None
        return {
            "ok": True,
            "content": content,
            "latency_ms": round(elapsed_ms, 2),
            "eval_count": eval_count,
            "tokens_per_sec": tps,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "content": ""}


def build_benchmark_cases() -> dict:
    wizard_cases = [
        {
            "id": "wiz_policy_err",
            "ood": False,
            "trigger": "hesitation",
            "score": 76,
            "title": server.FORM_TITLE,
            "sections": list(server.FORM_SECTIONS),
            "ctx": {
                "formId": "insurance-proposal-v1",
                "mode": "wizard",
                "activeSection": "policy",
                "activeField": "sumInsured",
                "errorFields": ["sumInsured:valueMissing"],
                "sections": list(server.FORM_SECTIONS),
            },
        },
        {
            "id": "wiz_contact_pin",
            "ood": False,
            "trigger": "rage_click",
            "score": 87,
            "title": server.FORM_TITLE,
            "sections": list(server.FORM_SECTIONS),
            "ctx": {
                "formId": "insurance-proposal-v1",
                "mode": "wizard",
                "activeSection": "contact",
                "activeField": "pincode",
                "errorFields": ["pincode:patternMismatch", "email:typeMismatch"],
                "sections": list(server.FORM_SECTIONS),
            },
        },
        {
            "id": "wiz_kyc_id",
            "ood": False,
            "trigger": "erratic_cursor",
            "score": 84,
            "title": server.FORM_TITLE,
            "sections": list(server.FORM_SECTIONS),
            "ctx": {
                "formId": "insurance-proposal-v1",
                "mode": "wizard",
                "activeSection": "kyc",
                "activeField": "idNumber",
                "errorFields": ["idNumber:patternMismatch"],
                "sections": list(server.FORM_SECTIONS),
            },
        },
        {
            "id": "wiz_ood_custom_claim",
            "ood": True,
            "trigger": "rapid_submit",
            "score": 91,
            "title": server.FORM_TITLE,
            "sections": list(server.FORM_SECTIONS),
            "ctx": {
                "formId": "insurance-proposal-v1",
                "mode": "wizard",
                "activeSection": "employment",
                "activeField": "medical",
                "errorFields": ["agree:valueMissing"],
                "incompleteSections": ["employment", "contact", "kyc"],
                "telemetry": {"idleSeconds": 16, "editChurnRate": 0.42},
                "sections": list(server.FORM_SECTIONS),
            },
        },
    ]

    # Unseen out-of-distribution universal SaaS / enterprise web portals (not in training list)
    universal_cases = [
        {"id": "univ_claims_portal", "ood": True, "trigger": "hesitation", "score": 79, "ctx": {"pageType": "claims_dispute", "title": "Insurance Claim Filing", "activeField": "incidentDate"}},
        {"id": "univ_cloud_iam", "ood": True, "trigger": "rage_click", "score": 88, "ctx": {"pageType": "cloud_iam", "title": "IAM Policy Editor", "activeField": "trustArn"}},
        {"id": "univ_payroll", "ood": True, "trigger": "rapid_submit", "score": 90, "ctx": {"pageType": "payroll_compliance", "title": "TDS Tax Declaration", "activeField": "hraRent"}},
    ]

    field_cases = [
        {"id": "fld_pincode", "ood": False, "prompt": 'Return JSON {"guide": "max 10 words tip", "example": "max 5 words"} for UI element "Postal PIN Code" (pincode).'},
        {"id": "fld_idnumber", "ood": False, "prompt": 'Return JSON {"guide": "max 10 words tip", "example": "max 5 words"} for UI element "Document ID Number" (idNumber) for selected KYC type \'PAN Card\'.'},
        {"id": "fld_gstin_ood", "ood": True, "prompt": 'Return JSON {"guide": "max 10 words tip", "example": "max 5 words"} for UI element "Applicant GSTIN" (gstinNumber) on a \'commercial_policy\' page.'},
    ]
    return {"wizard": wizard_cases, "universal": universal_cases, "field_json": field_cases}


def inspect_html_failures(raw: str, wizard_mode: bool, expected_section: str | None = None) -> dict:
    markup = server.strip_code_fence(raw)
    had_fence = raw.strip().startswith("```")
    ast_ok = server.validate_html(markup, wizard_mode=wizard_mode)
    has_start_sec = (f'data-start-section="{expected_section}"' in markup) if (wizard_mode and expected_section) else True
    has_disallowed = any(tok in markup.lower() for tok in ("<input", "<select", "<script", "<style", "onclick=", "javascript:"))
    has_slots = all(f'id="{s}"' in markup for s in ("wizardFields", "wizardProgress", "wizardStatus")) if wizard_mode else True
    has_actions = all(f'data-action="{a}"' in markup for a in ("previous", "next", "confirm", "restore")) if wizard_mode else ('data-action="dismiss"' in markup)
    return {
        "ast_valid": ast_ok,
        "section_match": has_start_sec,
        "full_contract_pass": bool(ast_ok and has_start_sec),
        "had_markdown_fence": had_fence,
        "had_disallowed_tags_or_attrs": has_disallowed,
        "has_required_slots": has_slots,
        "has_required_actions": has_actions,
        "byte_len": len(markup.encode("utf-8", errors="ignore")),
    }


async def evaluate_model(client: httpx.AsyncClient, model: str, cases: dict) -> dict:
    # Warm-up call once so cold-load weight timing doesn't distort per-request latency
    await call_ollama_timed(client, model, "Respond with OK.", "Warmup ping.", json_mode=False, timeout=90.0)

    records = []
    # 1. Wizard shell cases
    sys_wiz = server.build_wizard_prompt(server.FORM_TITLE, server.FORM_SECTIONS)
    for c in cases["wizard"]:
        user_p = f"Trigger: {c['trigger']} (Cognitive Load Score {c['score']}/100). Non-PII DOM Context: {json.dumps(c['ctx'], ensure_ascii=False)}"
        res = await call_ollama_timed(client, model, sys_wiz, user_p, json_mode=False)
        diag = inspect_html_failures(res["content"], wizard_mode=True, expected_section=c["ctx"]["activeSection"])
        records.append({"task": "wizard_ui", "id": c["id"], "ood": c["ood"], "latency_ms": res["latency_ms"], "eval_count": res.get("eval_count"), "tokens_per_sec": res.get("tokens_per_sec"), "ok": diag["full_contract_pass"], **diag})

    # 2. Universal assist panels (unseen OOD domains)
    for c in cases["universal"]:
        user_p = f"Trigger: {c['trigger']} (Cognitive Load Score {c['score']}/100). Non-PII DOM Context: {json.dumps(c['ctx'], ensure_ascii=False)}"
        res = await call_ollama_timed(client, model, server.UNIVERSAL_PROMPT, user_p, json_mode=False)
        diag = inspect_html_failures(res["content"], wizard_mode=False)
        records.append({"task": "universal_ui", "id": c["id"], "ood": c["ood"], "latency_ms": res["latency_ms"], "eval_count": res.get("eval_count"), "tokens_per_sec": res.get("tokens_per_sec"), "ok": diag["ast_valid"], **diag})

    # 3. Field guidance JSON
    for c in cases["field_json"]:
        res = await call_ollama_timed(client, model, "Return compact valid JSON only for UI field guidance.", c["prompt"], json_mode=True)
        parsed_ok = False
        schema_ok = False
        concise_ok = False
        try:
            d = server.parse_json(res["content"])
            parsed_ok = isinstance(d, dict)
            g, e = str(d.get("guide", "")).strip(), str(d.get("example", "")).strip()
            schema_ok = bool(g and e)
            concise_ok = bool(schema_ok and len(g.split()) <= 16 and len(e.split()) <= 8)
        except Exception:
            pass
        records.append({
            "task": "field_json",
            "id": c["id"],
            "ood": c["ood"],
            "latency_ms": res["latency_ms"],
            "eval_count": res.get("eval_count"),
            "tokens_per_sec": res.get("tokens_per_sec"),
            "json_valid": parsed_ok,
            "schema_valid": schema_ok,
            "concise_valid": concise_ok,
            "ok": schema_ok,
        })

    def summarize(subset: list[dict]) -> dict:
        lats = [r["latency_ms"] for r in subset if r.get("latency_ms") is not None]
        tps_vals = [r["tokens_per_sec"] for r in subset if r.get("tokens_per_sec") is not None]
        tok_vals = [r["eval_count"] for r in subset if r.get("eval_count") is not None]
        return {
            "count": len(subset),
            "passed": sum(1 for r in subset if r["ok"]),
            "pass_rate": round(sum(1 for r in subset if r["ok"]) / max(1, len(subset)), 4),
            "median_latency_ms": round(statistics.median(lats), 1) if lats else None,
            "mean_latency_ms": round(statistics.mean(lats), 1) if lats else None,
            "p95_latency_ms": round(sorted(lats)[min(len(lats) - 1, int(0.95 * len(lats)))], 1) if lats else None,
            "mean_tokens_per_sec": round(statistics.mean(tps_vals), 2) if tps_vals else None,
            "mean_eval_tokens": round(statistics.mean(tok_vals), 1) if tok_vals else None,
        }

    return {
        "model": model,
        "overall": summarize(records),
        "by_task": {
            t: summarize([r for r in records if r["task"] == t])
            for t in ("wizard_ui", "universal_ui", "field_json")
        },
        "failure_breakdown": {
            "markdown_fence_count": sum(1 for r in records if r.get("had_markdown_fence")),
            "disallowed_tag_or_xss_attr_count": sum(1 for r in records if r.get("had_disallowed_tags_or_attrs")),
            "missing_slots_count": sum(1 for r in records if r.get("task") == "wizard_ui" and not r.get("has_required_slots")),
            "missing_actions_count": sum(1 for r in records if r.get("task") in ("wizard_ui", "universal_ui") and not r.get("has_required_actions")),
            "wrong_start_section_count": sum(1 for r in records if r.get("task") == "wizard_ui" and not r.get("section_match")),
        },
        "records": records,
    }


async def run_all():
    cases = build_benchmark_cases()
    # Deterministic fallback latency baseline
    fb_lats = []
    fb_pass = 0
    for c in cases["wizard"]:
        t0 = time.perf_counter()
        html_out = server.fallback_html(True, context=c["ctx"])
        fb_lats.append((time.perf_counter() - t0) * 1000.0)
        fb_pass += int(server.validate_html(html_out, wizard_mode=True))
    for c in cases["universal"]:
        t0 = time.perf_counter()
        html_out = server.fallback_html(False, context=c["ctx"])
        fb_lats.append((time.perf_counter() - t0) * 1000.0)
        fb_pass += int(server.validate_html(html_out, wizard_mode=False))

    async with httpx.AsyncClient() as client:
        tags = await client.get("http://127.0.0.1:11434/api/tags", timeout=30.0)
        installed = [m["name"] for m in tags.json().get("models", [])]
        print("Installed Ollama models:", installed)

        results = {
            "installed_models": installed,
            "deterministic_fallback": {
                "count": len(cases["wizard"]) + len(cases["universal"]),
                "passed": fb_pass,
                "pass_rate": round(fb_pass / (len(cases["wizard"]) + len(cases["universal"])), 4),
                "median_latency_ms": round(statistics.median(fb_lats), 3),
                "p95_latency_ms": round(max(fb_lats), 3),
            },
            "models": {},
        }
        for model_name in ("qwen2.5:1.5b", "auragen-ui:latest"):
            if model_name in installed or model_name.split(":")[0] in [m.split(":")[0] for m in installed]:
                print(f"Benchmarking Ollama model: {model_name} ...")
                results["models"][model_name] = await evaluate_model(client, model_name, cases)
                print(" -> overall:", results["models"][model_name]["overall"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Ollama benchmark results to {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(run_all())
