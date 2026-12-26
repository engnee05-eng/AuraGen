"""Comprehensive unit and integration test suite for AuraGen web, ML, Ollama, and hardening layers."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cognitive  # noqa: E402
import server  # noqa: E402
from cognitive import (  # noqa: E402
    DEFAULT_TUTORTRACE_DIR,
    WINDOW_FEATURE_NAMES,
    ProactiveTriggerEngine,
    TelemetryEvent,
    TriggerConfig,
    _make_hgb_calibrated,
    evaluate_subject_cv,
    extract_windows,
    generate_bootstrap_sessions,
    load_public_workload_csv,
    load_tutortrace_csv,
    load_tutortrace_windows,
    windows_to_matrix,
)
from core import (  # noqa: E402
    AppSettings,
    BoundedTTLCache,
    CircuitBreaker,
    JsonLogFormatter,
    redact_sensitive,
    request_id_var,
    sanitize_prompt_text,
)


@pytest.fixture(autouse=True)
def reset_caches(tmp_path, monkeypatch):
    """Isolate caches, rate limiters, circuit breakers, sessions, and SQLite DB per test."""
    server.UI_CACHE.clear()
    server.UI_CACHE_PROVIDER.clear()
    server.FIELD_GUIDE_CACHE.clear()
    server.FIELD_GUIDE_SOURCES.clear()
    server.RATE_LIMITER.clear()
    server.WS_RATE_LIMITER.clear()
    server._OLLAMA_CB.reset()
    server._GEMINI_CB.reset()
    server.get_trigger_engine()._sessions.clear()
    monkeypatch.setitem(server._OLLAMA_PROBE_CACHE, "ts", 0.0)
    monkeypatch.setitem(server._OLLAMA_PROBE_CACHE, "ok", False)
    monkeypatch.setitem(server._OLLAMA_PROBE_CACHE, "models", [])
    monkeypatch.setattr(server, "OLLAMA_ENABLED", False)
    monkeypatch.setattr(server, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    yield
    server.UI_CACHE.clear()
    server.UI_CACHE_PROVIDER.clear()
    server.FIELD_GUIDE_CACHE.clear()
    server.FIELD_GUIDE_SOURCES.clear()
    server.RATE_LIMITER.clear()
    server.WS_RATE_LIMITER.clear()
    server._OLLAMA_CB.reset()
    server._GEMINI_CB.reset()
    server.get_trigger_engine()._sessions.clear()


# ---------------------------------------------------------------------------
# 1. Core Adaptive UI, HTML AST Validator, Streaming, Ollama & PDF Tests
# ---------------------------------------------------------------------------


def test_schema_auto_discovery():
    title, sections, fields = server.load_form_schema()
    assert "Proposal" in title
    assert sections == ["policy", "personal", "employment", "contact", "kyc"]
    assert len(fields) >= 25
    assert "fullName" in fields
    assert "pincode" in fields
    assert "agree" in fields


def test_safe_html_validator_accepts_valid_wizard_with_step_plan():
    valid_markup = (
        '<div class="wizard-box">'
        '<h2>Let us simplify this step</h2>'
        '<p>We noticed difficulty on Contact details.</p>'
        '<div class="wizard-callout"><strong>Quick Tips</strong>'
        '<ul class="wizard-checklist"><li>Use 6-digit PIN</li></ul></div>'
        '<div class="wizard-plan-data">'
        '<span data-step-section="contact" data-step-prompt="Check your email and PIN code." data-step-optional="address"></span>'
        '<span data-step-section="policy" data-step-prompt="Confirm coverage plan."></span>'
        '</div>'
        '<form id="wizardForm" data-start-section="contact">'
        '<div id="wizardFields"></div>'
        '<div id="wizardProgress"></div>'
        '<div id="wizardStatus"></div>'
        '<div class="wizard-actions">'
        '<button type="button" class="btn-ghost" data-action="previous">Previous</button>'
        '<button type="button" class="btn-primary" data-action="next">Next</button>'
        '<button type="button" class="btn-success" data-action="confirm">Confirm</button>'
        '<button type="button" class="btn-ghost" data-action="restore">Back</button>'
        '</div></form></div>'
    )
    assert server.validate_html(valid_markup, wizard_mode=True) is True


@pytest.mark.parametrize(
    "malicious_markup",
    [
        '<div class="wizard-box"><script>alert(1)</script></div>',
        '<div class="wizard-box"><form id="wizardForm"><div id="wizardFields" onclick="alert(1)"></div><div id="wizardProgress"></div><div id="wizardStatus"></div><button type="button" data-action="previous">P</button><button type="button" data-action="next">N</button><button type="button" data-action="confirm">C</button><button type="button" data-action="restore">R</button></form></div>',
        '<div class="wizard-box"><form id="wizardForm"><div id="wizardFields"><input type="text"></div><div id="wizardProgress"></div><div id="wizardStatus"></div><button type="button" data-action="previous">P</button><button type="button" data-action="next">N</button><button type="button" data-action="confirm">C</button><button type="button" data-action="restore">R</button></form></div>',
        '<div class="wizard-box"><div class="wizard-plan-data"><span data-step-section="hacked_section"></span></div><form id="wizardForm"><div id="wizardFields"></div><div id="wizardProgress"></div><div id="wizardStatus"></div><button type="button" data-action="previous">P</button><button type="button" data-action="next">N</button><button type="button" data-action="confirm">C</button><button type="button" data-action="restore">R</button></form></div>',
        '<div class="wizard-box"><!-- comment --><form id="wizardForm"><div id="wizardFields"></div><div id="wizardProgress"></div><div id="wizardStatus"></div><button type="button" data-action="previous">P</button><button type="button" data-action="next">N</button><button type="button" data-action="confirm">C</button><button type="button" data-action="restore">R</button></form></div>',
        '<div class="wizard-box"><form id="wizardForm" data-target="javascript:alert(1)"><div id="wizardFields"></div><div id="wizardProgress"></div><div id="wizardStatus"></div><button type="button" data-action="previous">P</button><button type="button" data-action="next">N</button><button type="button" data-action="confirm">C</button><button type="button" data-action="restore">R</button></form></div>',
    ],
)
def test_safe_html_validator_blocks_unsafe_or_invalid_markup(malicious_markup):
    assert server.validate_html(malicious_markup, wizard_mode=True) is False


def test_sanitize_dom_context_strips_pii_and_keeps_safe_metadata():
    dirty_ctx = {
        "formId": "insurance-proposal-v1",
        "activeSection": "contact",
        "activeField": "pincode",
        "fullName": "Jane Doe",
        "email": "jane@secret.com",
        "idNumber": "ABCDE1234F",
        "errorFields": ["pincode:patternMismatch", "email:typeMismatch"],
        "telemetry": {
            "cursorVelocity": 1650,
            "idleSeconds": 6,
            "interactions": 5,
            "totalClicks": 8,
            "clickErrors": 3,
            "clickErrorRate": 0.375,
            "fieldSwitches": 4,
            "secretValue": "do-not-keep",
        },
    }
    safe = server.sanitize_dom_context(dirty_ctx)
    assert "fullName" not in safe
    assert "email" not in safe
    assert "idNumber" not in safe
    assert "secretValue" not in safe["telemetry"]
    assert safe["activeSection"] == "contact"
    assert safe["errorFields"] == ["pincode:patternMismatch", "email:typeMismatch"]
    assert safe["telemetry"]["clickErrorRate"] == 0.375


def test_warm_ui_cache_covers_all_sections(monkeypatch):
    monkeypatch.setattr(server, "get_api_keys", lambda: ["fake-key"])
    called_sections = []

    async def fake_stream(prompt, system=None, timeout=1.8, on_chunk=None):
        return server.fallback_html(wizard_mode=True, context={"activeSection": "policy"})

    async def fake_ask(prompt, system=None, json_mode=False, timeout=5.0):
        m = server.re.search(r'"activeSection":\s*"([^"]+)"', prompt)
        sec = m.group(1) if m else "policy"
        called_sections.append(sec)
        return server.fallback_html(wizard_mode=True, context={"activeSection": sec})

    monkeypatch.setattr(server, "ask_gemini", fake_ask)
    monkeypatch.setattr(server, "ask_gemini_stream", fake_stream)
    asyncio.run(server.warm_ui_cache())

    for sec in server.FORM_SECTIONS:
        assert sec in called_sections
    assert len(server.UI_CACHE) == len(server.FORM_SECTIONS) * 4


def test_cache_hit_and_fallback_latency(monkeypatch):
    monkeypatch.setattr(server, "get_api_keys", lambda: [])
    ctx = {"formId": "insurance-proposal-v1", "activeSection": "contact", "incompleteSections": server.FORM_SECTIONS}

    t0 = time.perf_counter()
    html_out, source = asyncio.run(server.generate_adaptive_ui("hesitation", 75, ctx))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert source == "SERVER_SAFE_FALLBACK"
    assert server.validate_html(html_out, wizard_mode=True) is True
    assert 'data-start-section="contact"' in html_out
    assert "wizard-plan-data" in html_out
    assert elapsed_ms < 200

    sample_html = server.fallback_html(wizard_mode=True, context=ctx)
    key = f'1|hesitation|{json.dumps({"activeSection": "contact", "formId": "insurance-proposal-v1", "incompleteSections": server.FORM_SECTIONS}, sort_keys=True)}'
    server.UI_CACHE[key] = sample_html

    t1 = time.perf_counter()
    cached_html, cached_src = asyncio.run(
        server.generate_adaptive_ui(
            "hesitation",
            88,
            {**ctx, "completedFieldCount": 7, "totalFieldCount": 26, "telemetry": {"cursorVelocity": 999}},
        )
    )
    cached_ms = (time.perf_counter() - t1) * 1000
    assert cached_src == "CACHE_HIT"
    assert cached_html == sample_html
    assert cached_ms < 50


def test_http_endpoints_and_websocket_streaming(monkeypatch):
    monkeypatch.setattr(server, "get_api_keys", lambda: [])

    async def fake_stream(prompt, system=None, timeout=1.8, on_chunk=None):
        part1 = '<div class="wizard-box"><h2>Easy Step</h2><p>Let us fix your PIN code.</p>'
        part2 = (
            '<div class="wizard-callout"><strong>Tips</strong><ul class="wizard-checklist"><li>6 digits only</li></ul></div>'
            '<div class="wizard-plan-data"><span data-step-section="contact" data-step-prompt="Verify your PIN code."></span></div>'
            '<form id="wizardForm" data-start-section="contact">'
            '<div id="wizardFields"></div><div id="wizardProgress"></div><div id="wizardStatus"></div>'
            '<div class="wizard-actions">'
            '<button type="button" class="btn-ghost" data-action="previous">Previous</button>'
            '<button type="button" class="btn-primary" data-action="next">Next</button>'
            '<button type="button" class="btn-success" data-action="confirm">Confirm</button>'
            '<button type="button" class="btn-ghost" data-action="restore">Back</button>'
            '</div></form></div>'
        )
        if on_chunk:
            await on_chunk(part1)
            await on_chunk(part2)
        return part1 + part2

    monkeypatch.setattr(server, "ask_gemini_stream", fake_stream)

    with TestClient(server.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["fields_discovered"] >= 25

        adapt = client.post(
            "/api/adapt",
            json={"trigger": "rage_click", "cognitiveScore": 86, "domContext": {"formId": "insurance-proposal-v1", "activeSection": "contact"}},
        )
        assert adapt.status_code == 200
        assert adapt.json()["status"] == "ok"
        assert adapt.json()["latencyMs"] < 2000

        submit_bad = client.post("/api/proposals/submit", json={"sumInsured": "₹10,00,000", "agree": False})
        assert submit_bad.status_code == 400

        submit_ok = client.post(
            "/api/proposals/submit",
            json={
                "policyType": "Health Insurance",
                "sumInsured": "₹10,00,000",
                "tenure": "3 Years",
                "frequency": "Annual",
                "fullName": "Test Applicant",
                "email": "test@example.com",
                "pincode": "248001",
                "agree": True,
            },
        )
        assert submit_ok.status_code == 200
        assert submit_ok.json()["record"]["underwriting"]["assessedBy"] == "LOCAL_ENGINE"

        with client.websocket_connect("/ws/telemetry") as ws:
            ws.send_json({"type": "PING"})
            assert ws.receive_json() == {"type": "PONG"}

            ws.send_json(
                {
                    "events": [{"type": "erratic_cursor"}],
                    "cognitiveScore": 84,
                    "domContext": {"formId": "insurance-proposal-v1", "activeSection": "contact", "errorFields": ["pincode:patternMismatch"]},
                }
            )
            messages = []
            while True:
                msg = ws.receive_json()
                messages.append(msg)
                if msg.get("type") == "RENDER_UI":
                    break
            chunks = [m for m in messages if m["type"] == "RENDER_UI_CHUNK"]
            final = messages[-1]
            assert len(chunks) == 2
            assert final["source"] == "GEMINI_STREAM"
            assert final["astVerified"] is True
            assert final["latencyMs"] < 2000
            assert "Verify your PIN code." in final["html"]


def test_frontend_contains_streaming_step_plan_and_cooldown_logic():
    html_text = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "updateStreamPreview(response.chunk)" in html_text
    assert "parseStepPlans(root)" in html_text
    assert "collapseOptionalFields(" in html_text
    assert "getClickErrorRate()" in html_text
    assert "updateCognitiveScore(true)" in html_text
    assert "errorFields" in html_text
    assert "Ollama Local Shell" in html_text
    assert "Download Summary (PDF)" in html_text
    assert "buildReceiptPdfBlob" in html_text
    assert "-Receipt.pdf" in html_text
    assert "-Receipt.json" not in html_text


def test_ollama_adaptive_ui_streaming_and_health(monkeypatch):
    monkeypatch.setattr(server, "OLLAMA_ENABLED", True)
    monkeypatch.setattr(server, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(server, "OLLAMA_MODEL", "auragen-ui")
    monkeypatch.setattr(server, "get_api_keys", lambda: [])

    async def fake_ollama_ok(force=False):
        server._OLLAMA_PROBE_CACHE["models"] = ["auragen-ui:latest", "llama3.2:3b"]
        return True

    async def fake_ollama(prompt, system=None, json_mode=False, timeout=None):
        if json_mode:
            return '{"guide": "Enter your 6-digit numeric area postal code.", "example": "248001"}'
        return server.fallback_html(wizard_mode=True, context={"activeSection": "contact"})

    async def fake_ollama_stream(prompt, system=None, timeout=None, on_chunk=None):
        part1 = '<div class="wizard-box"><h2>Local Ollama Step</h2><p>Your entries remain private on this device.</p>'
        part2 = (
            '<div class="wizard-callout"><strong>Tips</strong><ul class="wizard-checklist"><li>Use 6-digit PIN</li></ul></div>'
            '<div class="wizard-plan-data"><span data-step-section="contact" data-step-prompt="Check your email and PIN."></span></div>'
            '<form id="wizardForm" data-start-section="contact">'
            '<div id="wizardFields"></div><div id="wizardProgress"></div><div id="wizardStatus"></div>'
            '<div class="wizard-actions">'
            '<button type="button" class="btn-ghost" data-action="previous">Previous</button>'
            '<button type="button" class="btn-primary" data-action="next">Next</button>'
            '<button type="button" class="btn-success" data-action="confirm">Confirm</button>'
            '<button type="button" class="btn-ghost" data-action="restore">Back</button>'
            '</div></form></div>'
        )
        if on_chunk:
            await on_chunk(part1)
            await on_chunk(part2)
        return part1 + part2

    monkeypatch.setattr(server, "is_ollama_available", fake_ollama_ok)
    monkeypatch.setattr(server, "ask_ollama", fake_ollama)
    monkeypatch.setattr(server, "ask_ollama_stream", fake_ollama_stream)

    with TestClient(server.app) as client:
        health = client.get("/health").json()
        assert health["ollama_available"] is True
        assert health["active_backend"] == "ollama"
        assert health["model"] == "auragen-ui:latest"

        guide_live = client.get("/api/field-guidance", params={"name": "pincode", "label": "Postal PIN Code"}).json()
        assert guide_live["source"] == "OLLAMA_LIVE"
        assert guide_live["example"] == "248001"

        guide_cached = client.get("/api/field-guidance", params={"name": "pincode", "label": "Postal PIN Code"}).json()
        assert guide_cached["source"] == "OLLAMA_CACHE"

        adapt = client.post(
            "/api/adapt",
            json={"trigger": "hesitation", "cognitiveScore": 78, "domContext": {"formId": "insurance-proposal-v1", "activeSection": "contact"}},
        )
        assert adapt.status_code == 200
        assert adapt.json()["source"] == "OLLAMA_STREAM"
        assert adapt.json()["astVerified"] is True

        server.UI_CACHE.clear()
        with client.websocket_connect("/ws/telemetry") as ws:
            ws.send_json({"events": [{"type": "hesitation"}], "cognitiveScore": 80, "domContext": {"formId": "insurance-proposal-v1", "activeSection": "contact"}})
            msgs = []
            while True:
                m = ws.receive_json()
                msgs.append(m)
                if m.get("type") == "RENDER_UI":
                    break
            assert msgs[-1]["source"] == "OLLAMA_STREAM"
            assert msgs[-1]["astVerified"] is True
            assert len([m for m in msgs if m["type"] == "RENDER_UI_CHUNK"]) == 2


def test_ollama_sft_dataset_generator(tmp_path):
    from ollama.generate_dataset import generate_dataset

    out = tmp_path / "auragen_sft.jsonl"
    count = generate_dataset(out)
    assert count >= 60
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == count
    assert any(r["task"] == "wizard_ui" for r in rows)
    assert any(r["task"] == "universal_ui" for r in rows)
    assert any(r["task"] == "field_guidance" for r in rows)


def test_cognitive_ml_distinguishes_deliberate_from_genuine_struggle():
    bundle = cognitive.load_cognitive_model()
    assert bundle is not None
    assert bundle["metadata"]["metrics"]["deliberateFalsePositiveRate"] <= 0.02

    careful_reader = cognitive.predict_cognitive_load({
        "cursorVelocity": 220, "erraticBursts": 0, "idleSeconds": 18, "activeErrorIdle": 0,
        "clickErrorRate": 0.0, "sameControlClicks": 1, "validationErrors": 0, "rapidSubmitCount": 0,
        "fieldSwitches": 3, "revisitRatio": 0.05, "editChurnRate": 0.04, "completionRatio": 0.45,
        "progressRate": 2.4, "typingSteadiness": 0.92,
    })
    assert careful_reader["shouldAssist"] is False
    assert careful_reader["state"] in ("normal", "deliberate")

    playful_or_fast = cognitive.predict_cognitive_load({
        "cursorVelocity": 2100, "erraticBursts": 3, "idleSeconds": 1, "activeErrorIdle": 0,
        "clickErrorRate": 0.02, "sameControlClicks": 1, "validationErrors": 0, "rapidSubmitCount": 0,
        "fieldSwitches": 2, "revisitRatio": 0.0, "editChurnRate": 0.03, "completionRatio": 0.60,
        "progressRate": 6.5, "typingSteadiness": 0.90,
    })
    assert playful_or_fast["shouldAssist"] is False
    assert playful_or_fast["state"] == "deliberate"

    struggle = cognitive.predict_cognitive_load({
        "cursorVelocity": 890, "erraticBursts": 2, "idleSeconds": 14, "activeErrorIdle": 12,
        "clickErrorRate": 0.32, "sameControlClicks": 4, "validationErrors": 3, "rapidSubmitCount": 1,
        "fieldSwitches": 9, "revisitRatio": 0.55, "editChurnRate": 0.48, "completionRatio": 0.30,
        "progressRate": 0.8, "typingSteadiness": 0.25,
    })
    assert struggle["shouldAssist"] is True
    assert struggle["state"] == "genuine_struggle"
    assert struggle["cognitiveScore"] >= 50


def test_cognitive_score_http_and_websocket():
    with TestClient(server.app) as client:
        health = client.get("/health").json()
        assert "cognitive_model" in health
        assert health["cognitive_model"]["deliberateFalsePositiveRate"] is not None

        delib_res = client.post(
            "/api/cognitive-score",
            json={"telemetry": {"cursorVelocity": 1800, "erraticBursts": 3, "idleSeconds": 12, "activeErrorIdle": 0, "validationErrors": 0, "revisitRatio": 0.05, "editChurnRate": 0.02}},
        )
        assert delib_res.status_code == 200
        assert delib_res.json()["shouldAssist"] is False

        with client.websocket_connect("/ws/telemetry") as ws:
            ws.send_json({
                "type": "SCORE_TELEMETRY",
                "telemetry": {"idleSeconds": 11, "activeErrorIdle": 10, "validationErrors": 2, "revisitRatio": 0.5, "editChurnRate": 0.45, "clickErrorRate": 0.35, "sameControlClicks": 4},
            })
            msg = ws.receive_json()
            assert msg["type"] == "COGNITIVE_SCORE_RESPONSE"
            assert msg["shouldAssist"] is True
            assert msg["state"] == "genuine_struggle"


# ---------------------------------------------------------------------------
# 2. HistGradientBoosting Pipeline, Causal Windowing & Trigger Tests
# ---------------------------------------------------------------------------


def test_nan_preserved_for_missing_sensors_and_unwarmed_baselines():
    events = [
        TelemetryEvent(user_id="u1", session_id="s1", timestamp=2.0, task_id="contact", event_type="input", cursor_velocity=0.0),
        TelemetryEvent(user_id="u1", session_id="s1", timestamp=6.0, task_id="contact", event_type="validation_error", error_flag=1, retry_count=1, idle_ms=4000),
        TelemetryEvent(user_id="u1", session_id="s1", timestamp=12.0, task_id="contact", event_type="validation_error", error_flag=1, retry_count=2, idle_ms=6000),
    ]
    windows = extract_windows(events, short_window_s=10.0, long_window_s=30.0, stride_s=5.0)
    assert len(windows) >= 1
    X = windows_to_matrix(windows, WINDOW_FEATURE_NAMES)

    for col_name in ("hr_z_user", "hrv_z_user", "eda_z_user", "gaze_fixation_z_user", "mean_cursor_velocity_10s"):
        assert np.all(np.isnan(X[:, WINDOW_FEATURE_NAMES.index(col_name)]))


def test_causal_windowing_has_zero_future_leakage():
    prefix = [
        TelemetryEvent(user_id="u_leak", session_id="s1", timestamp=2.0, task_id="policy", event_type="input", hr_bpm=70.0),
        TelemetryEvent(user_id="u_leak", session_id="s1", timestamp=7.0, task_id="policy", event_type="input", hr_bpm=71.0),
        TelemetryEvent(user_id="u_leak", session_id="s1", timestamp=12.0, task_id="policy", event_type="input", hr_bpm=69.0),
    ]
    with_future = prefix + [
        TelemetryEvent(user_id="u_leak", session_id="s1", timestamp=35.0, task_id="contact", event_type="validation_error", error_flag=1, retry_count=4, hr_bpm=140.0),
        TelemetryEvent(user_id="u_leak", session_id="s1", timestamp=40.0, task_id="contact", event_type="validation_error", error_flag=1, retry_count=5, hr_bpm=145.0),
    ]
    assert extract_windows(prefix)[0].features == extract_windows(with_future)[0].features


def test_group_split_isolation_and_calibration():
    events = generate_bootstrap_sessions(n_users=6, sessions_per_user=2, seed=7)
    windows = [w for w in extract_windows(events) if w.struggle_label is not None]
    X = windows_to_matrix(windows, WINDOW_FEATURE_NAMES)
    y = np.array([int(w.struggle_label) for w in windows], dtype=np.int64)
    groups = np.array([w.user_id for w in windows])
    regimes = np.array([w.regime or "normal" for w in windows])

    oof_probs, metrics = evaluate_subject_cv(
        lambda x_tr, y_tr, g_tr: _make_hgb_calibrated(x_tr, y_tr, g_tr, n_calib_splits=3),
        X,
        y,
        groups,
        regimes=regimes,
        use_loso=True,
    )
    assert oof_probs.shape == y.shape
    assert np.all((oof_probs >= 0.0) & (oof_probs <= 1.0))
    assert metrics["pr_auc"] >= 0.90
    assert metrics["brier_score"] <= 0.10
    assert len(metrics["threshold_tradeoffs"]) >= 5


def test_trigger_engine_cooldown_session_cap_and_dismissal_backoff():
    engine = ProactiveTriggerEngine(
        config=TriggerConfig(
            issue_threshold=0.55,
            load_threshold=0.40,
            high_confidence_bypass=0.75,
            min_sustained_windows=2,
            cooldown_seconds=30.0,
            max_assists_per_session=2,
            max_assists_per_task=2,
            dismissal_backoff_base_s=60.0,
        )
    )
    struggle_feats = {
        "task_code": 3.0, "error_rate_10s": 0.65, "error_rate_30s": 0.55,
        "trailing_failure_streak": 4.0, "max_retry_30s": 4.0, "max_idle_s_10s": 10.0,
        "error_coupled_idle_s_30s": 10.0, "undo_backspace_ratio_30s": 0.45,
        "misclick_ratio_30s": 0.25, "task_revisit_ratio_30s": 0.50,
        "action_velocity_10s": 0.3, "action_velocity_drop": 0.4, "cursor_bursts_10s": 2.0,
        "mean_cursor_velocity_10s": 1100.0, "mean_dwell_s_30s": 8.0,
        "cursor_vel_z_user": None, "hr_z_user": None, "hrv_z_user": None,
        "eda_z_user": None, "gaze_fixation_z_user": None, "delta_error_rate": 0.2, "delta_idle_s": 3.0,
    }
    deliberate_feats = {
        "task_code": 0.0, "error_rate_10s": 0.0, "error_rate_30s": 0.0,
        "trailing_failure_streak": 0.0, "max_retry_30s": 0.0, "max_idle_s_10s": 15.0,
        "error_coupled_idle_s_30s": 0.0, "undo_backspace_ratio_30s": 0.0,
        "misclick_ratio_30s": 0.0, "task_revisit_ratio_30s": 0.0,
        "action_velocity_10s": 0.2, "action_velocity_drop": 0.0, "cursor_bursts_10s": 0.0,
        "mean_cursor_velocity_10s": 220.0, "mean_dwell_s_30s": 9.0,
        "cursor_vel_z_user": None, "hr_z_user": None, "hrv_z_user": None,
        "eda_z_user": None, "gaze_fixation_z_user": None, "delta_error_rate": 0.0, "delta_idle_s": 5.0,
    }

    delib = engine.evaluate_features("u_t", "s_t", "policy", deliberate_feats, now=100.0)
    assert delib["should_assist"] is False
    assert delib["state"] in ("deliberate", "normal")

    first = engine.evaluate_features("u_t", "s_t", "contact", struggle_feats, now=105.0)
    if not first["should_assist"]:
        first = engine.evaluate_features("u_t", "s_t", "contact", struggle_feats, now=110.0)
    assert first["should_assist"] is True
    assert first["suggested_intervention"] != "none"

    blocked = engine.evaluate_features("u_t", "s_t", "contact", struggle_feats, now=115.0)
    assert blocked["should_assist"] is False
    assert blocked["cooldown_remaining_s"] > 0.0
    assert "COOLDOWN_ACTIVE" in blocked["reason_codes"]

    fb = engine.record_feedback("u_t", "s_t", "dismissed", now=116.0)
    assert fb["backoff_remaining_s"] >= 60.0
    backoff_blocked = engine.evaluate_features("u_t", "s_t", "contact", struggle_feats, now=145.0)
    assert backoff_blocked["should_assist"] is False
    assert "COOLDOWN_ACTIVE" in backoff_blocked["reason_codes"]

    second = engine.evaluate_features("u_t", "s_t", "contact", struggle_feats, now=180.0)
    if not second["should_assist"]:
        second = engine.evaluate_features("u_t", "s_t", "contact", struggle_feats, now=185.0)
    assert second["should_assist"] is True
    assert second["assists_used"] == 2

    third = engine.evaluate_features("u_t", "s_t", "kyc", struggle_feats, now=250.0)
    assert third["should_assist"] is False
    assert "SESSION_ASSIST_CAP_REACHED" in third["reason_codes"]


def test_public_csv_and_tutortrace_loaders(tmp_path):
    pub_csv = tmp_path / "public_workload.csv"
    with pub_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subject_id", "session_id", "timestamp", "task_id", "error_flag", "hr_bpm", "nasa_tlx"])
        w.writerow(["sub1", "s1", "2.0", "contact", "0", "72", "25"])
        w.writerow(["sub1", "s1", "8.0", "contact", "1", "88", "82"])
    evs = load_public_workload_csv(pub_csv)
    assert len(evs) == 2
    assert evs[0].is_synthetic is False
    assert evs[1].struggle_label == 1

    tt_csv = tmp_path / "tutortrace.csv"
    with tt_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["student_id", "session_id", "timestamp", "problem_id", "behavioral_state", "error_flag", "help_imminent"])
        w.writerow(["stu1", "tt1", "5.0", "p1", "thinking", "0", "0"])
        w.writerow(["stu1", "tt1", "10.0", "p1", "debugging", "1", "1"])
    tt_evs = load_tutortrace_csv(tt_csv)
    assert len(tt_evs) == 2
    assert tt_evs[0].regime == "deliberate"
    assert tt_evs[1].struggle_label == 1

    if DEFAULT_TUTORTRACE_DIR.exists():
        real_ws = load_tutortrace_windows(DEFAULT_TUTORTRACE_DIR, max_rows_per_file=50)
        assert len(real_ws) > 0
        assert all(w.is_synthetic is False for w in real_ws)
        X_real = windows_to_matrix(real_ws, WINDOW_FEATURE_NAMES)
        assert np.all(np.isnan(X_real[:, WINDOW_FEATURE_NAMES.index("hr_z_user")]))


def test_readiness_and_assist_feedback_endpoints():
    with TestClient(server.app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert "X-Request-ID" in ready.headers
        assert ready.headers.get("X-Content-Type-Options") == "nosniff"

        fb = client.post("/api/assist-feedback", json={"userId": "u1", "sessionId": "s1", "action": "dismissed"})
        assert fb.status_code == 200
        assert fb.json()["dismiss_count"] >= 1


# ---------------------------------------------------------------------------
# 3. Security, Hardening, Resilience & Observability Tests
# ---------------------------------------------------------------------------


def test_app_settings_rejects_ssrf_schemes():
    with pytest.raises(ValidationError):
        AppSettings(ollama_base_url="file:///etc/passwd")
    with pytest.raises(ValidationError):
        AppSettings(ollama_base_url="ftp://127.0.0.1:21")
    with pytest.raises(ValidationError):
        AppSettings(ollama_base_url="not-a-url")

    ok = AppSettings(ollama_base_url="http://127.0.0.1:11434/")
    assert ok.ollama_base_url == "http://127.0.0.1:11434"


def test_json_log_formatter_and_redaction():
    raw = "key=AIzaSyDummySecretToken1234567890 auth=Bearer tok.abc.xyz mail=alice@example.com pan=ABCDE1234F"
    redacted = redact_sensitive(raw)
    assert "AIzaSyDummy" not in redacted
    assert "tok.abc.xyz" not in redacted
    assert "alice@example.com" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "[REDACTED_SECRET]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_ID]" in redacted

    fmt = JsonLogFormatter()
    token = request_id_var.set("req-abc-123")
    try:
        record = logging.LogRecord(
            name="httpx",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="HTTP Request: %s %s email=%s",
            args=("POST", "https://example.org", "bob@example.com"),
            exc_info=None,
        )
        parsed = json.loads(fmt.format(record))
        assert parsed["req_id"] == "req-abc-123"
        assert parsed["logger"] == "httpx"
        assert "bob@example.com" not in parsed["msg"]
        assert "[REDACTED_EMAIL]" in parsed["msg"]
    finally:
        request_id_var.reset(token)


def test_bounded_ttl_cache_lru_and_expiry(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("core.time.monotonic", lambda: now[0])

    cache = BoundedTTLCache(max_size=2, ttl_seconds=10.0)
    cache["a"] = "val_a"
    cache["b"] = "val_b"
    assert cache.get("a") == "val_a"
    cache["c"] = "val_c"
    assert "b" not in cache
    assert "a" in cache and "c" in cache

    now[0] += 11.0
    assert cache.get("a") is None
    assert len(cache) == 0


def test_circuit_breaker_transitions(monkeypatch):
    now = [500.0]
    monkeypatch.setattr("core.time.monotonic", lambda: now[0])

    cb = CircuitBreaker("test_llm", failure_threshold=2, recovery_timeout=5.0)
    assert cb.state == "closed" and cb.allow_request() is True

    cb.record_failure()
    assert cb.state == "closed"
    cb.record_failure()
    assert cb.state == "open" and cb.allow_request() is False

    now[0] += 5.1
    assert cb.state == "half_open" and cb.allow_request() is True

    cb.record_success()
    assert cb.state == "closed"
    assert cb._failures == 0


def test_score_cognitive_payload_respects_policy_blocks(monkeypatch):
    engine = server.get_trigger_engine()
    uid, sid = "u_pol", "s_pol"
    engine.record_feedback(uid, sid, "dismissed", now=1e12)
    engine.record_feedback(uid, sid, "dismissed", now=1e12)

    monkeypatch.setattr(
        cognitive,
        "predict_cognitive_load",
        lambda _tel: {
            "shouldAssist": True,
            "state": "genuine_struggle",
            "cognitiveScore": 95,
            "probabilities": {"genuine_struggle": 0.99, "normal": 0.01, "deliberate": 0.0},
        },
    )
    decision = server._score_cognitive_payload({
        "userId": uid,
        "sessionId": sid,
        "telemetry": {
            "idleSeconds": 15,
            "activeErrorIdle": 14,
            "validationErrors": 5,
            "editChurnRate": 0.6,
            "revisitRatio": 0.6,
        },
    })
    assert "DISMISSAL_RATE_BACKOFF" in decision["reason_codes"] or "COOLDOWN_ACTIVE" in decision["reason_codes"]
    assert decision["shouldAssist"] is False


def test_trigger_engine_relative_clock_and_lru_eviction(tmp_path):
    engine = ProactiveTriggerEngine(
        bundle_path=tmp_path / "missing_bundle.joblib",
        config=TriggerConfig(max_sessions=3, session_ttl_seconds=3600.0, dismissal_backoff_base_s=30.0),
    )
    engine.ingest_event_and_evaluate(
        TelemetryEvent(user_id="u1", session_id="s1", timestamp=10.0, task_id="kyc", event_type="idle_tick", error_flag=1, idle_ms=10000)
    )
    fb = engine.record_feedback("u1", "s1", "dismissed", now=None)
    assert fb["backoff_remaining_s"] >= 29.0

    later = engine.ingest_event_and_evaluate(
        TelemetryEvent(
            user_id="u1",
            session_id="s1",
            timestamp=15.0,
            task_id="kyc",
            event_type="validation_error",
            error_flag=1,
            retry_count=3,
            idle_ms=12000,
        )
    )
    assert "COOLDOWN_ACTIVE" in later["reason_codes"]
    assert later["should_assist"] is False

    engine.get_session_state("u2", "s2")
    engine.get_session_state("u3", "s3")
    engine.get_session_state("u4", "s4")
    assert len(engine._sessions) == 3
    assert ("u1", "s1") not in engine._sessions


def test_http_hardening_headers_limits_and_sanitization(monkeypatch):
    cleaned = sanitize_prompt_text("Hello\n`<script>World`>\t!", max_len=20)
    assert "\n" not in cleaned and "`" not in cleaned and "<" not in cleaned and ">" not in cleaned
    assert len(cleaned) <= 20

    async def fake_guide(*_args, **_kwargs):
        return {"guide": "Test guide", "example": "Test ex"}, "TEST"

    async def _fake_ui(*_args, **_kwargs):
        return '<div class="wizard-box"></div>', "TEST"

    monkeypatch.setattr(server, "get_field_guidance", fake_guide)
    monkeypatch.setattr(server, "generate_adaptive_ui", _fake_ui)

    with TestClient(server.app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert "X-Request-ID" in r.headers
        assert r.headers.get("X-Content-Type-Options") == "nosniff"
        assert r.headers.get("X-Frame-Options") == "DENY"
        assert "default-src 'self'" in r.headers.get("Content-Security-Policy", "")

        bad_fb = client.post("/api/assist-feedback", json={"action": "unknown_action"})
        assert bad_fb.status_code == 400
        assert bad_fb.json()["status"] == "error"

        bad_type = client.post("/api/adapt", json=["not", "an", "object"])
        assert bad_type.status_code == 400
        assert bad_type.json()["status"] == "error"

        monkeypatch.setattr(server.SETTINGS, "max_request_bytes", 128)
        big_res = client.post("/api/adapt", json={"trigger": "hesitation", "cognitiveScore": 80, "domContext": {"pad": "x" * 300}})
        assert big_res.status_code == 413
        assert big_res.json()["status"] == "error"
        assert "req_id" in big_res.json()

        monkeypatch.setattr(server.SETTINGS, "max_request_bytes", 131_072)
        monkeypatch.setattr(server.RATE_LIMITER, "max_rpm", 2)
        server.RATE_LIMITER.clear()
        assert client.post("/api/assist-feedback", json={"action": "accepted"}).status_code == 200
        assert client.post("/api/assist-feedback", json={"action": "helpful"}).status_code == 200
        limited = client.post("/api/assist-feedback", json={"action": "accepted"})
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
        assert limited.json()["status"] == "error"


def test_frontend_hardening_guards():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "CSS.escape" in html
    assert "lastStreamChunkAt" in html
    assert 'sendAssistFeedback("dismissed")' in html
    assert "Array.isArray(root._wizardSteps)" in html
    assert "getControlIssueHint" in html
    assert "btnQuickWizard" in html
    assert "LOCAL_FIELD_TIPS" in html
    assert "ASSIST_SHOWN" in html


def test_rich_26_field_guidance_and_contextual_fallback(monkeypatch):
    monkeypatch.setattr(server, "get_api_keys", lambda: [])
    # All 26 discovered form fields have specific fallback guidance (never generic placeholder)
    for fname, label in server.FORM_FIELDS.items():
        guide, source = asyncio.run(server.get_field_guidance(fname, label, error_code="patternMismatch"))
        assert source == "OFFLINE_FALLBACK"
        assert guide["guide"] and not guide["guide"].startswith("Enter valid details for")
        assert guide["example"] != "Standard input"

    pin_guide, _ = asyncio.run(server.get_field_guidance("pincode", "Postal PIN Code", error_code="patternMismatch"))
    assert "6 numeric digits" in pin_guide.get("fixHint", "")

    # Context-rich fallback wizard HTML includes headings, checklist tips, and passes AST validator
    html_out = server.fallback_html(
        wizard_mode=True,
        context={"activeSection": "contact", "activeField": "pincode", "errorFields": ["pincode:patternMismatch"]},
    )
    assert "<h2>" in html_out
    assert "wizard-callout" in html_out
    assert "Postal PIN Code" in html_out
    assert server.validate_html(html_out, wizard_mode=True) is True


def test_probe_only_scoring_preserves_cooldown_until_assist_shown():
    struggle_tel = {
        "idleSeconds": 11, "activeErrorIdle": 10, "validationErrors": 2,
        "revisitRatio": 0.5, "editChurnRate": 0.45, "clickErrorRate": 0.35, "sameControlClicks": 4,
    }
    with TestClient(server.app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            ws.send_json({"type": "SCORE_TELEMETRY", "userId": "u_probe", "sessionId": "s_probe", "probeOnly": True, "telemetry": struggle_tel})
            r1 = ws.receive_json()
            assert r1["type"] == "COGNITIVE_SCORE_RESPONSE"
            assert r1["shouldAssist"] is True
            assert r1["assists_used"] == 0  # probeOnly must NOT burn assist quota

            ws.send_json({"type": "ASSIST_SHOWN", "userId": "u_probe", "sessionId": "s_probe", "taskId": "contact"})
            ack = ws.receive_json()
            assert ack["type"] == "ASSIST_SHOWN_ACK"
            assert ack["assists_used"] == 1

            ws.send_json({"type": "SCORE_TELEMETRY", "userId": "u_probe", "sessionId": "s_probe", "probeOnly": True, "telemetry": struggle_tel})
            r2 = ws.receive_json()
            assert r2["shouldAssist"] is False
            assert "COOLDOWN_ACTIVE" in r2["reason_codes"]


def test_submit_validation_rejects_missing_consent_blank_fields_and_bad_types():
    with TestClient(server.app) as client:
        r1 = client.post("/api/proposals/submit", json={"policyType": "Health Insurance", "sumInsured": "₹10,00,000"})
        assert r1.status_code == 400

        r2 = client.post(
            "/api/proposals/submit",
            json={"policyType": "Health Insurance", "sumInsured": "₹10,00,000", "agree": True, "fullName": "QA User", "email": "", "phone": "", "pincode": "", "idNumber": ""},
        )
        assert r2.status_code == 400

        r3 = client.post(
            "/api/proposals/submit",
            json={"policyType": "Health Insurance", "sumInsured": ["₹50,00,000"], "fullName": "Test", "email": "a@b.com", "pincode": "248001", "agree": True},
        )
        assert r3.status_code == 400

        r4 = client.post(
            "/api/proposals/submit",
            json={"policyType": "Health Insurance", "sumInsured": "₹10,00,000", "fullName": "<script>x</script>", "email": "a@b.com", "pincode": "248001", "agree": True},
        )
        assert r4.status_code == 400

        r5 = client.post(
            "/api/proposals/submit",
            json={
                "policyType": "Health Insurance", "sumInsured": "₹10,00,000", "fullName": "Valid User",
                "email": "valid@example.com", "pincode": "248001", "phone": "abc", "dob": "9999-99-99",
                "idType": "PAN Card", "idNumber": "INVALID", "agree": True,
            },
        )
        assert r5.status_code == 400


def test_chunked_oversized_payload_without_content_length_blocked(monkeypatch):
    monkeypatch.setattr(server.SETTINGS, "max_request_bytes", 1024)
    payload = b'{"trigger":"hesitation","cognitiveScore":80,"domContext":{"pad":"' + (b"A" * 4096) + b'"}}'

    def chunk_gen():
        for i in range(0, len(payload), 512):
            yield payload[i : i + 512]

    with TestClient(server.app) as client:
        res = client.post("/api/adapt", content=chunk_gen())
        assert res.status_code == 413
        assert res.json()["status"] == "error"


def test_ws_binary_frame_and_persistent_rate_limit(monkeypatch):
    monkeypatch.setattr(server.WS_RATE_LIMITER, "max_rpm", 3)
    server.WS_RATE_LIMITER.clear()

    with TestClient(server.app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            ws.send_bytes(b"\x80\x81\xfe\xff")
            err = ws.receive_json()
            assert err["type"] == "ERROR"

            ws.send_json({"type": "PING"})
            assert ws.receive_json() == {"type": "PONG"}
            ws.send_json({"type": "PING"})
            assert ws.receive_json() == {"type": "PONG"}
            ws.send_json({"type": "PING"})
            assert ws.receive_json() == {"type": "PONG"}
            ws.send_json({"type": "PING"})
            assert "rate limit" in ws.receive_json()["message"].lower()

        with client.websocket_connect("/ws/telemetry") as ws2:
            ws2.send_json({"type": "PING"})
            assert "rate limit" in ws2.receive_json()["message"].lower()


def test_sub_type_id_number_guidance_and_ui_qa_fixes(monkeypatch):
    monkeypatch.setattr(server, "get_api_keys", lambda: [])
    pan_guide, _ = asyncio.run(server.get_field_guidance("idNumber", "Document ID Number", sub_type="PAN Card", error_code="patternMismatch"))
    assert pan_guide["example"] == "ABCDE1234F"
    assert "PAN" in pan_guide["fixHint"]

    aadhaar_guide, _ = asyncio.run(server.get_field_guidance("idNumber", "Document ID Number", sub_type="Aadhaar Card", error_code="patternMismatch"))
    assert aadhaar_guide["example"] == "1234 5678 9012"
    assert "12 numeric digits" in aadhaar_guide["fixHint"]

    html_text = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in html_text
    assert "resetMetrics(true)" in html_text
    assert "isConfirmModalOpen()" in html_text
    assert "DEFAULT_OPTIONAL_FIELDS" in html_text
    assert "SECTION_CHECKLIST_TIPS" in html_text
    assert ".consent-row .active-field-copilot" in html_text


def test_sanitize_dom_context_supports_snake_case_float_strings_physio_and_clamps_outliers():
    ctx = {
        "telemetry": {
            "cursor_velocity": "450.7",
            "idle_seconds": "5.8",
            "active_error_idle": 99999,
            "erratic_bursts": 999,
            "validation_errors": "2.0",
            "hr_z_user": 8.5,
            "hrv_z_user": -9.0,
            "edaZ": 2.75,
            "gaze_fixation_z_user": float("nan"),
            "is_valid": True,
        }
    }
    safe = server.sanitize_dom_context(ctx)
    tel = safe["telemetry"]
    assert tel["cursorVelocity"] == 450.7
    assert tel["idleSeconds"] == 5.8
    assert tel["activeErrorIdle"] == 300.0
    assert tel["erraticBursts"] == 20
    assert tel["validationErrors"] == 2
    assert tel["hrZ"] == 5.0
    assert tel["hrvZ"] == -5.0
    assert tel["edaZ"] == 2.75
    assert "gazeFixationZ" not in tel
    assert "is_valid" not in tel


def test_legacy_override_enforces_cooldown_and_caps_over_http_and_ws():
    churn_payload = {
        "userId": "qa_ml_churn_u",
        "sessionId": "qa_ml_churn_s",
        "activeSection": "nominee",
        "telemetry": {
            "validationErrors": 0,
            "idleSeconds": 4,
            "activeErrorIdle": 0,
            "editChurnRate": 0.45,
            "revisitRatio": 0.50,
            "sameControlClicks": 1,
            "interactions": 12,
            "totalClicks": 6,
            "progressRate": 1.2,
            "typingSteadiness": 0.35,
        },
    }
    server.get_trigger_engine().reset_session("qa_ml_churn_u", "qa_ml_churn_s")
    with TestClient(server.app) as client:
        first = client.post("/api/cognitive-score", json=churn_payload).json()
        second = client.post("/api/cognitive-score", json=churn_payload).json()
        stale_idle = client.post(
            "/api/cognitive-score",
            json={
                "userId": "qa_ml_stale_u",
                "sessionId": "qa_ml_stale_s",
                "activeSection": "medical",
                "telemetry": {"validationErrors": 0, "idleSeconds": 5.8, "activeErrorIdle": 5.8, "editChurnRate": 0.10, "cursorVelocity": 450.7},
            },
        ).json()
    assert first["shouldAssist"] is True
    assert first["assists_used"] == 1
    assert first["cooldown_remaining_s"] > 0.0
    assert second["shouldAssist"] is False
    assert "COOLDOWN_ACTIVE" in second["reason_codes"]
    assert stale_idle["shouldAssist"] is False


def test_sequence_ingestion_handles_out_of_order_timestamps_and_physio_only_load():
    engine = ProactiveTriggerEngine()
    engine.reset_session("qa_seq_u", "qa_seq_s")
    seq = [
        TelemetryEvent(user_id="qa_seq_u", session_id="qa_seq_s", timestamp=30.0, task_id="policy", event_type="validation_error", error_flag=1, retry_count=1, idle_ms=4000, dwell_ms=6000, cursor_velocity=400.0),
        TelemetryEvent(user_id="qa_seq_u", session_id="qa_seq_s", timestamp=10.0, task_id="policy", event_type="input", error_flag=0, idle_ms=500, dwell_ms=2000, cursor_velocity=600.0),
        TelemetryEvent(user_id="qa_seq_u", session_id="qa_seq_s", timestamp=20.0, task_id="policy", event_type="input", error_flag=0, idle_ms=500, dwell_ms=2000, cursor_velocity=600.0),
    ]
    for ev in seq:
        engine.ingest_event_and_evaluate(ev, commit_assist=True)
    st = engine.get_session_state("qa_seq_u", "qa_seq_s")
    assert [e.timestamp for e in st.events] == [10.0, 20.0, 30.0]

    engine.reset_session("qa_phys_u", "qa_phys_s")
    for k in range(10):
        calm_res = engine.ingest_event_and_evaluate(
            TelemetryEvent(
                user_id="qa_phys_u", session_id="qa_phys_s", timestamp=float(k * 3.5), task_id="nominee", event_type="input",
                error_flag=0, idle_ms=800.0, dwell_ms=2500.0, cursor_velocity=450.0,
                hr_bpm=70.0 + (0.2 if k % 2 else -0.2), hrv_rmssd=52.0, eda_us=1.8, gaze_fixation_ms=240.0,
            ),
            commit_assist=True,
        )
    for k in range(10, 16):
        spike_res = engine.ingest_event_and_evaluate(
            TelemetryEvent(
                user_id="qa_phys_u", session_id="qa_phys_s", timestamp=float(k * 3.5), task_id="nominee", event_type="input",
                error_flag=0, idle_ms=900.0, dwell_ms=2500.0, cursor_velocity=440.0,
                hr_bpm=135.0, hrv_rmssd=14.0, eda_us=8.5, gaze_fixation_ms=650.0,
            ),
            commit_assist=True,
        )
    assert spike_res["cognitive_load"] > calm_res["cognitive_load"] + 0.15
    assert spike_res["should_assist"] is False
    assert spike_res["issue_probability"] < 0.15


def test_snapshot_monotonicity_and_all_zeros_calm():
    zeros = {k: 0 for k in cognitive.FEATURE_NAMES}
    leg_zero = cognitive.predict_cognitive_load(zeros)
    assert leg_zero["shouldAssist"] is False
    assert leg_zero["state"] == "normal"
    assert leg_zero["probabilities"]["genuine_struggle"] < 0.10

    engine = ProactiveTriggerEngine()
    probs = []
    for ve in range(6):
        feats = engine.build_snapshot_features(
            {"validationErrors": ve, "activeErrorIdle": ve * 3, "idleSeconds": ve * 3, "editChurnRate": 0.1 * ve, "revisitRatio": 0.1 * ve, "clickErrorRate": 0.05 * ve},
            task_id="contact",
        )
        X = np.array([[float("nan") if feats.get(k) is None else float(feats[k]) for k in cognitive.WINDOW_FEATURE_NAMES]], dtype=np.float64)
        p, _, _ = engine._predict_matrix(X)
        probs.append(p)
    assert probs[1] < min(0.45, engine.config.issue_threshold)
    assert all(probs[i] <= probs[i + 1] + 1e-9 for i in range(len(probs) - 1))


def test_production_telemetry_persistence_and_retroactive_feedback_labeling():
    import core

    db_path = server.DATA_DIR / "auragen.db"
    with TestClient(server.app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            ws.send_json({
                "type": "SCORE_TELEMETRY",
                "userId": "anon",
                "sessionId": "sess_clean_1",
                "activeSection": "policy",
                "probeOnly": True,
                "telemetry": {"idleSeconds": 2, "validationErrors": 0, "editChurnRate": 0.02, "secretValue": "Jane Doe"},
            })
            ws_resp = ws.receive_json()
            assert ws_resp["shouldAssist"] is False

        stats_mid = client.get("/health").json()["telemetryStats"]
        assert stats_mid["totalLogged"] >= 1
        assert stats_mid["labeledCount"] == 0

        sub_res = client.post(
            "/api/proposals/submit",
            json={
                "sessionId": "sess_clean_1",
                "policyType": "Health Insurance",
                "sumInsured": "₹10,00,000",
                "fullName": "Jane Clean",
                "email": "jane@example.com",
                "pincode": "248001",
                "agree": True,
            },
        )
        assert sub_res.status_code == 200

        strug_res = client.post(
            "/api/cognitive-score",
            json={
                "userId": "u_real_1",
                "sessionId": "sess_help_1",
                "activeSection": "contact",
                "telemetry": {"validationErrors": 3, "activeErrorIdle": 14, "editChurnRate": 0.5, "revisitRatio": 0.5},
            },
        )
        assert strug_res.status_code == 200
        assert strug_res.json()["shouldAssist"] is True

        fb_res = client.post(
            "/api/assist-feedback",
            json={"userId": "u_real_1", "sessionId": "sess_help_1", "action": "accepted"},
        )
        assert fb_res.status_code == 200
        assert fb_res.json()["labeled_windows"] >= 1

        health_after = client.get("/health").json()["telemetryStats"]
        assert health_after["positives"] >= 1
        assert health_after["negatives"] >= 1

    rows = core.load_labeled_telemetry_windows(db_path)
    assert any(r["session_id"] == "sess_clean_1" and r["outcome_label"] == 0 for r in rows)
    assert any(r["session_id"] == "sess_help_1" and r["outcome_label"] == 1 for r in rows)
    assert all("secretValue" not in r["features"] for r in rows)


def test_explicit_help_request_labels_open_telemetry_windows_positive():
    import core

    with TestClient(server.app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            ws.send_json({
                "type": "SCORE_TELEMETRY",
                "sessionId": "sess_exp_help",
                "activeSection": "kyc",
                "probeOnly": True,
                "telemetry": {"idleSeconds": 4, "validationErrors": 0, "editChurnRate": 0.12},
            })
            ws.receive_json()

            ws.send_json({
                "events": [{"type": "hesitation"}],
                "sessionId": "sess_exp_help",
                "explicitHelp": True,
                "cognitiveScore": 72,
                "domContext": {"activeSection": "kyc"},
            })
            while True:
                msg = ws.receive_json()
                if msg.get("type") == "RENDER_UI":
                    break

    rows = core.load_labeled_telemetry_windows(server.DATA_DIR / "auragen.db")
    matched = [r for r in rows if r["session_id"] == "sess_exp_help"]
    assert len(matched) == 1
    assert matched[0]["outcome_action"] == "explicit_help"
    assert matched[0]["outcome_label"] == 1


def test_load_production_db_windows_and_train_pipeline_blending(tmp_path):
    import core

    prod_db = tmp_path / "prod_test.db"
    engine = ProactiveTriggerEngine()
    for subj_idx in range(4):
        sid = f"sess_mix_{subj_idx}"
        for k in range(3):
            calm_feats = engine.build_snapshot_features({"idleSeconds": 1 + k, "validationErrors": 0, "editChurnRate": 0.02}, task_id="policy")
            core.log_telemetry_snapshot(prod_db, "anon", sid, "policy", calm_feats, 0.02, 0.20, False, ts=1000.0 + subj_idx * 100 + k * 5, min_interval_s=0.0)
            core.record_telemetry_outcome(prod_db, "anon", sid, "clean_progress", now_ts=1000.0 + subj_idx * 100 + k * 5)

            str_feats = engine.build_snapshot_features({"idleSeconds": 12, "activeErrorIdle": 12, "validationErrors": 3, "editChurnRate": 0.45, "revisitRatio": 0.4}, task_id="contact")
            core.log_telemetry_snapshot(prod_db, "anon", sid, "contact", str_feats, 0.92, 0.72, True, ts=2000.0 + subj_idx * 100 + k * 5, min_interval_s=0.0)
            core.record_telemetry_outcome(prod_db, "anon", sid, "accepted", now_ts=2000.0 + subj_idx * 100 + k * 5)

    samples = cognitive.load_production_db_windows(prod_db)
    assert len(samples) == 24
    assert len({s.user_id for s in samples}) == 4
    assert all(s.workload_score is None and s.is_synthetic is False for s in samples)

    meta = cognitive.train_pipeline(tutortrace_dir=None, db_path=prod_db, save=False)
    assert meta["realProductionWindows"] == 24
    assert meta["loggedProductionWindowsAvailable"] == 24
    assert 0.0 < meta["syntheticFraction"] < 1.0
    assert meta["primaryMetrics"]["pr_auc"] >= 0.90


def test_model_info_and_model_page_routes():
    with TestClient(server.app) as client:
        for route in ("/model", "/about-model"):
            res = client.get(route)
            assert res.status_code == 200
            assert "modelPage" in res.text
            assert "btnModelPage" in res.text

        info_res = client.get("/api/model-info")
        assert info_res.status_code == 200
        info = info_res.json()
        assert info["status"] == "ok"
        assert info["primary_model"]["feature_count"] == 22
        assert len(info["covered_situations"]) >= 8
        assert len(info["data_sources"]) >= 3
        assert "issue_threshold" in info["policy_guardrails"]
        assert "totalLogged" in info["live_telemetry"]


def test_outcome_labeling_preserves_calm_history_on_accept_and_dismiss(tmp_path):
    import core

    db = tmp_path / "purity.db"
    engine = ProactiveTriggerEngine()
    calm_f = engine.build_snapshot_features({"idleSeconds": 2, "validationErrors": 0, "editChurnRate": 0.02}, task_id="policy")
    strug_f = engine.build_snapshot_features({"idleSeconds": 12, "activeErrorIdle": 12, "validationErrors": 3, "editChurnRate": 0.45}, task_id="contact")

    core.log_telemetry_snapshot(db, "u1", "s_accept", "policy", calm_f, 0.002, 0.19, False, ts=1000.0, min_interval_s=0.0)
    core.log_telemetry_snapshot(db, "u1", "s_accept", "contact", strug_f, 0.96, 0.72, True, ts=1015.0, min_interval_s=0.0)
    updated = core.record_telemetry_outcome(db, "u1", "s_accept", "accepted", now_ts=1016.0)
    assert updated == 1

    labeled = core.load_labeled_telemetry_windows(db)
    assert len(labeled) == 1
    assert labeled[0]["task_id"] == "contact"
    assert labeled[0]["outcome_label"] == 1

    core.log_telemetry_snapshot(db, "u2", "s_dismiss", "policy", calm_f, 0.005, 0.18, False, ts=2000.0, min_interval_s=0.0)
    core.log_telemetry_snapshot(db, "u2", "s_dismiss", "kyc", strug_f, 0.89, 0.68, True, ts=2015.0, min_interval_s=0.0)
    updated_dis = core.record_telemetry_outcome(db, "u2", "s_dismiss", "dismissed", now_ts=2016.0)
    assert updated_dis == 1

    rows_u2 = [r for r in core.load_labeled_telemetry_windows(db) if r["session_id"] == "s_dismiss"]
    assert len(rows_u2) == 1
    assert rows_u2[0]["task_id"] == "kyc"
    assert rows_u2[0]["outcome_action"] == "dismissed"
    assert rows_u2[0]["outcome_label"] == 0


def test_autofill_burst_and_validation_stall_edge_cases():
    autofill_tel = {
        "cursorVelocity": 620, "erraticBursts": 0, "idleSeconds": 0.5, "activeErrorIdle": 0,
        "clickErrorRate": 0.0, "sameControlClicks": 1, "validationErrors": 0, "rapidSubmitCount": 0,
        "fieldSwitches": 8, "revisitRatio": 0.02, "editChurnRate": 0.02, "completionRatio": 0.75,
        "progressRate": 9.0, "typingSteadiness": 0.96,
    }
    stall_tel = {
        "cursorVelocity": 15, "erraticBursts": 0, "idleSeconds": 14, "activeErrorIdle": 14,
        "clickErrorRate": 0.10, "sameControlClicks": 3, "validationErrors": 2, "rapidSubmitCount": 1,
        "fieldSwitches": 2, "revisitRatio": 0.25, "editChurnRate": 0.25, "completionRatio": 0.35,
        "progressRate": 0.3, "typingSteadiness": 0.40,
    }
    with TestClient(server.app) as client:
        af_res = client.post("/api/cognitive-score", json={"sessionId": "s_af", "activeSection": "personal", "telemetry": autofill_tel})
        assert af_res.status_code == 200
        assert af_res.json()["shouldAssist"] is False
        assert af_res.json()["issue_probability"] < 0.25

        st_res = client.post("/api/cognitive-score", json={"sessionId": "s_stall", "activeSection": "kyc", "telemetry": stall_tel})
        assert st_res.status_code == 200
        assert st_res.json()["shouldAssist"] is True
        assert st_res.json()["state"] == "genuine_struggle"


def test_default_gemini_model_is_valid():
    import core
    settings = core.AppSettings()
    assert settings.gemini_model == "gemini-2.5-flash"


def test_compute_ece_and_nested_policy_cv():
    import numpy as np
    import cognitive

    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    assert cognitive.compute_ece(y_true, y_true) == 0.0
    bad_probs = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.1], dtype=float)
    assert cognitive.compute_ece(y_true, bad_probs) > 0.7

    # Synthetic 4-subject nested policy evaluation check
    samples = []
    probs = []
    loads = []
    ys = []
    groups = []
    regimes = []
    zero_feats = {k: 0.0 for k in cognitive.WINDOW_FEATURE_NAMES}
    for u in range(4):
        uid = f"u{u}"
        for t in range(4):
            is_pos = 1 if t >= 2 else 0
            samples.append(cognitive.WindowSample(
                user_id=uid, session_id=f"s{u}", task_id="kyc", window_end=float(t * 10 + 10),
                features=dict(zero_feats),
                struggle_label=is_pos, workload_score=0.8 if is_pos else 0.15,
                regime="genuine_struggle" if is_pos else "deliberate",
                is_synthetic=True,
            ))
            probs.append(0.92 if is_pos else 0.08)
            loads.append(0.82 if is_pos else 0.15)
            ys.append(is_pos)
            groups.append(uid)
            regimes.append("genuine_struggle" if is_pos else "deliberate")

    nested = cognitive.evaluate_nested_policy_cv(
        samples, np.array(probs), np.array(loads), np.array(ys),
        np.array(groups), np.array(regimes), use_loso=True, max_splits=4,
    )
    assert nested["precision"] == 1.0
    assert nested["f1"] > 0.0
    assert nested["deliberate_fpr"] == 0.0


def test_tutortrace_prospective_loader_has_no_label_leakage(tmp_path):
    import csv
    import cognitive

    csv_path = tmp_path / "deployment_1_windows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "student_id", "window_start", "window_end", "duration_sec",
            "total_events", "num_queries", "num_runs", "num_edits",
            "has_error", "error_count", "avg_idle_sec", "max_idle_sec",
            "pct_seekingHelp", "pct_debugging", "is_help_seeking",
        ])
        writer.writeheader()
        writer.writerow({
            "student_id": "stu_01", "window_start": 0, "window_end": 30, "duration_sec": 30,
            "total_events": 12, "num_queries": 0, "num_runs": 2, "num_edits": 5,
            "has_error": 0, "error_count": 0, "avg_idle_sec": 2.0, "max_idle_sec": 5.0,
            "pct_seekingHelp": 1.0, "pct_debugging": 1.0, "is_help_seeking": 1,
        })
        writer.writerow({
            "student_id": "stu_01", "window_start": 30, "window_end": 60, "duration_sec": 30,
            "total_events": 10, "num_queries": 1, "num_runs": 1, "num_edits": 4,
            "has_error": 0, "error_count": 0, "avg_idle_sec": 3.0, "max_idle_sec": 6.0,
            "pct_seekingHelp": 0.0, "pct_debugging": 0.0, "is_help_seeking": 0,
        })

    rows = cognitive.load_tutortrace_windows(tmp_path, prospective_only=True)
    assert len(rows) >= 1
    # Even with pct_seekingHelp=1.0 and pct_debugging=1.0, has_error=0 and error_count=0 must stay 0.0
    assert rows[0].features["error_rate_10s"] == 0.0
    assert rows[0].features["error_rate_30s"] == 0.0
    assert rows[0].features["error_coupled_idle_s_30s"] == 0.0


def test_adaptation_friction_profile_and_component_spec():
    import adaptation

    delib = adaptation.infer_friction_profile(
        {"mean_dwell_s_30s": 7.5, "error_rate_30s": 0.0, "max_retry_30s": 0.0, "max_idle_s_10s": 7.0},
        issue_probability=0.04, workload_score=0.22, active_section="policy", active_field="tenure",
    )
    assert delib.friction_category == "deliberate_reading"
    assert "not a direct measure of emotional state" in delib.disclaimer.lower()

    val = adaptation.infer_friction_profile(
        {"error_rate_30s": 0.45, "undo_backspace_ratio_30s": 0.38, "error_coupled_idle_s_30s": 5.2, "delta_error_rate": 0.2},
        issue_probability=0.89, workload_score=0.76, active_section="kyc", active_field="idNumber",
    )
    assert val.friction_category == "validation_format_struggle"
    assert val.predicted_difficulty == "high"
    assert val.early_warning_risk > 0.65

    spec = adaptation.build_component_spec("error_correction_workflow", "kyc", ["idType", "idNumber"])
    assert spec.rollback_token.startswith("rb-")
    assert all(c.component_type in adaptation.ALLOWED_COMPONENT_TYPES for c in spec.components)


def test_linucb_bandit_and_rag_closed_loop(tmp_path):
    import adaptation

    db = tmp_path / "adapt_test.db"
    kb = adaptation.AdaptationKnowledgeBase(db)
    bandit = adaptation.LinUCBPolicyEngine(db)

    feats = {"error_rate_30s": 0.40, "error_coupled_idle_s_30s": 6.0, "undo_backspace_ratio_30s": 0.30, "task_revisit_ratio_30s": 0.1}
    prof = adaptation.infer_friction_profile(feats, 0.88, 0.72, "kyc", "idNumber")
    diag = adaptation.deterministic_diagnosis(prof)
    ctx = adaptation.build_context_vector(prof, feats)
    dec = bandit.select_strategy(ctx, prof)
    spec = adaptation.build_component_spec(dec.strategy, "kyc", ["idNumber"], diagnosis=diag)
    ep_id = kb.log_episode("sess1", "kyc", prof, ctx, feats, diag, dec.strategy, spec)

    res_bad = kb.evaluate_and_learn(
        ep_id, bandit, post_errors=0.75, post_idle_s=9.0, post_repeat_clicks=3.0, post_completed=False
    )
    assert res_bad["improved"] is False
    assert res_bad["should_rollback"] is True

    similar = kb.retrieve_similar_cases("kyc", prof.friction_category, prof.affected_component, top_k=2)
    assert len(similar) == 1
    assert similar[0]["episode_id"] == ep_id
    assert kb.stats()["rollbacks_triggered"] == 1


def test_diagnose_and_policy_state_http_endpoints():
    with TestClient(server.app) as client:
        d_res = client.post("/api/diagnose", json={
            "sessionId": "s_diag_test",
            "activeSection": "kyc",
            "activeField": "idNumber",
            "useOllama": False,
            "telemetry": {
                "cursorVelocity": 18, "erraticBursts": 1, "idleSeconds": 10, "activeErrorIdle": 9,
                "clickErrorRate": 0.25, "sameControlClicks": 3, "validationErrors": 3,
                "rapidSubmitCount": 1, "fieldSwitches": 3, "revisitRatio": 0.2,
                "editChurnRate": 0.42, "completionRatio": 0.5, "progressRate": 0.6, "typingSteadiness": 0.4,
            },
        })
        assert d_res.status_code == 200
        body = d_res.json()
        assert body["status"] == "ok"
        assert "episode_id" in body
        assert body["diagnosis"]["likely_cause"]
        assert body["component_spec"]["rollback_token"].startswith("rb-")

        o_res = client.post("/api/adaptation-outcome", json={
            "episode_id": body["episode_id"],
            "post_errors": 0.0,
            "post_idle_s": 1.0,
            "post_repeat_clicks": 0.0,
            "post_completed": True,
            "user_workload_tlx": 28.0,
        })
        assert o_res.status_code == 200
        assert o_res.json()["improved"] is True

        p_res = client.get("/api/policy-state")
        assert p_res.status_code == 200
        assert len(p_res.json()["bandit_arms"]) == 6
        assert p_res.json()["knowledge_base"]["resolved_episodes"] >= 1


def test_hardware_aware_execution_plan_selection():
    import runtime_engine

    hw_cpu = runtime_engine.HardwareProfile(
        cpu_logical=4, total_ram_gb=11.9, free_ram_gb=4.3,
        has_nvidia_gpu=False, gpu_name=None, remote_configured=False, remote_consented=False,
    )
    assert runtime_engine.select_execution_plan(hw_cpu, complexity=0.5, confidence=0.8).mode == "local_lightweight"
    assert runtime_engine.select_execution_plan(hw_cpu, complexity=0.85, confidence=0.55).mode == "local_quality"

    hw_remote_no_consent = runtime_engine.HardwareProfile(
        cpu_logical=4, total_ram_gb=11.9, free_ram_gb=4.3,
        has_nvidia_gpu=False, gpu_name=None, remote_configured=True, remote_consented=False,
    )
    assert runtime_engine.select_execution_plan(hw_remote_no_consent, remote_ollama_url="https://gpu.example", complexity=0.9).mode != "remote_gpu"

    hw_remote_ok = runtime_engine.HardwareProfile(
        cpu_logical=4, total_ram_gb=11.9, free_ram_gb=4.3,
        has_nvidia_gpu=False, gpu_name=None, remote_configured=True, remote_consented=True,
    )
    assert runtime_engine.select_execution_plan(hw_remote_ok, remote_ollama_url="https://gpu.example", complexity=0.9).mode == "remote_gpu"


def test_diagnosis_grounding_validator_and_routing_tiers():
    import adaptation

    prof = adaptation.infer_friction_profile(
        {"error_rate_30s": 0.40, "undo_backspace_ratio_30s": 0.35, "error_coupled_idle_s_30s": 5.0},
        issue_probability=0.88, workload_score=0.72, active_section="kyc", active_field="idNumber",
    )
    generic = adaptation.DiagnosisRecord(
        likely_cause="User seems stuck.",
        responsible_component="form",
        supporting_evidence=["slow"],
        alternative_explanations=["distraction"],
        confidence=0.60,
        recommended_strategy="contextual_guided_input",
        source="ollama",
        model_name="qwen2.5:0.5b",
    )
    fixed, ok = adaptation.validate_diagnosis_grounding(generic, prof)
    assert ok is False
    assert "kyc:idNumber" in fixed.likely_cause

    prefs_bal = adaptation.UserPreferenceProfile(ai_assistance_level="balanced")
    prefs_min = adaptation.UserPreferenceProfile(ai_assistance_level="minimal")
    calm = adaptation.infer_friction_profile({"mean_dwell_s_30s": 2.0}, 0.05, 0.12, "policy", "tenure")
    assert adaptation.route_diagnosis_tier(calm, [], prefs_bal) == "no_intervention"
    assert adaptation.route_diagnosis_tier(prof, [], prefs_min) == "deterministic_logic"
    assert adaptation.route_diagnosis_tier(prof, [{"improved": True, "similarity": 0.85}], prefs_bal) == "rag_retrieval"
    assert adaptation.route_diagnosis_tier(prof, [], prefs_bal, complexity=0.5) == "lightweight_llm"
    low_conf = prof.model_copy(update={"confidence_score": 0.55})
    assert adaptation.route_diagnosis_tier(low_conf, [], prefs_bal, complexity=0.85) == "quality_llm"
    assert adaptation.route_diagnosis_tier(low_conf, [], prefs_bal, excluded_count=2) == "user_clarification"


def test_study_framework_counterbalancing_and_tlx(tmp_path):
    import study

    db = tmp_path / "study.db"
    p1 = study.enroll_participant(db, study.ConsentRequest(participant_code="P001", consent_given=True, is_simulated=False))
    p2 = study.enroll_participant(db, study.ConsentRequest(participant_code="P002", consent_given=True, is_simulated=True))
    assert p1["condition_order"] != p2["condition_order"]

    tlx = study.NasaTlxScores(
        mental_demand=30, physical_demand=10, temporal_demand=20,
        performance=20, effort=25, frustration=15,
    )
    assert tlx.raw_tlx() == 20.0
    study.record_trial(db, study.StudyTrialRecord(
        participant_code="P001", condition="D_personalized_self_healing", scenario_id="kyc_1",
        completion_time_s=42.5, completed=True, validation_errors=1, nasa_tlx=tlx, is_simulated=False,
    ))
    study.record_trial(db, study.StudyTrialRecord(
        participant_code="P002", condition="A_static", scenario_id="kyc_1",
        completion_time_s=88.0, completed=False, validation_errors=4, is_simulated=True,
    ))
    real_only = study.export_anonymized_study_data(db, include_simulated=False)
    assert real_only["real_human_trials_total"] == 1
    assert real_only["simulated_trials_total"] == 1
    assert len(real_only["trials"]) == 1
    assert "participant_code" not in real_only["trials"][0]


def test_sft_exporter_separates_real_from_runtime_data(tmp_path):
    import adaptation
    import importlib.util
    from pathlib import Path

    db = tmp_path / "sft.db"
    kb = adaptation.AdaptationKnowledgeBase(db)
    bandit = adaptation.LinUCBPolicyEngine(db)
    feats = {"error_rate_30s": 0.3, "undo_backspace_ratio_30s": 0.2}
    prof = adaptation.infer_friction_profile(feats, 0.85, 0.70, "kyc", "idNumber")
    diag = adaptation.deterministic_diagnosis(prof)
    ctx = adaptation.build_context_vector(prof, feats)
    spec = adaptation.build_component_spec("error_correction_workflow", "kyc", ["idNumber"], diag)
    ep = kb.log_episode("s1", "kyc", prof, ctx, feats, diag, "error_correction_workflow", spec)
    kb.evaluate_and_learn(ep, bandit, 0.0, 1.0, 0.0, True, outcome_source="closed_loop")

    spec_mod = importlib.util.spec_from_file_location(
        "export_sft_dataset",
        Path(__file__).resolve().parent.parent / "research" / "export_sft_dataset.py",
    )
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    manifest = mod.export_dataset(db_path=db, out_dir=tmp_path / "out", version="test")
    assert manifest["total_records"] == 1
    assert manifest["verified_real_human_records"] == 0
    assert manifest["unverified_or_runtime_records"] == 1
    assert manifest["training_ready_for_gpu_qlora"] is False



