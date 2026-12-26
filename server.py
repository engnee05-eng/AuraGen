import asyncio
import html
import json
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import ValidationError

import adaptation
import cognitive
import runtime_engine
import study
from cognitive import TelemetryEvent, get_trigger_engine
from core import (
    AdaptRequest,
    AssistFeedbackRequest,
    BASE_DIR,
    BoundedTTLCache,
    CircuitBreaker,
    DATA_DIR,
    SlidingWindowRateLimiter,
    async_get_telemetry_stats,
    async_log_telemetry_snapshot,
    async_record_telemetry_outcome,
    async_save_application_to_db,
    check_db_ready,
    configure_logging,
    init_db as _storage_init_db,
    load_settings,
    request_id_var,
    sanitize_prompt_text,
    save_application_to_db as _storage_save_app,
)

SETTINGS = load_settings()
DATA_DIR.mkdir(exist_ok=True)
logger = configure_logging(SETTINGS.log_level)

PRIMARY_MODEL = SETTINGS.gemini_model
OLLAMA_ENABLED = SETTINGS.ollama_enabled
OLLAMA_BASE_URL = SETTINGS.ollama_base_url
OLLAMA_MODEL = SETTINGS.ollama_model
OLLAMA_FALLBACK_MODEL = SETTINGS.ollama_fallback_model
OLLAMA_TIMEOUT = SETTINGS.ollama_timeout
LLM_PROVIDER = SETTINGS.llm_provider

UI_CACHE = BoundedTTLCache(SETTINGS.cache_max_entries, SETTINGS.cache_ttl_seconds)
UI_CACHE_PROVIDER = BoundedTTLCache(SETTINGS.cache_max_entries, SETTINGS.cache_ttl_seconds)
FIELD_GUIDE_CACHE = BoundedTTLCache(SETTINGS.cache_max_entries * 2, SETTINGS.cache_ttl_seconds)
FIELD_GUIDE_SOURCES = BoundedTTLCache(SETTINGS.cache_max_entries * 2, SETTINGS.cache_ttl_seconds)

_OLLAMA_PROBE_CACHE = {"ts": 0.0, "ok": False, "models": []}
_OLLAMA_CB = CircuitBreaker("ollama", failure_threshold=3, recovery_timeout=30.0)
_GEMINI_CB = CircuitBreaker("gemini", failure_threshold=4, recovery_timeout=20.0)
RATE_LIMITER = SlidingWindowRateLimiter(max_requests_per_min=SETTINGS.rate_limit_rpm)
WS_RATE_LIMITER = SlidingWindowRateLimiter(max_requests_per_min=SETTINGS.rate_limit_rpm)
_GENAI_CLIENTS: dict[str, genai.Client] = {}
_HTTP_CLIENT_STATE: dict[str, object] = {"loop": None, "client": None}
_KEY_LOCK: asyncio.Lock | None = None
DATA_LOCK = asyncio.Lock()
key_index = 0


def _get_key_lock() -> asyncio.Lock:
    global _KEY_LOCK
    if _KEY_LOCK is None:
        _KEY_LOCK = asyncio.Lock()
    return _KEY_LOCK


async def _get_http_client() -> httpx.AsyncClient:
    """Return an event-loop-scoped pooled httpx.AsyncClient."""
    loop = asyncio.get_running_loop()
    client = _HTTP_CLIENT_STATE.get("client")
    if client is None or _HTTP_CLIENT_STATE.get("loop") is not loop or getattr(client, "is_closed", False):
        if client is not None and not getattr(client, "is_closed", True):
            try:
                await client.aclose()
            except Exception:
                pass
        client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        _HTTP_CLIENT_STATE["loop"] = loop
        _HTTP_CLIENT_STATE["client"] = client
    return client  # type: ignore[return-value]


async def _close_http_client() -> None:
    client = _HTTP_CLIENT_STATE.get("client")
    if client is not None and not getattr(client, "is_closed", True):
        try:
            await client.aclose()
        except Exception as err:
            logger.warning({"event": "http_client_close_error", "error": str(err)})
    _HTTP_CLIENT_STATE["loop"] = None
    _HTTP_CLIENT_STATE["client"] = None


def load_form_schema(html_text=None):
    """Auto-read title, sections, and field labels from any HTML form (no fixed IDs)."""
    if html_text is None:
        p = BASE_DIR / "index.html"
        if not p.exists():
            return "Web Application", [], {}
        html_text = p.read_text(encoding="utf-8")

    t = (
        re.search(r'<h2[^>]*id="formTitle"[^>]*>(.*?)</h2>', html_text, re.DOTALL)
        or re.search(r"<h[12][^>]*>(.*?)</h[12]>", html_text, re.DOTALL)
        or re.search(r"<title[^>]*>(.*?)</title>", html_text, re.DOTALL)
    )
    title = " ".join(html.unescape(re.sub(r"<[^>]+>", "", t.group(1))).split()) if t else "Web Application"
    f = re.search(r'<form[^>]*id="proposalForm"[^>]*>(.*?)</form>', html_text, re.DOTALL) or re.search(r"<form\b[^>]*>(.*?)</form>", html_text, re.DOTALL)
    body = f.group(1) if f else html_text

    sections = list(dict.fromkeys(re.findall(r'data-section="([^"]+)"', body)))
    labels = {
        fid: " ".join(html.unescape(re.sub(r"<[^>]+>", "", lhtml)).replace("*", "").split())[:80]
        for fid, lhtml in re.findall(r'<label[^>]*for="([^"]+)"[^>]*>(.*?)</label>', body, re.DOTALL)
    }
    fields = {}
    for tag in re.findall(r"<(?:input|select|textarea)\b[^>]*>", body):
        nm = re.search(r'(?:name|data-field|id)="([^"]+)"', tag)
        im = re.search(r'id="([^"]+)"', tag)
        if nm:
            fields[nm.group(1)] = labels.get(im.group(1) if im else nm.group(1), nm.group(1))
    return title, sections, fields


FORM_TITLE, FORM_SECTIONS, FORM_FIELDS = load_form_schema()


# --- 2. GEMINI HELPER (KEY ROTATION + TIMEOUT) ---
def get_api_keys():
    keys = [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()]
    if not keys and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        keys.append((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")).strip())
    return keys


def strip_code_fence(text):
    return re.sub(r"^```(?:html|json)?\s*|\s*```$", "", (text or "").strip())


def parse_json(text):
    return json.loads(strip_code_fence(text))


def _resolve_ollama_model(installed_models):
    """Pick the fine-tuned AuraGen Ollama model if present, else fall back cleanly."""
    if not installed_models:
        return OLLAMA_MODEL
    for candidate in (OLLAMA_MODEL, f"{OLLAMA_MODEL}:latest", OLLAMA_FALLBACK_MODEL):
        if candidate and candidate in installed_models:
            return candidate
    for m in installed_models:
        if m.split(":")[0] == OLLAMA_MODEL.split(":")[0]:
            return m
    return OLLAMA_MODEL


async def is_ollama_available(force=False):
    """Quickly probe local Ollama server (cached for 15s to avoid test/offline overhead)."""
    if not OLLAMA_ENABLED or LLM_PROVIDER in ("gemini", "fallback"):
        return False
    now = time.monotonic()
    if not force and (now - _OLLAMA_PROBE_CACHE["ts"]) < 15.0:
        return _OLLAMA_PROBE_CACHE["ok"]
    try:
        client = await _get_http_client()
        resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=httpx.Timeout(0.4, connect=0.25))
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", []) if isinstance(m, dict)]
            _OLLAMA_PROBE_CACHE.update({"ts": now, "ok": True, "models": models})
            return True
    except Exception as err:
        logger.debug({"event": "ollama_probe_unavailable", "error": str(err)})
    _OLLAMA_PROBE_CACHE.update({"ts": now, "ok": False, "models": []})
    return False


async def ask_ollama(prompt, system=None, json_mode=False, timeout=None):
    """Call local Ollama /api/chat with pooled client, circuit breaker, and transient retry."""
    if not OLLAMA_ENABLED or LLM_PROVIDER in ("gemini", "fallback") or not _OLLAMA_CB.allow_request():
        return None
    messages = []
    model_name = _resolve_ollama_model(_OLLAMA_PROBE_CACHE.get("models", []))
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.12},
    }
    if json_mode:
        payload["format"] = "json"
    req_timeout = timeout or OLLAMA_TIMEOUT
    client = await _get_http_client()
    for attempt in range(2):
        try:
            resp = await client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=httpx.Timeout(req_timeout, connect=0.5),
            )
            if resp.status_code == 200:
                content = (resp.json().get("message") or {}).get("content", "").strip()
                if content:
                    _OLLAMA_CB.record_success()
                    return content
                return None
            if resp.status_code >= 500 and attempt == 0:
                await asyncio.sleep(0.15)
                continue
            logger.warning({"event": "ollama_non_200", "status": resp.status_code, "model": model_name})
            _OLLAMA_CB.record_failure()
            return None
        except Exception as err:
            if attempt == 0:
                await asyncio.sleep(0.15)
                continue
            logger.warning({"event": "ollama_request_failed", "error": str(err), "model": model_name})
            _OLLAMA_CB.record_failure()
            return None
    return None


async def ask_ollama_stream(prompt, system=None, timeout=None, on_chunk=None):
    """Stream tokens from local Ollama /api/chat for low-latency adaptive UI rendering."""
    if not OLLAMA_ENABLED or LLM_PROVIDER in ("gemini", "fallback") or not _OLLAMA_CB.allow_request():
        return None
    messages = []
    model_name = _resolve_ollama_model(_OLLAMA_PROBE_CACHE.get("models", []))
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "keep_alive": "10m",
        "options": {"temperature": 0.12},
    }
    req_timeout = timeout or OLLAMA_TIMEOUT
    chunks = []
    try:
        client = await _get_http_client()
        async with client.stream(
            "POST",
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=httpx.Timeout(req_timeout, connect=0.5),
        ) as resp:
            if resp.status_code != 200:
                logger.warning({"event": "ollama_stream_non_200", "status": resp.status_code})
                _OLLAMA_CB.record_failure()
                return None
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = (data.get("message") or {}).get("content", "")
                if text:
                    chunks.append(text)
                    if on_chunk:
                        await on_chunk(text)
                if data.get("done"):
                    break
        full_text = "".join(chunks).strip()
        if full_text:
            _OLLAMA_CB.record_success()
            return full_text
        return None
    except Exception as err:
        logger.warning({"event": "ollama_stream_failed", "error": str(err), "model": model_name})
        _OLLAMA_CB.record_failure()
        return None


async def _active_provider_order():
    """Determine LLM provider priority based on LLM_PROVIDER and availability."""
    if LLM_PROVIDER == "fallback":
        return []
    if LLM_PROVIDER == "ollama":
        return ["ollama"] if await is_ollama_available() else []
    if LLM_PROVIDER == "gemini":
        return ["gemini"]
    if LLM_PROVIDER == "gemini_first":
        order = ["gemini"]
        if await is_ollama_available():
            order.append("ollama")
        return order
    if await is_ollama_available():
        return ["ollama", "gemini"]
    return ["gemini"]


def _get_genai_client(api_key: str) -> genai.Client:
    client = _GENAI_CLIENTS.get(api_key)
    if client is None:
        client = genai.Client(api_key=api_key)
        _GENAI_CLIENTS[api_key] = client
    return client


async def ask_gemini(prompt, system=None, json_mode=False, timeout=9.0):
    global key_index
    keys = get_api_keys()
    if not keys or not _GEMINI_CB.allow_request():
        return None
    cfg = {"temperature": 0.15}
    if system:
        cfg["system_instruction"] = system
    if json_mode:
        cfg["response_mime_type"] = "application/json"

    for attempt in range(min(len(keys), 3)):
        async with _get_key_lock():
            key = keys[key_index % len(keys)]
            key_index += 1
        try:
            client = _get_genai_client(key)
            res = await asyncio.wait_for(
                client.aio.models.generate_content(model=PRIMARY_MODEL, contents=prompt, config=types.GenerateContentConfig(**cfg)),
                timeout=timeout,
            )
            _GEMINI_CB.record_success()
            return res.text.strip()
        except Exception as err:
            logger.warning({"event": "gemini_request_failed", "attempt": attempt + 1, "error": f"{type(err).__name__}: {err}"})
            _GEMINI_CB.record_failure()
            await asyncio.sleep(0.15 * (2 ** attempt))
    return None


async def ask_gemini_stream(prompt, system=None, timeout=7.5, on_chunk=None):
    """Stream tokens from Gemini cleanly within an interactive latency budget."""
    global key_index
    keys = get_api_keys()
    if not keys or not _GEMINI_CB.allow_request():
        return None
    cfg = {"temperature": 0.15}
    if system:
        cfg["system_instruction"] = system

    for attempt in range(min(len(keys), 3)):
        async with _get_key_lock():
            key = keys[key_index % len(keys)]
            key_index += 1
        chunks = []
        try:
            client = _get_genai_client(key)

            async def _consume():
                stream = await client.aio.models.generate_content_stream(
                    model=PRIMARY_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg),
                )
                async for part in stream:
                    text = getattr(part, "text", None)
                    if text:
                        chunks.append(text)
                        if on_chunk:
                            await on_chunk(text)

            await asyncio.wait_for(_consume(), timeout=timeout)
            full_text = "".join(chunks).strip()
            if full_text:
                _GEMINI_CB.record_success()
                return full_text
        except Exception as err:
            logger.warning({"event": "gemini_stream_failed", "attempt": attempt + 1, "error": f"{type(err).__name__}: {err}"})
            _GEMINI_CB.record_failure()
            continue
    return None


# --- 3. AI ELEMENT / FIELD GUIDANCE (ANY FRONTEND) ---
def safe_token(value, fallback="item"):
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", str(value or ""))[:40]
    return cleaned or fallback


async def warm_field_guides(custom_fields=None, app_title=FORM_TITLE, page_context=""):
    target_fields = custom_fields if custom_fields else FORM_FIELDS
    if not custom_fields and FIELD_GUIDE_CACHE:
        return
    providers = await _active_provider_order()
    has_gemini = bool(get_api_keys())
    use_ollama = "ollama" in providers
    if not target_fields or (not use_ollama and not has_gemini):
        return
    safe_title = sanitize_prompt_text(app_title, max_len=60, fallback="Web Application")
    safe_page = sanitize_prompt_text(page_context, max_len=40, fallback="")
    safe_fields = {
        safe_token(k, "field"): sanitize_prompt_text(v, max_len=80, fallback=str(k)[:40])
        for k, v in list(target_fields.items())[:40]
    }
    prompt = (
        f"Generate short helpful tooltips for '{safe_title}'. "
        'Return JSON mapping each key to {"guide": "max 10 words", "example": "max 5 words"}: '
        + json.dumps(safe_fields, ensure_ascii=False)
    )
    raw, provider = None, None
    for p in providers:
        if p == "ollama":
            raw = await ask_ollama(prompt, json_mode=True, timeout=max(OLLAMA_TIMEOUT, 20.0))
            if raw:
                provider = "OLLAMA"
                break
        elif p == "gemini" and has_gemini:
            raw = await ask_gemini(prompt, json_mode=True, timeout=12.0)
            if raw:
                provider = "GEMINI"
                break
    if not raw:
        return
    try:
        for k, v in parse_json(raw).items():
            if k in safe_fields and isinstance(v, dict) and v.get("guide") and v.get("example"):
                cache_key = f"{safe_page}:{k}" if safe_page else k
                FIELD_GUIDE_CACHE[cache_key] = {"guide": str(v["guide"]).strip()[:120], "example": str(v["example"]).strip()[:80]}
                FIELD_GUIDE_SOURCES[cache_key] = f"{provider}_CACHE"
    except Exception as err:
        logger.warning({"event": "warm_field_guides_parse_failed", "error": str(err)})


DEFAULT_FIELD_FALLBACKS = {
    "policyType": ("Select the insurance coverage category you want quoted.", "Health Insurance"),
    "sumInsured": ("Choose the total annual coverage limit for your policy.", "₹10,00,000"),
    "tenure": ("Pick how many years this coverage remains active.", "3 Years"),
    "startDate": ("Choose your preferred policy effective start date.", "2026-12-15"),
    "frequency": ("Select payment schedule; annual billing saves 8%.", "Annual (Saves 8%)"),
    "fullName": ("Enter your full legal name matching your official KYC ID.", "Dr. Evelyn Reed"),
    "dob": ("Provide your birth date for age-tier underwriting.", "1990-05-15"),
    "gender": ("Select gender as recorded on official documents.", "Female"),
    "maritalStatus": ("Optional marital status for household profiling.", "Single"),
    "nationality": ("Enter your country of citizenship.", "Indian"),
    "tobacco": ("Declare any tobacco/alcohol use accurately.", "No"),
    "occupation": ("Choose your primary employment category.", "Salaried Professional"),
    "income": ("Select your approximate gross annual income bracket.", "₹5L – ₹15L"),
    "employer": ("Optional name of your current employer or business.", "AuraGen Systems Lab"),
    "medical": ("Mention chronic conditions/surgeries or type None.", "None"),
    "email": ("Enter an active email address for your PDF receipt.", "evelyn.reed@example.com"),
    "phone": ("Provide a 10-digit mobile contact number.", "+91 98765 43210"),
    "address": ("Enter house/flat number, building, and street locality.", "742 Evergreen Terrace"),
    "cityState": ("Specify your city and state of residence.", "Dehradun, Uttarakhand"),
    "pincode": ("Enter your 6-digit numeric area postal PIN code.", "248001"),
    "idType": ("Choose the official KYC document to verify identity.", "PAN Card"),
    "idNumber": ("Enter your KYC ID matching the chosen document type.", "ABCDE1234F"),
    "nomineeName": ("Name the beneficiary for policy claim settlement.", "Arthur Reed"),
    "nomineeRelation": ("Select how the nominee is related to you.", "Parent"),
    "prevPolicy": ("Optional old policy number to carry No Claim Bonus.", "POL-98234-OLD"),
    "agree": ("Check this box to confirm all statements are accurate.", "Checked"),
}


_ID_TYPE_GUIDES = {
    "PAN Card": ("Enter your 10-character PAN (5 letters, 4 digits, 1 letter).", "ABCDE1234F"),
    "Aadhaar Card": ("Enter your 12-digit Aadhaar identification number.", "1234 5678 9012"),
    "Passport": ("Enter your valid passport number matching your ID.", "Z1234567"),
}


def diagnose_field_issue(name: str, error_code: str, label: str = "", sub_type: str = "") -> str:
    """Return a concise, actionable fix hint for common field validation issues."""
    err = (error_code or "").strip().lower()
    if not err:
        return ""
    if name == "idNumber":
        if sub_type == "Aadhaar Card":
            return "Aadhaar format is 12 numeric digits (for example: 1234 5678 9012)."
        if sub_type == "Passport":
            return "Passport number must be 6-12 alphanumeric characters (for example: Z1234567)."
        if sub_type == "PAN Card":
            return "PAN format is 5 letters + 4 digits + 1 letter (for example: ABCDE1234F)."
        return "PAN format is 5 letters + 4 digits + 1 letter (ABCDE1234F); Aadhaar is 12 digits."
    specific = {
        "pincode": "Enter exactly 6 numeric digits with no spaces (for example: 248001).",
        "email": "Include an '@' symbol and domain name (for example: name@example.com).",
        "phone": "Provide at least 10 numeric digits (for example: +91 98765 43210).",
        "agree": "Tick the declaration checkbox to confirm your proposal details.",
    }
    if name in specific:
        return specific[name]
    if "valuemissing" in err:
        return f"{label or name} is required before submitting — use the example format below."
    if "pattern" in err or "type" in err or "length" in err:
        return f"Check the format of {label or name} against the example below."
    return ""


async def get_field_guidance(name, label, page_context="", error_code="", sub_type=""):
    safe_name = safe_token(name, "field")
    safe_label = sanitize_prompt_text(label, max_len=80, fallback=safe_name)
    safe_page = sanitize_prompt_text(page_context, max_len=40, fallback="")
    safe_err = sanitize_prompt_text(error_code, max_len=32, fallback="")
    safe_sub = sanitize_prompt_text(sub_type, max_len=32, fallback="")
    fix_hint = diagnose_field_issue(safe_name, safe_err, safe_label, sub_type=safe_sub)


    key_parts = [p for p in (safe_page, safe_name, safe_sub if safe_name == "idNumber" else "") if p]
    cache_key = ":".join(key_parts) if key_parts else safe_name
    if cache_key in FIELD_GUIDE_CACHE:
        res = dict(FIELD_GUIDE_CACHE[cache_key])
        if fix_hint:
            res["fixHint"] = fix_hint
        return res, FIELD_GUIDE_SOURCES.get(cache_key, "GEMINI_CACHE")

    ctx_note = f" on a '{safe_page}' page" if safe_page else ""
    type_note = f" for selected KYC type '{safe_sub}'" if (safe_name == "idNumber" and safe_sub) else ""
    prompt = f'Return JSON {{"guide": "max 10 words tip", "example": "max 5 words"}} for UI element "{safe_label}" ({safe_name}){type_note}{ctx_note}.'
    for p in await _active_provider_order():
        raw = await (ask_ollama(prompt, json_mode=True, timeout=OLLAMA_TIMEOUT) if p == "ollama" else ask_gemini(prompt, json_mode=True, timeout=7.5))
        if raw:
            try:
                d = parse_json(raw)
                g, e = str(d.get("guide", "")).strip()[:120], str(d.get("example", "")).strip()[:80]
                if g and e:
                    FIELD_GUIDE_CACHE[cache_key] = {"guide": g, "example": e}
                    src_prefix = "OLLAMA" if p == "ollama" else "GEMINI"
                    FIELD_GUIDE_SOURCES[cache_key] = f"{src_prefix}_CACHE"
                    out = dict(FIELD_GUIDE_CACHE[cache_key])
                    if fix_hint:
                        out["fixHint"] = fix_hint
                    return out, f"{src_prefix}_LIVE"
            except Exception as err:
                logger.warning({"event": "field_guidance_parse_failed", "provider": p, "error": f"{type(err).__name__}: {err}"})
                continue

    if safe_name == "idNumber" and safe_sub in _ID_TYPE_GUIDES:
        fb_guide, fb_ex = _ID_TYPE_GUIDES[safe_sub]
    else:
        fb_guide, fb_ex = DEFAULT_FIELD_FALLBACKS.get(safe_name, (f"Enter valid details for {safe_label}.", "Standard input"))
    out = {"guide": fb_guide, "example": fb_ex}
    if fix_hint:
        out["fixHint"] = fix_hint
    return out, "OFFLINE_FALLBACK"


# --- 4. UNIVERSAL ADAPTIVE UI & SAFETY VALIDATOR (NO FIXED IDS) ---
def build_wizard_prompt(title=FORM_TITLE, sections=FORM_SECTIONS, form_tag_id="wizardForm", slots=None, actions=None):
    form_tag_id = safe_token(form_tag_id, "wizardForm")
    slots = [safe_token(s, "slot") for s in (slots or ["wizardFields", "wizardProgress", "wizardStatus"])]
    actions = [safe_token(a, "action") for a in (actions or ["previous", "next", "confirm", "restore"])]
    sec_rule = f"from: {', '.join(sections)}" if sections else "or omit data-start-section"
    slots_html = "".join(f'<div id="{s}"></div>' for s in slots)
    btn_classes = {"previous": "btn-ghost", "next": "btn-primary", "confirm": "btn-success", "restore": "btn-ghost"}
    btn_labels = {"previous": "Previous", "next": "Next section", "confirm": "Confirm &amp; Finish", "restore": "Back to Full Form"}
    btns_html = "".join(f'<button type="button" class="{btn_classes.get(a, "btn-ghost")}" data-action="{a}">{btn_labels.get(a, a.title())}</button>' for a in actions)
    return (
        f"You are AuraGen, an adaptive conversational UI generator for '{html.escape(str(title))}'. Output compact raw HTML only (no markdown fences).\n"
        "- Use AuraGen's design system classes: wizard-box, wizard-callout, wizard-checklist, wizard-plan-data, wizard-actions, btn-primary, btn-ghost, btn-success.\n"
        "- Root: <div class=\"wizard-box\">...</div> with a warm conversational <h2>, reassuring short <p> tailored to the user's friction point and activeSection/activeField/errorFields, and <div class=\"wizard-callout\"><strong>...</strong><ul class=\"wizard-checklist\"><li>...</li></ul></div> (2-3 actionable tips, zero PII).\n"
        f'- Include <div class="wizard-plan-data"> with one <span data-step-section="SECTION" data-step-prompt="Friendly 1-sentence conversational prompt for this step" data-step-optional="comma-separated optional field names to collapse if any"></span> per section ({sec_rule}), putting activeSection or error/incomplete sections first.\n'
        f'- One <form id="{form_tag_id}" data-start-section="SECTION"> ({sec_rule}; prefer activeSection if provided) containing {slots_html}, and:\n'
        f'<div class="wizard-actions">{btns_html}</div>\n'
        "- Allowed tags ONLY: div, section, form, p, h2, h3, label, button, span, strong, ul, li.\n"
        "- Never use <input>, <select>, <textarea>, <style>, <script>, comments, inline event handlers, or javascript:/data:/vbscript: URLs."
    )


UNIVERSAL_PROMPT = """You are AuraGen, a universal self-healing UI generator for any website or web app (e-commerce, SaaS, booking, dashboards, or forms).
Output compact raw HTML only (no markdown fences, no explanations).
- Root MUST be <div class="auragen-assist-panel">...</div>.
- Include a tailored <h2>, short reassuring <p>, a <div class="wizard-callout"><strong>...</strong><ul class="wizard-checklist"><li>...</li></ul></div> with 2-3 clear next steps, and optional <div class="wizard-actions"><button type="button" class="btn-primary" data-action="apply">...</button><button type="button" class="btn-ghost" data-action="dismiss">Dismiss</button></div>.
- Allowed tags ONLY: div, section, p, h2, h3, label, button, span, strong, ul, li.
- Allowed attrs ONLY: class, id, type, data-action, data-target. Never use <script>, <style>, <input>, onclick, comments, or javascript:/data: URLs."""


SYSTEM_PROMPT = build_wizard_prompt()


class SafeHTMLCheck(HTMLParser):
    ALLOWED_TAGS = {"div", "section", "form", "p", "h2", "h3", "label", "button", "span", "strong", "ul", "li"}
    ALLOWED_ATTRS = {
        "class", "id", "type", "data-action", "data-start-section", "data-target",
        "data-step-section", "data-step-prompt", "data-step-fields", "data-step-optional",
    }

    def __init__(self, wizard_mode=True, valid_sections=None, form_tag_id="wizardForm", slots=None, actions=None):
        super().__init__(convert_charrefs=True)
        self.wizard_mode = wizard_mode
        self.secs = set(FORM_SECTIONS) if valid_sections is None else valid_sections
        self.form_tag_id = form_tag_id
        self.expected_slots = set(slots) if slots is not None else {"wizardFields", "wizardProgress", "wizardStatus"}
        self.expected_actions = set(actions) if actions is not None else {"previous", "next", "confirm", "restore"}
        self.ok, self.stack, self.root_seen, self.ids, self.slots, self.acts, self.forms = True, [], False, set(), set(), {}, 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag not in self.ALLOWED_TAGS or any(k not in self.ALLOWED_ATTRS for k in a) or (self.root_seen and not self.stack):
            self.ok = False
        if any(bad in v.lower() for v in a.values() for bad in ("javascript:", "data:", "vbscript:")):
            self.ok = False
        step_sec = a.get("data-step-section")
        if step_sec and self.secs and step_sec not in self.secs:
            self.ok = False
        if not self.root_seen:
            self.root_seen = True
            if tag != "div" or a.get("class") not in {"wizard-box", "auragen-assist-panel"}:
                self.ok = False
            elif self.wizard_mode and a.get("class") != "wizard-box":
                self.ok = False
        if a.get("id"):
            if a["id"] in self.ids or (self.wizard_mode and a["id"] in self.expected_slots and "form" not in self.stack):
                self.ok = False
            self.ids.add(a["id"])
            if a["id"] in self.expected_slots:
                self.slots.add(a["id"])
        if self.wizard_mode:
            if tag == "form":
                self.forms += 1
                sec = a.get("data-start-section")
                if a.get("id") != self.form_tag_id or (sec and self.secs and sec not in self.secs):
                    self.ok = False
            if tag == "button":
                act = a.get("data-action")
                if "form" not in self.stack or a.get("type") != "button" or act not in self.expected_actions:
                    self.ok = False
                else:
                    self.acts[act] = self.acts.get(act, 0) + 1
        elif tag == "form":
            self.ok = False
        self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag.lower():
            self.ok = False
        else:
            self.stack.pop()

    def handle_comment(self, data): self.ok = False
    def handle_decl(self, decl): self.ok = False


def validate_html(markup, wizard_mode=True, valid_sections=None, form_tag_id="wizardForm", slots=None, actions=None):
    if not markup or len(markup) > 15000:
        return False
    p = SafeHTMLCheck(wizard_mode=wizard_mode, valid_sections=valid_sections, form_tag_id=form_tag_id, slots=slots, actions=actions)
    try:
        p.feed(markup)
        p.close()
    except Exception:
        return False
    if not (p.ok and p.root_seen and not p.stack):
        return False
    if wizard_mode:
        return p.forms == 1 and p.slots == p.expected_slots and p.acts == {a: 1 for a in p.expected_actions}
    return True


DEFAULT_SECTION_PROMPTS = {
    "policy": "Let's confirm your coverage plan, sum insured, and billing cycle.",
    "personal": "Share your personal details accurately as per official ID.",
    "employment": "Tell us your occupation and income bracket; optional details can be expanded.",
    "contact": "Verify your email, mobile number, and 6-digit PIN code.",
    "kyc": "Finish up with your KYC ID, nominee details, and consent.",
}
DEFAULT_OPTIONAL_BY_SECTION = {
    "personal": "maritalStatus",
    "employment": "employer,medical",
    "kyc": "prevPolicy",
}


SECTION_TITLES = {
    "policy": "Coverage & Policy",
    "personal": "Personal Details",
    "employment": "Employment & Health",
    "contact": "Contact & Address",
    "kyc": "KYC & Declaration",
}
SECTION_TIPS = {
    "policy": [
        "Pick the policy type and coverage limit you want quoted",
        "Annual billing cycle automatically saves 8%",
    ],
    "personal": [
        "Match your Full Legal Name and birth date with official ID",
        "Optional marital status stays collapsed unless expanded",
    ],
    "employment": [
        "Select occupation and annual income bracket first",
        "Type None under pre-existing conditions if none apply",
    ],
    "contact": [
        "Use a valid email with '@' and domain for your PDF summary",
        "Enter a 6-digit numeric Postal PIN Code (e.g., 248001)",
    ],
    "kyc": [
        "Match Document ID Number to your chosen ID Type (e.g., ABCDE1234F)",
        "Tick the declaration checkbox at the end before confirming",
    ],
}


def fallback_html(wizard_mode=True, form_tag_id="wizardForm", slots=None, actions=None, context=None):
    if wizard_mode:
        ctx = context or {}
        form_tag_id = safe_token(form_tag_id, "wizardForm")
        slots = [safe_token(s, "slot") for s in (slots or ["wizardFields", "wizardProgress", "wizardStatus"])]
        actions = [safe_token(a, "action") for a in (actions or ["previous", "next", "confirm", "restore"])]
        btn_classes = {"previous": "btn-ghost", "next": "btn-primary", "confirm": "btn-success", "restore": "btn-ghost"}
        btn_labels = {"previous": "Previous", "next": "Next section", "confirm": "Confirm &amp; Finish", "restore": "Back to Full Form"}
        slots_html = "".join(f'<div id="{s}"></div>' for s in slots)
        btns_html = "".join(f'<button type="button" class="{btn_classes.get(a, "btn-ghost")}" data-action="{a}">{btn_labels.get(a, a.title())}</button>' for a in actions)

        sections = ctx.get("sections") if isinstance(ctx.get("sections"), list) and ctx.get("sections") else FORM_SECTIONS
        active_sec = ctx.get("activeSection") if ctx.get("activeSection") in sections else (sections[0] if sections else "")
        start_attr = f' data-start-section="{html.escape(active_sec)}"' if active_sec else ""
        ordered_secs = ([active_sec] + [s for s in sections if s != active_sec]) if active_sec else list(sections)
        plan_spans = "".join(
            f'<span data-step-section="{html.escape(sec)}"'
            f' data-step-prompt="{html.escape(DEFAULT_SECTION_PROMPTS.get(sec, f"Complete the {sec} section to proceed."))}"'
            + (f' data-step-optional="{DEFAULT_OPTIONAL_BY_SECTION[sec]}"' if sec in DEFAULT_OPTIONAL_BY_SECTION else "")
            + "></span>"
            for sec in ordered_secs
        )
        plan_html = f'<div class="wizard-plan-data">{plan_spans}</div>' if plan_spans else ""

        sec_title = SECTION_TITLES.get(active_sec, active_sec.title() if active_sec else "Current Step")
        raw_errs = ctx.get("errorFields") if isinstance(ctx.get("errorFields"), list) else []
        err_names = [FORM_FIELDS.get(e.split(":")[0], e.split(":")[0]) for e in raw_errs[:3]]
        active_field_name = str(ctx.get("activeField") or "").strip()
        active_field_label = str(ctx.get("activeFieldLabel") or FORM_FIELDS.get(active_field_name, "")).strip()
        if err_names:
            h2_text = f"Let's check {html.escape(err_names[0])} in {html.escape(sec_title)}"
            p_text = f"We focused on {html.escape(', '.join(err_names))} so you can resolve formatting cleanly without losing entered data."
        elif active_field_label:
            h2_text = f"Guided help for {html.escape(active_field_label)}"
            p_text = f"Focusing on {html.escape(sec_title)} first with optional inputs neatly tucked away."
        else:
            h2_text = f"Step-by-step guide: {html.escape(sec_title)}"
            p_text = "Complete one focused section at a time. All entries stay private in your browser."

        tips = list(SECTION_TIPS.get(active_sec, ["Fill required fields marked * first", "Check Field Assistance for live examples"]))
        if active_field_name in DEFAULT_FIELD_FALLBACKS:
            fb_g, fb_ex = DEFAULT_FIELD_FALLBACKS[active_field_name]
            tips.insert(0, f"{html.escape(active_field_label or active_field_name)}: {html.escape(fb_g)} (e.g. {html.escape(fb_ex)})")
        tips_li = "".join(f"<li>{tip if tip.startswith('<') else tip}</li>" for tip in tips[:3])
        callout_html = f'<div class="wizard-callout"><strong>Quick {html.escape(sec_title)} Tips</strong><ul class="wizard-checklist">{tips_li}</ul></div>'
        return f'<div class="wizard-box"><h2>{h2_text}</h2><p>{p_text}</p>{callout_html}{plan_html}<form id="{form_tag_id}"{start_attr}>{slots_html}<div class="wizard-actions">{btns_html}</div></form></div>'
    return '<div class="auragen-assist-panel"><h2>Need a hand?</h2><p>Here is a quick summary of what you can do next.</p><div class="wizard-callout"><strong>Quick Steps</strong><ul class="wizard-checklist"><li>Review the highlighted section</li><li>Use search or filters to jump directly</li></ul></div><div class="wizard-actions"><button type="button" class="btn-ghost" data-action="dismiss">Dismiss</button></div></div>'


CACHE_VOLATILE_KEYS = {"telemetry", "completedFieldCount", "totalFieldCount", "activeFieldLabel"}


async def generate_adaptive_ui(trigger, score, context, on_chunk=None):
    wizard_mode = context.get("mode") == "wizard" or bool(context.get("formId"))
    form_tag_id = safe_token(context.get("wizardFormId"), "wizardForm")
    slots = list(dict.fromkeys(safe_token(s, "slot") for s in context["slots"][:8])) if isinstance(context.get("slots"), list) and context["slots"] else None
    actions = list(dict.fromkeys(safe_token(a, "action") for a in context["actions"][:8])) if isinstance(context.get("actions"), list) and context["actions"] else None
    sections = context.get("sections") if isinstance(context.get("sections"), list) else FORM_SECTIONS

    # Cache by structural layout context (ignore volatile numeric counters so repeat/warmed triggers hit cache in <5ms)
    cache_ctx = {k: v for k, v in context.items() if k not in CACHE_VOLATILE_KEYS}
    key = f"{int(wizard_mode)}|{trigger}|{json.dumps(cache_ctx, sort_keys=True)}"
    if key in UI_CACHE:
        return UI_CACHE[key], "CACHE_HIT"

    sec_cache_key = None
    if context.get("activeSection"):
        sec_ctx = {
            "formId": context.get("formId"),
            "activeSection": context.get("activeSection"),
            "activeField": "",
            "incompleteSections": sections,
        }
        sec_cache_key = f"{int(wizard_mode)}|{trigger}|{json.dumps({k: v for k, v in sec_ctx.items() if v is not None}, sort_keys=True)}"

    sys_prompt = build_wizard_prompt(context.get("title", FORM_TITLE), sections, form_tag_id, slots, actions) if wizard_mode else UNIVERSAL_PROMPT
    user_prompt = f"Trigger: {trigger} (Cognitive Load Score {score}/100). Non-PII DOM Context: {json.dumps(context, ensure_ascii=False)}"
    for p in await _active_provider_order():
        if p == "ollama":
            raw = await (ask_ollama_stream(user_prompt, system=sys_prompt, timeout=OLLAMA_TIMEOUT, on_chunk=on_chunk) if on_chunk else ask_ollama(user_prompt, system=sys_prompt, timeout=OLLAMA_TIMEOUT))
            src_label = "OLLAMA_STREAM"
        else:
            raw = await (ask_gemini_stream(user_prompt, system=sys_prompt, timeout=7.5, on_chunk=on_chunk) if on_chunk else ask_gemini(user_prompt, system=sys_prompt, timeout=9.0))
            src_label = "GEMINI_STREAM"
        if raw:
            markup = strip_code_fence(raw)
            if validate_html(markup, wizard_mode=wizard_mode, valid_sections=set(sections), form_tag_id=form_tag_id, slots=slots, actions=actions):
                UI_CACHE[key] = markup
                UI_CACHE_PROVIDER[key] = p
                return markup, src_label
    if sec_cache_key and sec_cache_key in UI_CACHE:
        return UI_CACHE[sec_cache_key], "CACHE_HIT"
    return fallback_html(wizard_mode, form_tag_id, slots, actions, context=context), "SERVER_SAFE_FALLBACK"


async def warm_ui_cache():
    """Pre-warm adaptive wizard shells for all sections and primary friction triggers so redesigns resolve under 2 seconds."""
    if not FORM_SECTIONS:
        return
    ollama_ready = await is_ollama_available()
    if not get_api_keys() and not ollama_ready:
        return
    sem = asyncio.Semaphore(1 if ollama_ready and LLM_PROVIDER in ("auto", "ollama", "ollama_first") else 3)

    async def _warm_one(sec, trig, score):
        async with sem:
            ctx = {
                "formId": "insurance-proposal-v1",
                "activeSection": sec,
                "activeField": "",
                "incompleteSections": FORM_SECTIONS,
            }
            try:
                await generate_adaptive_ui(trig, score, ctx)
            except Exception:
                pass

    tasks = [
        _warm_one(sec, trig, score)
        for sec in FORM_SECTIONS
        for trig, score in (("hesitation", 72), ("rage_click", 85), ("erratic_cursor", 80), ("rapid_submit", 90))
    ]
    await asyncio.gather(*tasks)


generate_wizard_html = generate_adaptive_ui


# --- 5. LOCAL UNDERWRITING & SQLITE STORAGE (ZERO USER DATA SENT TO AI) ---
def init_db():
    """Ensure the SQLite database, applications table, and adaptation tables exist."""
    _storage_init_db(DATA_DIR / "auragen.db")
    adaptation.init_adaptation_tables(DATA_DIR / "auragen.db")


def save_application_to_db(record):
    """Save a submitted application record into the SQLite database."""
    _storage_save_app(DATA_DIR / "auragen.db", record)


def sanitize_dom_context(ctx):
    """Keep only structural UI metadata and non-PII completion/telemetry metrics (zero user-entered values)."""
    if not isinstance(ctx, dict):
        return {}
    telemetry = ctx.get("telemetry")
    safe_telemetry = None
    if isinstance(telemetry, dict):
        safe_telemetry = {}

        def _parse_finite(raw_val):
            if isinstance(raw_val, bool) or raw_val is None:
                return None
            try:
                num = float(raw_val)
            except (ValueError, TypeError):
                return None
            return num if math.isfinite(num) else None

        for camel, snake, hi in (
            ("erraticBursts", "erratic_bursts", 20),
            ("interactions", "interactions", 500),
            ("totalClicks", "total_clicks", 500),
            ("clickErrors", "click_errors", 200),
            ("sameControlClicks", "same_control_clicks", 30),
            ("validationErrors", "validation_errors", 30),
            ("rapidSubmitCount", "rapid_submit_count", 20),
            ("fieldSwitches", "field_switches", 100),
        ):
            raw_val = telemetry.get(camel)
            if raw_val is None:
                raw_val = telemetry.get(snake)
            num = _parse_finite(raw_val)
            if num is not None:
                safe_telemetry[camel] = int(round(max(0.0, min(float(hi), num))))

        for camel, snake, hi in (
            ("cursorVelocity", "cursor_velocity", 4000.0),
            ("idleSeconds", "idle_seconds", 300.0),
            ("activeErrorIdle", "active_error_idle", 300.0),
            ("clickErrorRate", "click_error_rate", 1.0),
            ("revisitRatio", "revisit_ratio", 1.0),
            ("editChurnRate", "edit_churn_rate", 1.0),
            ("completionRatio", "completion_ratio", 1.0),
            ("typingSteadiness", "typing_steadiness", 1.0),
            ("progressRate", "progress_rate", 30.0),
        ):
            raw_val = telemetry.get(camel)
            if raw_val is None:
                raw_val = telemetry.get(snake)
            num = _parse_finite(raw_val)
            if num is not None:
                safe_telemetry[camel] = round(max(0.0, min(hi, num)), 3)

        for camel, snake in (
            ("cursorVelZ", "cursor_vel_z_user"),
            ("hrZ", "hr_z_user"),
            ("hrvZ", "hrv_z_user"),
            ("edaZ", "eda_z_user"),
            ("gazeFixationZ", "gaze_fixation_z_user"),
        ):
            raw_val = telemetry.get(camel)
            if raw_val is None:
                raw_val = telemetry.get(snake)
            num = _parse_finite(raw_val)
            if num is not None:
                safe_telemetry[camel] = round(max(-5.0, min(5.0, num)), 4)
    raw_errors = ctx.get("errorFields")
    safe_errors = None
    if isinstance(raw_errors, list):
        cleaned = [re.sub(r"[^A-Za-z0-9_:-]", "", str(s))[:50] for s in raw_errors[:10]]
        safe_errors = [s for s in cleaned if s] or None
    return {
        k: v for k, v in {
            "formId": str(ctx.get("formId", ""))[:40] or None,
            "wizardFormId": str(ctx.get("wizardFormId", ""))[:40] or None,
            "mode": str(ctx.get("mode", ""))[:20] or None,
            "pageType": str(ctx.get("pageType", ""))[:40] or None,
            "title": str(ctx.get("title", ""))[:60] or None,
            "activeSection": str(ctx.get("activeSection", ""))[:40] or None,
            "activeField": str(ctx.get("activeField", ""))[:60] or None,
            "activeFieldLabel": str(ctx.get("activeFieldLabel", ""))[:80] or None,
            "completedFieldCount": int(ctx["completedFieldCount"]) if isinstance(ctx.get("completedFieldCount"), int) else None,
            "totalFieldCount": int(ctx["totalFieldCount"]) if isinstance(ctx.get("totalFieldCount"), int) else None,
            "missingFields": [str(s)[:40] for s in ctx["missingFields"][:10]] if isinstance(ctx.get("missingFields"), list) else None,
            "errorFields": safe_errors,
            "sections": [str(s)[:30] for s in ctx["sections"][:8]] if isinstance(ctx.get("sections"), list) else None,
            "slots": [str(s)[:30] for s in ctx["slots"][:8]] if isinstance(ctx.get("slots"), list) else None,
            "actions": [str(s)[:20] for s in ctx["actions"][:8]] if isinstance(ctx.get("actions"), list) else None,
            "incompleteSections": [str(s)[:30] for s in ctx["incompleteSections"][:8]] if isinstance(ctx.get("incompleteSections"), list) else None,
            "telemetry": safe_telemetry,
        }.items() if v is not None
    }


def calculate_local_quote(data, sum_str, freq):
    """Deterministically calculate INR quote amounts and default risk tier."""
    s_up = sum_str.upper()
    amt = (
        5_000_000 if ("50,00,000" in s_up or "50L" in s_up)
        else 2_500_000 if ("25,00,000" in s_up or "25L" in s_up)
        else 500_000 if ("5,00,000" in s_up or "5L" in s_up)
        else 1_000_000
    )
    base = amt * 0.0085
    tob = base * 0.20 if any(w in str(data.get("tobacco", "")).lower() for w in ("regular", "occasional", "yes")) else 0.0
    med_val = str(data.get("medical", "")).strip().lower()
    med = base * 0.15 if med_val not in ("", "none", "no", "n/a", "nil") else 0.0
    disc = base * 0.08 if "annual" in freq.lower() else 0.0
    net = max(1800.0, base + tob + med - disc)
    gst = round(net * 0.18, 2)
    return {
        "riskTier": "Standard Risk" if tob == 0 and med == 0 else "Rated Risk",
        "basePremium": round(base, 2),
        "discount": round(disc, 2),
        "gst18": gst,
        "totalPayable": round(net + gst, 2),
    }


async def assess_proposal_with_llm(data):
    """Evaluate proposals 100% locally so zero user data is ever sent to AI."""
    if "sumInsured" not in data and "policyType" not in data:
        return "", {
            "status": "REVIEWED",
            "riskTier": "Standard",
            "underwritingNote": "Submission verified locally with zero data sent to AI.",
            "assessedBy": "LOCAL_ENGINE",
        }

    sum_str = str(data.get("sumInsured") or "₹10,00,000")
    freq = str(data.get("frequency") or "Annual")
    quote = calculate_local_quote(data, sum_str, freq)
    note = (
        "Standard risk terms applied locally with zero data sent to AI."
        if quote["riskTier"] == "Standard Risk"
        else "Rated risk loading applied locally based on declared lifestyle or medical history; zero data sent to AI."
    )
    return sum_str, {
        **quote,
        "status": "APPROVED_PRELIMINARY",
        "underwritingNote": note,
        "assessedBy": "LOCAL_ENGINE",
    }


# --- 6. FASTAPI APP, CORS, SECURITY HEADERS, LIFESPAN & ROUTES ---
_BACKGROUND_TASKS: set[asyncio.Task] = set()


def _track_bg_task(coro):
    task = asyncio.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    get_trigger_engine()
    if "*" in SETTINGS.cors_origins:
        logger.warning({"event": "cors_wildcard_active"})
    # Skip background warmup floods when routing to local CPU Ollama
    # (single-threaded FIFO queue starves live /api/diagnose requests).
    if LLM_PROVIDER in ("ollama", "ollama_first") or (OLLAMA_ENABLED and not get_api_keys()):
        _track_bg_task(adaptation.preload_ollama_model(OLLAMA_BASE_URL, model="qwen2.5:0.5b", keep_alive="15m"))
    else:
        _track_bg_task(warm_field_guides())
        _track_bg_task(warm_ui_cache())
        if OLLAMA_ENABLED:
            _track_bg_task(adaptation.preload_ollama_model(OLLAMA_BASE_URL, model="qwen2.5:0.5b", keep_alive="15m"))
    logger.info({"event": "startup", "fields_discovered": len(FORM_FIELDS)})
    try:
        yield
    finally:
        for task in list(_BACKGROUND_TASKS):
            task.cancel()
        if _BACKGROUND_TASKS:
            await asyncio.gather(*_BACKGROUND_TASKS, return_exceptions=True)
        await _close_http_client()
        logger.info({"event": "shutdown_clean"})


app = FastAPI(title="AuraGen — Universal Adaptive UI Engine", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=SETTINGS.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def _validation_exc_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        {"status": "error", "message": "Invalid request payload", "details": exc.errors(), "req_id": request_id_var.get("-")},
        status_code=422,
    )


@app.exception_handler(HTTPException)
async def _http_exc_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        {"status": "error", "message": str(exc.detail), "req_id": request_id_var.get("-")},
        status_code=exc.status_code,
    )


@app.exception_handler(Exception)
async def _unhandled_exc_handler(request: Request, exc: Exception):
    logger.error({"event": "unhandled_exception", "path": request.url.path, "error": str(exc)}, exc_info=True)
    return JSONResponse(
        {"status": "error", "message": "Internal server error", "req_id": request_id_var.get("-")},
        status_code=500,
    )


@app.middleware("http")
async def security_and_request_id_middleware(request: Request, call_next):
    req_id = sanitize_prompt_text(request.headers.get("X-Request-ID"), max_len=32) or uuid.uuid4().hex[:12]
    token = request_id_var.set(req_id)
    t0 = time.perf_counter()
    try:
        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > SETTINGS.max_request_bytes:
                    return JSONResponse(
                        {"status": "error", "message": "Request payload too large", "req_id": req_id},
                        status_code=413,
                    )
            except ValueError:
                return JSONResponse({"status": "error", "message": "Invalid Content-Length header", "req_id": req_id}, status_code=400)
        elif request.method in ("POST", "PUT", "PATCH"):
            total_bytes = 0
            chunks: list[bytes] = []
            async for chunk in request.stream():
                total_bytes += len(chunk)
                if total_bytes > SETTINGS.max_request_bytes:
                    return JSONResponse(
                        {"status": "error", "message": "Request payload too large", "req_id": req_id},
                        status_code=413,
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)

        if request.url.path not in ("/health", "/ready", "/"):
            client_ip = request.client.host if request.client else "unknown"
            allowed, retry_after = RATE_LIMITER.allow(client_ip)
            if not allowed:
                return JSONResponse(
                    {"status": "error", "message": "Rate limit exceeded", "retryAfter": retry_after, "req_id": req_id},
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; connect-src 'self' ws: wss:; frame-ancestors 'none'; base-uri 'self'"
        )
        logger.info({
            "event": "http_request",
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        return response
    finally:
        request_id_var.reset(token)


@app.get("/")
async def serve_frontend():
    index_file = BASE_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"status": "ok", "service": "AuraGen Universal Adaptive UI Engine", "ws": "/ws/telemetry", "adapt": "/api/adapt"}


@app.get("/model")
@app.get("/about-model")
async def serve_model_page():
    index_file = BASE_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"status": "ok", "page": "about-model", "info": "/api/model-info"}


@app.get("/api/model-info")
async def model_info_endpoint():
    """Return verified ML model metadata, situation coverage, dataset sources, and live DB telemetry stats."""
    ollama_ready = await is_ollama_available()
    active_model = _resolve_ollama_model(_OLLAMA_PROBE_CACHE.get("models", [])) if ollama_ready else PRIMARY_MODEL
    active_backend = (
        "ollama"
        if (ollama_ready and LLM_PROVIDER in ("auto", "ollama", "ollama_first"))
        else ("gemini" if get_api_keys() and LLM_PROVIDER != "fallback" else ("ollama" if ollama_ready else "offline_fallback"))
    )
    engine = get_trigger_engine()
    engine_meta = (engine._bundle or {}).get("metadata") or {}
    snap_bundle = cognitive.load_cognitive_model()
    snap_meta = (snap_bundle or {}).get("metadata") or {}
    telemetry_stats = await async_get_telemetry_stats(DATA_DIR / "auragen.db")

    tt_dir = getattr(cognitive, "DEFAULT_TUTORTRACE_DIR", DATA_DIR / "public" / "tutortrace" / "window_level")
    public_csv_present = any((DATA_DIR / name).exists() for name in ("universe_windows.csv", "clare_windows.csv", "public_workload.csv"))
    return {
        "status": "ok",
        "primary_model": {
            "version": engine_meta.get("version", "2.3.0"),
            "trained_at": engine_meta.get("trainedAt"),
            "model_type": engine_meta.get("selectedModel") or "heuristic_fallback",
            "workload_model": engine_meta.get("workloadModel") or "HistGradientBoostingRegressor",
            "native_nan_routing": bool(engine_meta.get("nativeNanRouting", True)),
            "categorical_features": engine_meta.get("categoricalFeatures", [0]),
            "feature_names": engine_meta.get("featureNames") or cognitive.WINDOW_FEATURE_NAMES,
            "feature_count": len(engine_meta.get("featureNames") or cognitive.WINDOW_FEATURE_NAMES),
            "window_count": int(engine_meta.get("windowCount") or 0),
            "subject_count": int(engine_meta.get("subjectCount") or 0),
            "synthetic_fraction": engine_meta.get("syntheticFraction"),
            "real_tutortrace_windows": int(engine_meta.get("realTutorTraceWindows") or 0),
            "tutortrace_benchmarked_windows": int(engine_meta.get("tutortraceBenchmarkedWindows") or 0),
            "tutortrace_real_metrics": engine_meta.get("tutortraceRealMetrics") or {},
            "real_production_windows": int(engine_meta.get("realProductionWindows") or 0),
            "logged_production_windows_available": int(engine_meta.get("loggedProductionWindowsAvailable") or 0),
            "thresholds": engine_meta.get("thresholds") or {},
            "deployed_policy_metrics": engine_meta.get("deployedPolicyMetrics") or {},
            "primary_metrics": engine_meta.get("primaryMetrics") or {},
            "workload_metrics": engine_meta.get("workloadMetrics") or {},
            "baseline_metrics": engine_meta.get("baselineMetrics") or {},
        },
        "snapshot_fallback_model": {
            "model_type": snap_meta.get("modelType") or "HistGradientBoosting (Calibrated Sigmoid)",
            "assist_threshold": snap_meta.get("assistThreshold", 0.65),
            "dataset_samples": int(snap_meta.get("datasetSamples") or 0),
            "metrics": snap_meta.get("metrics") or {},
        },
        "policy_guardrails": {
            "issue_threshold": engine.config.issue_threshold,
            "load_threshold": engine.config.load_threshold,
            "cooldown_seconds": engine.config.cooldown_seconds,
            "min_sustained_windows": engine.config.min_sustained_windows,
            "high_conf_bypass": engine.config.high_confidence_bypass,
            "max_assists_per_task": engine.config.max_assists_per_task,
            "max_assists_per_session": engine.config.max_assists_per_session,
            "dismissal_backoff_base_s": engine.config.dismissal_backoff_base_s,
        },
        "live_telemetry": telemetry_stats,
        "llm_adaptation": {
            "active_backend": active_backend,
            "model": active_model,
            "ollama_enabled": OLLAMA_ENABLED,
            "ollama_available": ollama_ready,
            "ollama_model": OLLAMA_MODEL,
        },
        "data_sources": [
            {
                "name": "Production SQLite Telemetry Loop (data/auragen.db)",
                "type": "real_user_feedback",
                "active": bool(int(engine_meta.get("realProductionWindows") or 0) > 0),
                "windows_logged_now": telemetry_stats["totalLogged"],
                "labeled_ready_now": telemetry_stats["labeledCount"],
                "note": "Automatically stores non-PII interaction features + outcome labels (accepted, dismissed, explicit_help, clean_progress).",
            },
            {
                "name": "Simulated Behavioral & Multimodal Sequences",
                "type": "synthetic_bootstrap",
                "active": True,
                "windows_trained": int(engine_meta.get("windowCount") or 0),
                "subjects": int(engine_meta.get("subjectCount") or 0),
                "note": "Covers deliberate reading/fast navigation, autofill bursts, single-typo self-correction, error hesitation, silent edit churn, and missing wearable NaN sessions.",
            },
            {
                "name": "TutorTrace Cross-Domain Human Benchmark",
                "type": "public_dataset_loader",
                "active": bool(int(engine_meta.get("tutortraceBenchmarkedWindows") or engine_meta.get("realTutorTraceWindows") or 0) > 0),
                "path_present": Path(tt_dir).exists(),
                "note": "Parser & GroupKFold evaluator ready in cognitive.py; reads real deployment_*_windows.csv from data/public/tutortrace/window_level/.",
            },
            {
                "name": "UNIVERSE / CLARE / Wearable Workload CSVs (Loader Supported)",
                "type": "public_dataset_loader",
                "active": public_csv_present,
                "path_present": public_csv_present,
                "note": "Compatible via cognitive.py --csv <path> with GroupKFold subject isolation and native NaN wearable routing.",
            },
        ],
        "covered_situations": [
            {"situation": "Steady Calm Form Entry", "expected": "No Assist (Normal)", "signal": "Low error rate, smooth progression, steady clicks"},
            {"situation": "Autofill / Quick Paste Burst", "expected": "No Assist (Normal)", "signal": "Rapid multi-field updates with zero validation errors or churn"},
            {"situation": "Transient Single Typo Recovery", "expected": "No Assist (Normal)", "signal": "Single brief format error resolved within ~3s without repeat retries"},
            {"situation": "Careful Reader / Extended Pause", "expected": "No Assist (Deliberate)", "signal": "6-24s pause with 0 errors and 0 edit churn stays uninterrupted"},
            {"situation": "Fast Navigator / Playful Cursor", "expected": "No Assist (Deliberate)", "signal": "High cursor speed or quick cursor sweeps with 0 validation failures"},
            {"situation": "High Physiological Arousal Only", "expected": "No Assist (Normal)", "signal": "Elevated HR/EDA/gaze z-scores without any task friction are suppressed"},
            {"situation": "Validation Error + Active Freeze", "expected": "Proactive Guided Steps", "signal": "Unfixed validation errors paired with error-coupled pause >= 8s or keyboard stall"},
            {"situation": "Silent Edit Churn & Section Backtracking", "expected": "Proactive Guided Steps", "signal": "Repeated undo/backspace edits and section jumping even before clicking Submit"},
            {"situation": "Repeated Submit / Target Frustration", "expected": "Proactive Guided Steps", "signal": "Repeated failed submits, misclicks, or same-control clicks with cooldown protection"},
            {"situation": "Sensor-Absent Browser Sessions", "expected": "Native NaN Routing", "signal": "Missing HRV/EDA/gaze stay true NaN rather than distorting behavioral predictions with zeros"},
        ],
    }


@app.get("/health")
async def health():
    ollama_ready = await is_ollama_available()
    active_model = _resolve_ollama_model(_OLLAMA_PROBE_CACHE.get("models", [])) if ollama_ready else PRIMARY_MODEL
    active_backend = (
        "ollama"
        if (ollama_ready and LLM_PROVIDER in ("auto", "ollama", "ollama_first"))
        else ("gemini" if get_api_keys() and LLM_PROVIDER != "fallback" else ("ollama" if ollama_ready else "offline_fallback"))
    )
    engine = get_trigger_engine()
    engine_bundle = engine._bundle or {}
    engine_meta = engine_bundle.get("metadata") or {}
    bundle = cognitive.load_cognitive_model()
    cog_meta = bundle["metadata"] if bundle else {}
    telemetry_stats = await async_get_telemetry_stats(DATA_DIR / "auragen.db")
    return {
        "status": "ok",
        "platform": "AuraGen Enterprise",
        "llm_provider": LLM_PROVIDER,
        "active_backend": active_backend,
        "ollama_enabled": OLLAMA_ENABLED,
        "ollama_available": ollama_ready,
        "ollama_model": OLLAMA_MODEL,
        "ollama_url": OLLAMA_BASE_URL,
        "keys_loaded": len(get_api_keys()),
        "sections_discovered": FORM_SECTIONS,
        "fields_discovered": len(FORM_FIELDS),
        "guides_cached": len(FIELD_GUIDE_CACHE),
        "ui_cached": len(UI_CACHE),
        "model": active_model,
        "cognitive_model": {
            "modelType": engine_meta.get("selectedModel") or cog_meta.get("modelType", "heuristic_fallback"),
            "assistThreshold": (engine_meta.get("thresholds") or {}).get("issue_threshold", cog_meta.get("assistThreshold", 0.6)),
            "deliberateFalsePositiveRate": (engine_meta.get("thresholds") or {}).get("deliberate_fpr", cog_meta.get("metrics", {}).get("deliberateFalsePositiveRate")),
            "realProductionWindows": engine_meta.get("realProductionWindows", 0),
        },
        "telemetryStats": telemetry_stats,
    }


@app.get("/ready")
async def readiness():
    """Readiness probe verifying SQLite database, form schema, and trigger model."""
    db_ok = False
    try:
        db_ok = check_db_ready(DATA_DIR / "auragen.db")
    except Exception as err:
        logger.error({"event": "readiness_db_error", "error": str(err)})
    engine = get_trigger_engine()
    ready = db_ok and bool(FORM_FIELDS) and (engine._bundle is not None or cognitive.load_cognitive_model() is not None)
    status_code = 200 if ready else 503
    return JSONResponse(
        {
            "status": "ready" if ready else "degraded",
            "database": db_ok,
            "fields_discovered": len(FORM_FIELDS),
            "trigger_model_loaded": engine._bundle is not None,
        },
        status_code=status_code,
    )


_POLICY_BLOCK_CODES = frozenset({
    "COOLDOWN_ACTIVE",
    "SESSION_ASSIST_CAP_REACHED",
    "TASK_ASSIST_CAP_REACHED",
    "DISMISSAL_RATE_BACKOFF",
})


def _evaluate_cognitive_with_features(payload: dict) -> tuple[dict, str, str, str, dict, bool]:
    """Evaluate telemetry and return response alongside non-PII features for storage."""
    raw_tel = payload.get("telemetry") if isinstance(payload.get("telemetry"), dict) else payload
    safe_tel = sanitize_dom_context({"telemetry": raw_tel}).get("telemetry", {})
    user_id = safe_token(payload.get("userId") or payload.get("user_id"), "anon")
    session_id = safe_token(payload.get("sessionId") or payload.get("session_id"), "default")
    task_id = safe_token(payload.get("taskId") or payload.get("task_id") or payload.get("activeSection"), "policy")

    engine = get_trigger_engine()
    commit_assist = not bool(payload.get("probeOnly", False))
    features = engine.build_snapshot_features(safe_tel, task_id=task_id)
    decision = engine.evaluate_features(user_id=user_id, session_id=session_id, task_id=task_id, features=features, commit_assist=commit_assist)

    legacy = cognitive.predict_cognitive_load(safe_tel)
    policy_blocked = bool(_POLICY_BLOCK_CODES.intersection(decision.get("reason_codes", [])))
    aux_threshold = float(legacy.get("threshold", 0.65))
    aux_prob = float(legacy.get("probabilities", {}).get("genuine_struggle", 0.0))
    if not decision["should_assist"] and not policy_blocked and legacy.get("state") == "genuine_struggle" and aux_prob >= aux_threshold:
        decision = engine.commit_auxiliary_assist(
            user_id=user_id,
            session_id=session_id,
            task_id=task_id,
            decision=decision,
            aux_prob=aux_prob,
            aux_score=int(legacy.get("cognitiveScore", 0)),
            commit_assist=commit_assist,
        )

    res = {
        **decision,
        "cognitiveScore": decision["cognitive_load_score"],
        "shouldAssist": decision["should_assist"],
        "probabilities": legacy.get("probabilities", {}),
    }
    return res, user_id, session_id, task_id, features, bool(safe_tel)


def _score_cognitive_payload(payload: dict) -> dict:
    """Evaluate telemetry via HistGradientBoosting ProactiveTriggerEngine + policy-enforced consensus."""
    res, _, _, _, _, _ = _evaluate_cognitive_with_features(payload)
    return res


@app.post("/api/cognitive-score")
async def cognitive_score_endpoint(request: Request):
    """Score real-time telemetry with calibrated HistGradientBoosting models and policy guardrails."""
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({"status": "error", "message": "Payload must be a JSON object"}, status_code=400)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid JSON"}, status_code=400)
    res, uid, sid, tid, features, has_tel = _evaluate_cognitive_with_features(payload)
    if has_tel:
        try:
            await async_log_telemetry_snapshot(
                DATA_DIR / "auragen.db",
                user_id=uid,
                session_id=sid,
                task_id=tid,
                features=features,
                issue_prob=float(res["issue_probability"]),
                cognitive_load=float(res["cognitive_load"]),
                should_assist=bool(res["should_assist"]),
            )
        except Exception as err:
            logger.warning({"event": "telemetry_log_skipped", "error": str(err)})
    return {"status": "ok", **res}


@app.post("/api/assist-feedback")
async def assist_feedback_endpoint(request: Request):
    """Record user acceptance/dismissal/ignore feedback to drive trigger backoff and label telemetry."""
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({"status": "error", "message": "Payload must be a JSON object"}, status_code=400)
        req = AssistFeedbackRequest.model_validate(payload)
    except ValidationError:
        return JSONResponse({"status": "error", "message": "action must be accepted, dismissed, ignored, or helpful"}, status_code=400)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid JSON"}, status_code=400)
    user_id = safe_token(req.userId or req.user_id, "anon")
    session_id = safe_token(req.sessionId or req.session_id, "default")
    res = get_trigger_engine().record_feedback(user_id=user_id, session_id=session_id, action=req.action)
    try:
        labeled = await async_record_telemetry_outcome(DATA_DIR / "auragen.db", user_id, session_id, req.action)
        res["labeled_windows"] = labeled
    except Exception as err:
        logger.warning({"event": "telemetry_label_skipped", "error": str(err)})
    return {"status": "ok", **res}


_DIAG_CACHE = adaptation.DiagnosisCache(ttl_seconds=300.0, max_entries=128)
_DIAG_LOCKS: dict[str, asyncio.Lock] = {}
_OLLAMA_SEM = asyncio.Semaphore(1)  # Bounded concurrency prevents CPU thrashing


@app.get("/api/hardware-status")
async def get_hardware_status():
    """Return live CPU/RAM/GPU profile and automatically selected execution plan."""
    hw = runtime_engine.detect_hardware()
    plan = runtime_engine.select_execution_plan(hw, local_ollama_url=OLLAMA_BASE_URL)
    return {"status": "ok", "hardware": hw.to_dict(), "execution_plan": plan.to_dict()}


@app.post("/api/study/enroll")
async def study_enroll(request: Request):
    try:
        req = study.ConsentRequest.model_validate(await request.json())
        return {"status": "ok", **study.enroll_participant(DATA_DIR / "auragen.db", req)}
    except ValueError as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=400)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid consent payload"}, status_code=400)


@app.post("/api/study/trial")
async def study_record_trial(request: Request):
    try:
        rec = study.StudyTrialRecord.model_validate(await request.json())
        return {"status": "ok", **study.record_trial(DATA_DIR / "auragen.db", rec)}
    except PermissionError as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=403)
    except Exception as exc:
        return JSONResponse({"status": "error", "message": f"Invalid trial payload: {type(exc).__name__}"}, status_code=400)


@app.get("/api/study/export")
async def study_export(includeSimulated: bool = False):
    return {"status": "ok", **study.export_anonymized_study_data(DATA_DIR / "auragen.db", include_simulated=includeSimulated)}


@app.post("/api/study/withdraw")
async def study_withdraw(request: Request):
    try:
        payload = await request.json()
        participant_code = safe_token(payload.get("participant_code") or payload.get("participantCode"), "")
        if not participant_code:
            return JSONResponse({"status": "error", "message": "participant_code is required"}, status_code=400)
        return {"status": "ok", **study.withdraw_participant(DATA_DIR / "auragen.db", participant_code, delete_records=True)}
    except KeyError:
        return JSONResponse({"status": "error", "message": "Unknown participant code"}, status_code=404)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid withdrawal payload"}, status_code=400)


@app.get("/api/preferences")
async def get_preferences(userId: str = "default"):
    uid = safe_token(userId, "default")
    prefs = adaptation.load_user_preferences(DATA_DIR / "auragen.db", uid)
    return {"status": "ok", "preferences": prefs.model_dump()}


@app.post("/api/preferences")
async def update_preferences(request: Request):
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({"status": "error", "message": "Payload must be a JSON object"}, status_code=400)
        uid = safe_token(payload.get("user_id") or payload.get("userId"), "default")
        payload["user_id"] = uid
        payload.pop("userId", None)
        prefs = adaptation.UserPreferenceProfile.model_validate(payload)
        adaptation.save_user_preferences(DATA_DIR / "auragen.db", prefs)
        return {"status": "ok", "preferences": prefs.model_dump()}
    except Exception as exc:
        return JSONResponse({"status": "error", "message": f"Invalid preferences: {type(exc).__name__}"}, status_code=400)


@app.post("/api/diagnose")
async def diagnose_and_select_policy(request: Request):
    """Run Infer -> Prefs -> Route -> Retrieve (RAG) -> Diagnose (Cached Single-Flight) -> LinUCB -> ComponentSpec."""
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({"status": "error", "message": "Payload must be a JSON object"}, status_code=400)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid JSON"}, status_code=400)

    user_id = safe_token(payload.get("userId") or payload.get("user_id"), "default")
    session_id = safe_token(payload.get("sessionId") or payload.get("session_id"), "default")
    task_id = safe_token(payload.get("activeSection") or payload.get("taskId"), "policy")
    active_field = safe_token(payload.get("activeField"), "") if payload.get("activeField") else ""
    use_ollama = bool(payload.get("useOllama", False)) and OLLAMA_ENABLED
    excluded = [safe_token(x, "") for x in (payload.get("excludedStrategies") or []) if isinstance(x, str)]
    raw_fields = payload.get("fields") if isinstance(payload.get("fields"), list) else []
    field_names = [safe_token(f, "field") for f in raw_fields[:8] if isinstance(f, str)] or list(FORM_FIELDS.keys())[:6]

    score_res, _, _, _, feat_vec, _ = _evaluate_cognitive_with_features(payload)
    profile = adaptation.infer_friction_profile(
        feat_vec,
        issue_probability=float(score_res.get("issue_probability", 0.0)),
        workload_score=float(score_res.get("workload_score", score_res.get("cognitiveScore", 0.0) / 100.0)),
        active_section=task_id,
        active_field=active_field,
    )

    db_path = DATA_DIR / "auragen.db"
    kb = adaptation.AdaptationKnowledgeBase(db_path)
    bandit = adaptation.LinUCBPolicyEngine(db_path)
    prefs = adaptation.load_user_preferences(db_path, user_id)
    retrieved = kb.retrieve_similar_cases(task_id, profile.friction_category, profile.affected_component, top_k=3)
    complexity = float(payload.get("taskComplexity", 0.6))
    route_tier = adaptation.route_diagnosis_tier(
        profile, retrieved, prefs, excluded_count=len(excluded), ollama_available=use_ollama, complexity=complexity
    )
    hw = runtime_engine.detect_hardware()
    exec_plan = runtime_engine.select_execution_plan(
        hw,
        local_ollama_url=OLLAMA_BASE_URL,
        complexity=complexity,
        confidence=profile.confidence_score,
        forced_mode="local_quality" if route_tier == "quality_llm" else None,
    )
    cache_hit = False
    grounding_ok = True

    if use_ollama and route_tier in ("lightweight_llm", "quality_llm", "rag_retrieval"):
        ckey = f"{task_id}|{profile.affected_component}|{profile.friction_category}|{prefs.workflow_style}|{','.join(sorted(excluded))}"
        cached = _DIAG_CACHE.get(ckey)
        if cached is not None:
            diagnosis = cached
            cache_hit = True
        else:
            lock = _DIAG_LOCKS.setdefault(ckey, asyncio.Lock())
            async with lock:
                if await request.is_disconnected():
                    return JSONResponse({"status": "cancelled"}, status_code=499)
                cached2 = _DIAG_CACHE.get(ckey)
                if cached2 is not None:
                    diagnosis = cached2
                    cache_hit = True
                else:
                    async with _OLLAMA_SEM:
                        if await request.is_disconnected():
                            return JSONResponse({"status": "cancelled"}, status_code=499)
                        diagnosis = await adaptation.diagnose_with_ollama(
                            profile,
                            task_summary=f"Insurance proposal section: {task_id}",
                            retrieved_cases=retrieved,
                            prefs=prefs,
                            ollama_url=exec_plan.base_url,
                            model=exec_plan.model,
                            fallback_model=exec_plan.fallback_model,
                            timeout_s=exec_plan.timeout_s,
                        )
                    diagnosis, grounding_ok = adaptation.validate_diagnosis_grounding(diagnosis, profile)
                    if not grounding_ok:
                        # Lexical anchoring alone cannot validate a model claim. Fail closed to the
                        # deterministic evidence-grounded record for intervention decisions.
                        diagnosis = adaptation.deterministic_diagnosis(profile, retrieved_cases=retrieved)
                    if diagnosis.source == "ollama":
                        _DIAG_CACHE.put(ckey, diagnosis)
    else:
        diagnosis = adaptation.deterministic_diagnosis(profile, retrieved_cases=retrieved)

    ctx_vec = adaptation.build_context_vector(profile, feat_vec, task_complexity=complexity)
    decision = bandit.select_strategy(ctx_vec, profile, excluded=excluded)
    # Apply lightweight preference alignment over candidates if Ollama/prefs suggest a non-excluded match
    adjusted_scores = {
        s: round(v + adaptation.preference_bonus(s, prefs), 5)  # type: ignore[arg-type]
        for s, v in decision.scores.items()
    }
    best_strat = max(adjusted_scores, key=lambda s: adjusted_scores[s])
    spec = adaptation.build_component_spec(best_strat, task_id, field_names, diagnosis=diagnosis)  # type: ignore[arg-type]
    episode_id = kb.log_episode(session_id, task_id, profile, ctx_vec, feat_vec, diagnosis, best_strat, spec)  # type: ignore[arg-type]

    return {
        "status": "ok",
        "episode_id": episode_id,
        "route_tier": route_tier,
        "execution_plan": exec_plan.to_dict(),
        "grounding_ok": grounding_ok,
        "cache_hit": cache_hit,
        "cache_stats": {"hits": _DIAG_CACHE.hits, "misses": _DIAG_CACHE.misses},
        "preferences": prefs.model_dump(),
        "friction_profile": profile.model_dump(),
        "retrieved_cases": retrieved,
        "diagnosis": diagnosis.model_dump(),
        "policy_decision": {
            "strategy": best_strat,
            "policy_mode": decision.policy_mode,
            "scores": adjusted_scores,
            "excluded_strategies": decision.excluded_strategies,
            "expected_reward": decision.expected_reward,
            "disruption_cost": adaptation.STRATEGY_COST[best_strat],  # type: ignore[index]
        },
        "component_spec": spec.model_dump(),
    }


@app.post("/api/adaptation-outcome")
async def record_adaptation_outcome(request: Request):
    """Close the feedback loop: compute reward, update LinUCB bandit, recommend rollback if worse."""
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({"status": "error", "message": "Payload must be a JSON object"}, status_code=400)
        episode_id = safe_token(payload.get("episode_id") or payload.get("episodeId"), "")
        if not episode_id:
            return JSONResponse({"status": "error", "message": "episode_id is required"}, status_code=400)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid JSON"}, status_code=400)

    db_path = DATA_DIR / "auragen.db"
    kb = adaptation.AdaptationKnowledgeBase(db_path)
    bandit = adaptation.LinUCBPolicyEngine(db_path)
    try:
        user_feedback = payload.get("user_feedback")
        if user_feedback not in (None, "helpful", "not_helpful"):
            return JSONResponse({"status": "error", "message": "user_feedback must be helpful or not_helpful"}, status_code=400)
        has_self_report = user_feedback is not None
        res = kb.evaluate_and_learn(
            episode_id=episode_id,
            bandit=bandit,
            post_errors=(None if has_self_report else float(payload["post_errors"] if "post_errors" in payload else payload["postErrors"])),
            post_idle_s=(None if has_self_report else float(payload["post_idle_s"] if "post_idle_s" in payload else payload["postIdleS"])),
            post_repeat_clicks=(None if has_self_report else float(payload["post_repeat_clicks"] if "post_repeat_clicks" in payload else payload["postRepeatClicks"])),
            post_completed=(None if has_self_report else bool(payload["post_completed"] if "post_completed" in payload else payload["postCompleted"])),
            user_workload_tlx=(
                float(payload["user_workload_tlx"]) if payload.get("user_workload_tlx") is not None else None
            ),
            outcome_source="user_self_report" if has_self_report else safe_token(payload.get("outcome_source"), "closed_loop"),
            user_feedback=user_feedback,
        )
    except KeyError:
        return JSONResponse({"status": "error", "message": "Unknown episode_id"}, status_code=404)
    except Exception as exc:
        return JSONResponse({"status": "error", "message": f"Invalid outcome payload: {type(exc).__name__}"}, status_code=400)
    return {"status": "ok", **res}


@app.get("/api/policy-state")
async def get_policy_state():
    """Return live LinUCB contextual bandit arm stats and historical adaptation KB summary."""
    db_path = DATA_DIR / "auragen.db"
    kb = adaptation.AdaptationKnowledgeBase(db_path)
    bandit = adaptation.LinUCBPolicyEngine(db_path)
    return {
        "status": "ok",
        "strategies": adaptation.STRATEGIES,
        "strategy_descriptions": adaptation.STRATEGY_DESCRIPTION,
        "bandit_arms": bandit.summary(),
        "knowledge_base": kb.stats(),
    }


@app.get("/api/field-guidance")
async def get_field_guidance_endpoint(name: str, label: str = "", page: str = "", error: str = "", subType: str = ""):
    t0 = time.time()
    safe_name = safe_token(name, "field")
    guide, source = await get_field_guidance(
        safe_name,
        sanitize_prompt_text(label, 80) or FORM_FIELDS.get(safe_name, safe_name),
        page_context=sanitize_prompt_text(page, 40),
        error_code=sanitize_prompt_text(error, 32),
        sub_type=sanitize_prompt_text(subType, 32),
    )
    return {"status": "ok", "fieldName": safe_name, "source": source, "latencyMs": round((time.time() - t0) * 1000, 2), **guide}


@app.post("/api/adapt")
async def adapt_ui_endpoint(request: Request):
    """REST endpoint for any website or framework (React, Vue, HTML, mobile) without WebSockets."""
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({"status": "error", "message": "Payload must be a JSON object"}, status_code=400)
        req = AdaptRequest.model_validate(payload)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid JSON or cognitiveScore"}, status_code=400)
    ctx = sanitize_dom_context(req.domContext)
    t0 = time.time()
    markup, source = await generate_adaptive_ui(req.trigger, req.cognitiveScore, ctx)
    return {
        "status": "ok",
        "html": markup,
        "reason": req.trigger,
        "latencyMs": round((time.time() - t0) * 1000, 2),
        "source": source,
        "astVerified": source != "SERVER_SAFE_FALLBACK",
    }


@app.post("/api/submit")
@app.post("/api/proposals/submit")
async def submit_proposal(request: Request):
    try:
        data = await request.json()
        if not isinstance(data, dict):
            return JSONResponse({"status": "error", "message": "Payload must be a JSON object"}, status_code=400)
        if not data:
            return JSONResponse({"status": "error", "message": "Submission payload cannot be empty"}, status_code=400)
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid JSON"}, status_code=400)

    is_insurance = "sumInsured" in data or "policyType" in data or request.url.path == "/api/proposals/submit"
    if is_insurance:
        str_fields = (
            "policyType", "sumInsured", "tenure", "frequency", "startDate",
            "fullName", "email", "phone", "dob", "gender", "maritalStatus",
            "nationality", "tobacco", "occupation", "income", "employer",
            "medical", "address", "cityState", "pincode", "idType",
            "idNumber", "nomineeName", "nomineeRelation", "prevPolicy",
        )
        for fld in str_fields:
            if fld in data and data[fld] is not None and not isinstance(data[fld], str):
                return JSONResponse({"status": "error", "message": f"Invalid field type for '{fld}'."}, status_code=400)

        if data.get("agree") is not True:
            return JSONResponse({"status": "error", "message": "Declaration consent is required."}, status_code=400)

        full_name = str(data.get("fullName", "")).strip()
        if not full_name or re.search(r"<[^>]*>", full_name):
            return JSONResponse({"status": "error", "message": "Valid Full Legal Name is required."}, status_code=400)

        email = str(data.get("email", "")).strip()
        if not email or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
            return JSONResponse({"status": "error", "message": "Please enter a valid email address."}, status_code=400)

        pincode = str(data.get("pincode", "")).strip()
        if not re.match(r"^[0-9]{6}$", pincode):
            return JSONResponse({"status": "error", "message": "Postal PIN Code must be 6 digits."}, status_code=400)

        if "phone" in data:
            phone_digits = re.sub(r"\D", "", str(data.get("phone") or ""))
            if not (10 <= len(phone_digits) <= 15):
                return JSONResponse({"status": "error", "message": "Please enter a valid 10-digit mobile number."}, status_code=400)

        if "dob" in data:
            dob_str = str(data.get("dob") or "").strip()
            try:
                dob_dt = datetime.strptime(dob_str, "%Y-%m-%d").date()
                if dob_dt.year < 1900 or dob_dt > datetime.now().date():
                    raise ValueError("out of range")
            except ValueError:
                return JSONResponse({"status": "error", "message": "Please enter a valid past Date of Birth."}, status_code=400)

        if "startDate" in data:
            start_str = str(data.get("startDate") or "").strip()
            try:
                start_dt = datetime.strptime(start_str, "%Y-%m-%d").date()
                if start_dt.year < 2000 or start_dt.year > 2100:
                    raise ValueError("out of range")
            except ValueError:
                return JSONResponse({"status": "error", "message": "Please enter a valid Coverage Effective Date."}, status_code=400)

        if "idNumber" in data:
            id_num = str(data.get("idNumber") or "").strip()
            id_type = str(data.get("idType") or "PAN Card").strip()
            if not id_num:
                return JSONResponse({"status": "error", "message": "KYC Document ID Number is required."}, status_code=400)
            if id_type == "PAN Card" and not re.match(r"^[A-Za-z]{5}[0-9]{4}[A-Za-z]$", id_num):
                return JSONResponse({"status": "error", "message": "PAN number must match format ABCDE1234F."}, status_code=400)
            if id_type == "Aadhaar Card" and not re.match(r"^[0-9]{12}$", re.sub(r"\s+", "", id_num)):
                return JSONResponse({"status": "error", "message": "Aadhaar number must be 12 numeric digits."}, status_code=400)
            if id_type == "Passport" and not re.match(r"^[A-Za-z0-9]{6,12}$", id_num):
                return JSONResponse({"status": "error", "message": "Passport number must be 6-12 alphanumeric characters."}, status_code=400)

        for req_txt, label_txt in (("address", "Residential Street Address"), ("cityState", "City & State"), ("nomineeName", "Nominee Full Name")):
            if req_txt in data:
                val = str(data.get(req_txt) or "").strip()
                if not val or re.search(r"<[^>]*>", val):
                    return JSONResponse({"status": "error", "message": f"{label_txt} is required."}, status_code=400)

    sum_str, underwriting = await assess_proposal_with_llm(data)
    if is_insurance:
        applicant_keys = (
            "fullName", "email", "phone", "dob", "gender", "maritalStatus", "nationality",
            "tobacco", "occupation", "income", "employer", "medical", "address",
            "cityState", "pincode", "idType", "idNumber", "nomineeName", "nomineeRelation",
            "prevPolicy", "agree",
        )
        record = {
            "applicationId": f"AURA-{datetime.now().year}-{uuid.uuid4().hex[:6].upper()}",
            "submittedAt": datetime.now().isoformat(),
            "applicant": {k: data.get(k, "") for k in applicant_keys},
            "coverage": {
                "policyType": data.get("policyType") or "Health Insurance",
                "sumInsured": sum_str,
                "tenure": data.get("tenure") or "3 Years",
                "startDate": data.get("startDate", ""),
                "frequency": str(data.get("frequency") or "Annual"),
            },
            "underwriting": underwriting,
        }
        record["applicant"]["fullName"] = str(record["applicant"]["fullName"]).strip() or "Applicant"
    else:
        record = {"applicationId": f"AURA-{datetime.now().year}-{uuid.uuid4().hex[:6].upper()}", "submittedAt": datetime.now().isoformat(), "data": data, "review": underwriting}

    async with DATA_LOCK:
        await async_save_application_to_db(DATA_DIR / "auragen.db", record)
        if data.get("sessionId") or data.get("session_id"):
            uid = safe_token(data.get("userId") or data.get("user_id"), "anon")
            sid = safe_token(data.get("sessionId") or data.get("session_id"), "default")
            try:
                await async_record_telemetry_outcome(DATA_DIR / "auragen.db", uid, sid, "clean_progress")
            except Exception as err:
                logger.warning({"event": "telemetry_submit_label_skipped", "error": str(err)})
    return JSONResponse({"status": "success", "record": record})


TRIGGERS = {"hesitation", "rage_click", "rapid_submit", "erratic_cursor"}


@app.websocket("/ws/telemetry")
async def telemetry_ws(ws: WebSocket):
    await ws.accept()
    client_ip = ws.client.host if ws.client else "ws_client"
    try:
        while True:
            try:
                frame = await ws.receive()
                if frame.get("type") == "websocket.disconnect":
                    break
                if frame.get("bytes") is not None:
                    await ws.send_json({"type": "ERROR", "message": "Binary frames are not supported; send JSON text"})
                    continue
                raw_text = frame.get("text")
                if raw_text is None:
                    continue
                if len(raw_text.encode("utf-8", errors="ignore")) > SETTINGS.max_ws_frame_bytes:
                    await ws.send_json({"type": "ERROR", "message": "Frame exceeds maximum allowed size"})
                    continue
                allowed, _ = WS_RATE_LIMITER.allow(client_ip)
                if not allowed:
                    await ws.send_json({"type": "ERROR", "message": "WebSocket rate limit exceeded"})
                    continue
                payload = json.loads(raw_text)
                if not isinstance(payload, dict):
                    continue
                if payload.get("type") == "PING":
                    await ws.send_json({"type": "PONG"})
                    continue
                if payload.get("type") == "REGISTER_CONTEXT":
                    fields = payload.get("fields") if isinstance(payload.get("fields"), dict) else {}
                    title = sanitize_prompt_text(payload.get("title"), max_len=60, fallback="Web App")
                    page_ctx = sanitize_prompt_text(payload.get("page") or payload.get("title"), max_len=40)
                    _track_bg_task(warm_field_guides(fields, title, page_context=page_ctx))
                    await ws.send_json({"type": "CONTEXT_REGISTERED", "count": len(fields)})
                    continue
                if payload.get("type") == "FIELD_GUIDANCE_REQUEST":
                    name = safe_token(payload.get("fieldName"), "field")
                    label = sanitize_prompt_text(payload.get("fieldLabel"), 80) or FORM_FIELDS.get(name, name)
                    page = sanitize_prompt_text(payload.get("page"), 40)
                    err_code = sanitize_prompt_text(payload.get("errorCode"), 32)
                    sub_type = sanitize_prompt_text(payload.get("subType"), 32)
                    t0 = time.time()
                    guide, source = await get_field_guidance(name, label, page_context=page, error_code=err_code, sub_type=sub_type)
                    await ws.send_json({"type": "FIELD_GUIDANCE_RESPONSE", "fieldName": name, "subType": sub_type, "latencyMs": round((time.time() - t0) * 1000, 2), "source": source, **guide})
                    continue

                if payload.get("type") == "SCORE_TELEMETRY":
                    result, uid, sid, tid, features, has_tel = _evaluate_cognitive_with_features(payload)
                    if has_tel:
                        try:
                            await async_log_telemetry_snapshot(
                                DATA_DIR / "auragen.db",
                                user_id=uid,
                                session_id=sid,
                                task_id=tid,
                                features=features,
                                issue_prob=float(result["issue_probability"]),
                                cognitive_load=float(result["cognitive_load"]),
                                should_assist=bool(result["should_assist"]),
                            )
                        except Exception as err:
                            logger.warning({"event": "ws_telemetry_log_skipped", "error": str(err)})
                    await ws.send_json({"type": "COGNITIVE_SCORE_RESPONSE", **result})
                    continue
                if payload.get("type") == "ASSIST_SHOWN":
                    uid = safe_token(payload.get("userId") or payload.get("user_id"), "anon")
                    sid = safe_token(payload.get("sessionId") or payload.get("session_id"), "default")
                    tid = safe_token(payload.get("taskId") or payload.get("task_id") or payload.get("activeSection"), "policy")
                    ack = get_trigger_engine().mark_assist_shown(user_id=uid, session_id=sid, task_id=tid)
                    await ws.send_json({"type": "ASSIST_SHOWN_ACK", **ack})
                    continue
                if payload.get("type") == "ASSIST_FEEDBACK":
                    action = str(payload.get("action", "")).strip().lower()
                    if action in ("accepted", "dismissed", "ignored", "helpful"):
                        uid = safe_token(payload.get("userId") or payload.get("user_id"), "anon")
                        sid = safe_token(payload.get("sessionId") or payload.get("session_id"), "default")
                        fb = get_trigger_engine().record_feedback(user_id=uid, session_id=sid, action=action)
                        try:
                            await async_record_telemetry_outcome(DATA_DIR / "auragen.db", uid, sid, action)
                        except Exception as err:
                            logger.warning({"event": "ws_telemetry_label_skipped", "error": str(err)})
                        await ws.send_json({"type": "ASSIST_FEEDBACK_ACK", **fb})
                    continue

                if payload.get("explicitHelp") and payload.get("sessionId"):
                    uid = safe_token(payload.get("userId") or payload.get("user_id"), "anon")
                    sid = safe_token(payload.get("sessionId") or payload.get("session_id"), "default")
                    try:
                        await async_record_telemetry_outcome(DATA_DIR / "auragen.db", uid, sid, "explicit_help")
                    except Exception as err:
                        logger.warning({"event": "ws_explicit_help_label_skipped", "error": str(err)})

                events = payload.get("events") if isinstance(payload.get("events"), list) else []
                trigger = next((e.get("type") for e in events if isinstance(e, dict) and (e.get("type") in TRIGGERS or payload.get("universal"))), None)
                if not trigger:
                    continue
                raw_score = payload.get("cognitiveScore")
                score = max(0, min(100, int(raw_score if raw_score is not None else 0)))
                safe_ctx = sanitize_dom_context(payload.get("domContext"))
                t0 = time.time()

                async def _stream_chunk(chunk_text):
                    await ws.send_json({"type": "RENDER_UI_CHUNK", "chunk": chunk_text[:240], "reason": trigger})

                markup, source = await generate_adaptive_ui(trigger, score, safe_ctx, on_chunk=_stream_chunk)
                await ws.send_json({
                    "type": "RENDER_UI",
                    "html": markup,
                    "reason": trigger,
                    "latencyMs": round((time.time() - t0) * 1000, 2),
                    "source": source,
                    "astVerified": source != "SERVER_SAFE_FALLBACK",
                })
            except (json.JSONDecodeError, ValueError, TypeError) as err:
                await ws.send_json({"type": "ERROR", "message": str(err)})
    except WebSocketDisconnect:
        pass
