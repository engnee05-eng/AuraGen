"""Consolidated application core: configuration, JSON logging, resilience primitives, schemas, and SQLite storage."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Literal, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# 1. Validated Runtime Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

LLMProviderType = Literal["auto", "ollama", "gemini", "ollama_first", "gemini_first", "fallback"]


class AppSettings(BaseModel):
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1, max_length=100)
    llm_provider: LLMProviderType = "auto"
    ollama_enabled: bool = True
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = Field(default="auragen-ui", min_length=1, max_length=120)
    ollama_fallback_model: str = Field(default="qwen2.5:1.5b", min_length=1, max_length=120)
    ollama_timeout: float = Field(default=12.0, ge=0.5, le=300.0)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    rate_limit_rpm: int = Field(default=180, ge=10, le=20_000)
    max_request_bytes: int = Field(default=131_072, ge=1024, le=5_242_880)
    max_ws_frame_bytes: int = Field(default=65_536, ge=1024, le=1_048_576)
    cache_max_entries: int = Field(default=256, ge=16, le=10_000)
    cache_ttl_seconds: float = Field(default=3600.0, ge=30.0, le=86_400.0)
    log_level: str = "INFO"

    @field_validator("ollama_base_url")
    @classmethod
    def _validate_ollama_url(cls, v: str) -> str:
        cleaned = v.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("OLLAMA_BASE_URL must use http:// or https:// with a valid host")
        return cleaned


def _parse_bool(raw: str | None, default: bool = True) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _parse_float(raw: str | None, default: float, lo: float, hi: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
        return max(lo, min(hi, val))
    except ValueError:
        return default


def _parse_int(raw: str | None, default: int, lo: int, hi: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
        return max(lo, min(hi, val))
    except ValueError:
        return default


def load_settings(env_path: Path | None = None) -> AppSettings:
    """Load and strictly validate runtime settings from env.env / .env and environment."""
    candidates = [env_path] if env_path is not None else [BASE_DIR / "env.env", BASE_DIR / ".env"]
    for target in candidates:
        if target is not None and target.exists():
            load_dotenv(target, override=True)
            break

    raw_prov = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    valid_providers = {"auto", "ollama", "gemini", "ollama_first", "gemini_first", "fallback"}
    provider: LLMProviderType = raw_prov if raw_prov in valid_providers else "auto"  # type: ignore[assignment]

    cors_raw = os.getenv("CORS_ORIGINS", "*").strip()
    cors_list = [o.strip() for o in cors_raw.split(",") if o.strip()] or ["*"]

    return AppSettings(
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        llm_provider=provider,
        ollama_enabled=_parse_bool(os.getenv("OLLAMA_ENABLED"), True),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "auragen-ui").strip() or "auragen-ui",
        ollama_fallback_model=os.getenv("OLLAMA_FALLBACK_MODEL", "qwen2.5:1.5b").strip() or "qwen2.5:1.5b",
        ollama_timeout=_parse_float(os.getenv("OLLAMA_TIMEOUT"), 12.0, 0.5, 300.0),
        cors_origins=cors_list,
        rate_limit_rpm=_parse_int(os.getenv("RATE_LIMIT_RPM"), 180, 10, 20_000),
        max_request_bytes=_parse_int(os.getenv("MAX_REQUEST_BYTES"), 131_072, 1024, 5_242_880),
        max_ws_frame_bytes=_parse_int(os.getenv("MAX_WS_FRAME_BYTES"), 65_536, 1024, 1_048_576),
        cache_max_entries=_parse_int(os.getenv("CACHE_MAX_ENTRIES"), 256, 16, 10_000),
        cache_ttl_seconds=_parse_float(os.getenv("CACHE_TTL_SECONDS"), 3600.0, 30.0, 86_400.0),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )


# ---------------------------------------------------------------------------
# 2. Structured JSON Logging & PII/Secret Redaction
# ---------------------------------------------------------------------------

request_id_var: ContextVar[str] = ContextVar("auragen_req_id", default="-")

_SECRET_RE = re.compile(r"(AIza[0-9A-Za-z_-]{20,}|Bearer\s+[0-9A-Za-z._-]+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")


def redact_sensitive(text: str) -> str:
    """Mask API keys, bearer tokens, emails, and PAN-like patterns from log strings."""
    cleaned = _SECRET_RE.sub("[REDACTED_SECRET]", text)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PAN_RE.sub("[REDACTED_ID]", cleaned)
    return cleaned


class JsonLogFormatter(logging.Formatter):
    """Emit guaranteed-valid single-line JSON for both structured dicts and third-party logs."""

    def format(self, record: logging.LogRecord) -> str:
        raw_msg = record.getMessage()
        payload: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "req_id": request_id_var.get("-"),
        }
        if isinstance(record.msg, dict):
            for k, v in record.msg.items():
                payload[k] = redact_sensitive(v) if isinstance(v, str) else v
        else:
            stripped = raw_msg.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        for k, v in parsed.items():
                            payload[k] = redact_sensitive(v) if isinstance(v, str) else v
                    else:
                        payload["msg"] = redact_sensitive(raw_msg)
                except json.JSONDecodeError:
                    payload["msg"] = redact_sensitive(raw_msg)
            else:
                payload["msg"] = redact_sensitive(raw_msg)

        if record.exc_info:
            payload["exc"] = redact_sensitive(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    root = logging.getLogger()
    formatter = JsonLogFormatter()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
    else:
        for h in root.handlers:
            h.setFormatter(formatter)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logging.getLogger("auragen")


# ---------------------------------------------------------------------------
# 3. Resilience Primitives (Bounded Cache, Circuit Breaker, Rate Limiter)
# ---------------------------------------------------------------------------


class BoundedTTLCache:
    """Thread-safe bounded LRU + TTL cache with dict-compatible interface."""

    def __init__(self, max_size: int = 256, ttl_seconds: float = 3600.0):
        self.max_size = max(1, int(max_size))
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def _purge_expired_locked(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        expired = [k for k, (ts, _) in self._store.items() if ts < cutoff]
        for k in expired:
            self._store.pop(k, None)

    def get(self, key: str, default: Any = None) -> Any:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return default
            ts, val = item
            if (now - ts) >= self.ttl_seconds:
                self._store.pop(key, None)
                return default
            self._store.move_to_end(key)
            return val

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        sentinel = object()
        return self.get(key, sentinel) is not sentinel

    def __getitem__(self, key: str) -> Any:
        sentinel = object()
        val = self.get(key, sentinel)
        if val is sentinel:
            raise KeyError(key)
        return val

    def __setitem__(self, key: str, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (now, value)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            return len(self._store)

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._store.keys()))


class CircuitBreaker:
    """Thread-safe failure circuit breaker (closed -> open -> half_open)."""

    def __init__(self, name: str, failure_threshold: int = 3, recovery_timeout: float = 30.0):
        self.name = name
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout = max(1.0, recovery_timeout)
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout:
                return "half_open"
            return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()

    def reset(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None


class SlidingWindowRateLimiter:
    """Bounded per-key sliding-window rate limiter (60s window)."""

    def __init__(self, max_requests_per_min: int = 180, max_keys: int = 4096):
        self.max_rpm = max(1, int(max_requests_per_min))
        self.max_keys = max(64, int(max_keys))
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int]:
        ts = float(now if now is not None else time.monotonic())
        cutoff = ts - 60.0
        with self._lock:
            q = self._hits.get(key)
            if q is None:
                q = deque()
                self._hits[key] = q
            else:
                self._hits.move_to_end(key)
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_rpm:
                retry_after = max(1, int(60.0 - (ts - q[0])))
                return False, retry_after
            q.append(ts)
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)
            return True, 0

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


# ---------------------------------------------------------------------------
# 4. API Schemas & Prompt Sanitization
# ---------------------------------------------------------------------------


def sanitize_prompt_text(value: Any, max_len: int = 80, fallback: str = "") -> str:
    """Strip control chars and prompt-injection delimiters before LLM interpolation."""
    text = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", str(value or ""))
    text = re.sub(r"[`<>]+", "", text).strip()
    return text[:max_len] if text else fallback


class AdaptRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trigger: str = Field(default="hesitation", min_length=1, max_length=40)
    cognitiveScore: int = Field(default=70, ge=0, le=100)
    domContext: Optional[dict[str, Any]] = None

    @field_validator("trigger")
    @classmethod
    def _clean_trigger(cls, v: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_-]", "", v.strip())[:40]
        return cleaned or "hesitation"


class AssistFeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    action: Literal["accepted", "dismissed", "ignored", "helpful"]
    userId: Optional[str] = Field(default=None, max_length=64)
    user_id: Optional[str] = Field(default=None, max_length=64)
    sessionId: Optional[str] = Field(default=None, max_length=64)
    session_id: Optional[str] = Field(default=None, max_length=64)


# ---------------------------------------------------------------------------
# 5. SQLite Storage (WAL mode + threadpool offload)
# ---------------------------------------------------------------------------


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Path) -> None:
    """Ensure SQLite database, WAL configuration, and applications table exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS applications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    application_id VARCHAR(64) NOT NULL,
                    user_id INTEGER,
                    submitted_at DATETIME NOT NULL,
                    applicant_name VARCHAR(160) NOT NULL,
                    applicant_email VARCHAR(255) NOT NULL,
                    policy_type VARCHAR(100) NOT NULL,
                    sum_insured VARCHAR(60) NOT NULL,
                    risk_tier VARCHAR(80) NOT NULL,
                    total_payable FLOAT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_applications_app_id ON applications(application_id);")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    user_id VARCHAR(64) NOT NULL,
                    session_id VARCHAR(64) NOT NULL,
                    task_id VARCHAR(64) NOT NULL,
                    features_json TEXT NOT NULL,
                    issue_prob FLOAT NOT NULL,
                    cognitive_load FLOAT NOT NULL,
                    should_assist INTEGER NOT NULL,
                    outcome_action VARCHAR(32),
                    outcome_label INTEGER
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tel_sess_ts ON telemetry_logs(user_id, session_id, ts);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tel_label ON telemetry_logs(outcome_label);")
    finally:
        conn.close()


_OUTCOME_ACTION_MAP: dict[str, int] = {
    "accepted": 1,
    "helpful": 1,
    "explicit_help": 1,
    "dismissed": 0,
    "ignored": 0,
    "clean_progress": 0,
}


def log_telemetry_snapshot(
    db_path: Path,
    user_id: str,
    session_id: str,
    task_id: str,
    features: dict[str, Any],
    issue_prob: float,
    cognitive_load: float,
    should_assist: bool,
    ts: float | None = None,
    min_interval_s: float = 1.5,
    max_rows: int = 50_000,
) -> bool:
    """Persist non-PII window features for eventual outcome-labeled retraining."""
    init_db(db_path)
    now_ts = float(ts if ts is not None else time.time())
    conn = _connect(db_path)
    try:
        with conn:
            if not should_assist and min_interval_s > 0.0:
                last = conn.execute(
                    "SELECT ts FROM telemetry_logs WHERE user_id = ? AND session_id = ? ORDER BY ts DESC, id DESC LIMIT 1",
                    (user_id[:64], session_id[:64]),
                ).fetchone()
                if last is not None and (now_ts - float(last[0])) < min_interval_s:
                    return False

            conn.execute(
                """
                INSERT INTO telemetry_logs (
                    ts, user_id, session_id, task_id, features_json,
                    issue_prob, cognitive_load, should_assist, outcome_action, outcome_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (
                    now_ts,
                    user_id[:64],
                    session_id[:64],
                    task_id[:64],
                    json.dumps(features, ensure_ascii=False),
                    float(issue_prob),
                    float(cognitive_load),
                    1 if should_assist else 0,
                ),
            )
            total_row = conn.execute("SELECT COUNT(*) FROM telemetry_logs").fetchone()
            if total_row and int(total_row[0]) > (max_rows + 500):
                conn.execute(
                    "DELETE FROM telemetry_logs WHERE id NOT IN (SELECT id FROM telemetry_logs ORDER BY id DESC LIMIT ?)",
                    (int(max_rows),),
                )
            return True
    finally:
        conn.close()


def record_telemetry_outcome(
    db_path: Path,
    user_id: str,
    session_id: str,
    action: str,
    lookback_s: float = 120.0,
    now_ts: float | None = None,
) -> int:
    """Retroactively label recent unlabeled telemetry windows for a user/session based on user outcome."""
    action_norm = action.strip().lower()
    label = _OUTCOME_ACTION_MAP.get(action_norm)
    if label is None:
        return 0
    init_db(db_path)
    ts_end = float(now_ts if now_ts is not None else time.time())
    uid = user_id[:64]
    sid = session_id[:64]
    conn = _connect(db_path)
    try:
        with conn:
            if action_norm == "clean_progress":
                ts_start = ts_end - max(5.0, float(lookback_s))
                cur = conn.execute(
                    """
                    UPDATE telemetry_logs
                    SET outcome_action = ?, outcome_label = ?
                    WHERE user_id = ? AND session_id = ?
                      AND ts BETWEEN ? AND ?
                      AND outcome_label IS NULL
                      AND should_assist = 0
                      AND issue_prob < 0.50
                    """,
                    ("clean_progress", 0, uid, sid, ts_start, ts_end + 5.0),
                )
                return int(cur.rowcount or 0)

            tight_start = ts_end - max(5.0, min(float(lookback_s), 45.0))
            if action_norm in ("accepted", "helpful", "dismissed", "ignored"):
                # Attribute accept/dismiss outcomes only to the struggle/prompt episode, not older calm baselines.
                cur = conn.execute(
                    """
                    UPDATE telemetry_logs
                    SET outcome_action = ?, outcome_label = ?
                    WHERE user_id = ? AND session_id = ?
                      AND ts BETWEEN ? AND ?
                      AND outcome_label IS NULL
                      AND (should_assist = 1 OR issue_prob >= 0.35)
                    """,
                    (action_norm[:32], label, uid, sid, tight_start, ts_end + 5.0),
                )
                updated = int(cur.rowcount or 0)
                if updated > 0:
                    return updated
                wide_start = ts_end - max(5.0, float(lookback_s))
                cur_fb = conn.execute(
                    """
                    UPDATE telemetry_logs
                    SET outcome_action = ?, outcome_label = ?
                    WHERE id IN (
                        SELECT id FROM telemetry_logs
                        WHERE user_id = ? AND session_id = ?
                          AND ts BETWEEN ? AND ?
                          AND outcome_label IS NULL
                        ORDER BY ts DESC, id DESC
                        LIMIT 1
                    )
                    """,
                    (action_norm[:32], label, uid, sid, wide_start, ts_end + 5.0),
                )
                return int(cur_fb.rowcount or 0)

            # explicit_help: stamp recent open episode windows (up to 45s back) without polluting distant history.
            cur = conn.execute(
                """
                UPDATE telemetry_logs
                SET outcome_action = ?, outcome_label = ?
                WHERE user_id = ? AND session_id = ?
                  AND ts BETWEEN ? AND ?
                  AND outcome_label IS NULL
                """,
                (action_norm[:32], label, uid, sid, tight_start, ts_end + 5.0),
            )
            return int(cur.rowcount or 0)
    finally:
        conn.close()


def load_labeled_telemetry_windows(db_path: Path) -> list[dict[str, Any]]:
    """Load outcome-labeled non-PII production telemetry rows ordered by timestamp."""
    if not Path(db_path).exists():
        return []
    init_db(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT ts, user_id, session_id, task_id, features_json,
                   issue_prob, cognitive_load, should_assist, outcome_action, outcome_label
            FROM telemetry_logs
            WHERE outcome_label IS NOT NULL
            ORDER BY ts ASC, id ASC
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                feats = json.loads(r[4]) if isinstance(r[4], str) else {}
            except json.JSONDecodeError:
                continue
            out.append({
                "ts": float(r[0]),
                "user_id": str(r[1]),
                "session_id": str(r[2]),
                "task_id": str(r[3]),
                "features": feats,
                "issue_prob": float(r[5]),
                "cognitive_load": float(r[6]),
                "should_assist": bool(r[7]),
                "outcome_action": str(r[8] or ""),
                "outcome_label": int(r[9]),
            })
        return out
    finally:
        conn.close()


def get_telemetry_stats(db_path: Path) -> dict[str, int]:
    """Summarize stored telemetry counts without exposing user payloads."""
    if not Path(db_path).exists():
        return {"totalLogged": 0, "labeledCount": 0, "positives": 0, "negatives": 0, "sessions": 0}
    init_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN outcome_label IS NOT NULL THEN 1 ELSE 0 END),
                SUM(CASE WHEN outcome_label = 1 THEN 1 ELSE 0 END),
                SUM(CASE WHEN outcome_label = 0 THEN 1 ELSE 0 END),
                COUNT(DISTINCT session_id)
            FROM telemetry_logs
            """
        ).fetchone()
        return {
            "totalLogged": int(row[0] or 0),
            "labeledCount": int(row[1] or 0),
            "positives": int(row[2] or 0),
            "negatives": int(row[3] or 0),
            "sessions": int(row[4] or 0),
        }
    finally:
        conn.close()


async def async_log_telemetry_snapshot(db_path: Path, **kwargs: Any) -> bool:
    return await asyncio.to_thread(log_telemetry_snapshot, db_path, **kwargs)


async def async_record_telemetry_outcome(db_path: Path, *args: Any, **kwargs: Any) -> int:
    return await asyncio.to_thread(record_telemetry_outcome, db_path, *args, **kwargs)


async def async_get_telemetry_stats(db_path: Path) -> dict[str, int]:
    return await asyncio.to_thread(get_telemetry_stats, db_path)


def save_application_to_db(db_path: Path, record: dict) -> None:
    """Save a submitted application record into SQLite synchronously."""
    init_db(db_path)
    applicant = record.get("applicant", {})
    coverage = record.get("coverage", {})
    uw = record.get("underwriting") or record.get("review") or {}

    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO applications (
                    application_id, user_id, submitted_at, applicant_name,
                    applicant_email, policy_type, sum_insured, risk_tier,
                    total_payable, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record.get("applicationId", ""))[:64],
                    None,
                    str(record.get("submittedAt", ""))[:64],
                    str(applicant.get("fullName") or record.get("data", {}).get("fullName") or "Applicant")[:160],
                    str(applicant.get("email") or record.get("data", {}).get("email") or "")[:255],
                    str(coverage.get("policyType") or record.get("data", {}).get("policyType") or "General")[:100],
                    str(coverage.get("sumInsured") or "")[:60],
                    str(uw.get("riskTier") or "Standard")[:80],
                    float(uw.get("totalPayable", 0.0)),
                    json.dumps(record, ensure_ascii=False),
                ),
            )
    finally:
        conn.close()


async def async_save_application_to_db(db_path: Path, record: dict) -> None:
    """Offload SQLite write to a worker thread so the asyncio event loop stays non-blocking."""
    await asyncio.to_thread(save_application_to_db, db_path, record)


def check_db_ready(db_path: Path) -> bool:
    init_db(db_path)
    conn = _connect(db_path)
    try:
        conn.execute("SELECT 1").fetchone()
        return True
    finally:
        conn.close()
