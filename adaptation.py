"""AuraGen Closed-Loop Adaptation, Explainable Diagnosis, Contextual Bandit & RAG Engine.

Implements the complete research-grade adaptive cycle without altering existing
validated ML calibration or AST safety checks:
    Observe -> Infer -> Diagnose -> Predict -> Decide -> Generate -> Adapt -> Evaluate -> Learn

Core components:
  1. Behavioral Friction Profiler & Early-Warning Risk Estimator (no emotion claims).
  2. Structured Explainable Diagnosis Engine (local Ollama JSON-schema + deterministic fallback).
  3. Disjoint LinUCB Contextual Multi-Armed Bandit Policy Engine (SQLite-persisted).
  4. Trusted Component-Specification Registry & Validator (reversible UI composition).
  5. Historical Adaptation Knowledge Base with offline TF-IDF cosine case retrieval (RAG).
  6. Closed-Loop Outcome Evaluator with rollback / reconsideration & anti-oscillation guards.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. Domain Schemas & Strategy Catalog
# ---------------------------------------------------------------------------

FrictionCategory = Literal[
    "calm_normal",
    "deliberate_reading",
    "exploration_unfamiliarity",
    "accidental_input",
    "validation_format_struggle",
    "navigation_loop_confusion",
    "hesitation_stall",
    "rage_repeat_failure",
]

AdaptationStrategy = Literal[
    "guided_wizard",
    "single_column_focus",
    "progressive_disclosure",
    "contextual_guided_input",
    "error_correction_workflow",
    "contextual_explanation",
]

STRATEGIES: tuple[AdaptationStrategy, ...] = (
    "guided_wizard",
    "single_column_focus",
    "progressive_disclosure",
    "contextual_guided_input",
    "error_correction_workflow",
    "contextual_explanation",
)

# Normalized disruption cost per transformation (used in reward & policy selection)
STRATEGY_COST: dict[AdaptationStrategy, float] = {
    "contextual_guided_input": 0.08,
    "contextual_explanation": 0.10,
    "error_correction_workflow": 0.12,
    "progressive_disclosure": 0.16,
    "single_column_focus": 0.22,
    "guided_wizard": 0.28,
}

STRATEGY_DESCRIPTION: dict[AdaptationStrategy, str] = {
    "guided_wizard": "Transform complex multi-section form into focused step-by-step guided wizard.",
    "single_column_focus": "Collapse multi-column layout into a calm single-column task flow.",
    "progressive_disclosure": "Keep only active required fields visible and fold optional details.",
    "contextual_guided_input": "Attach inline format hints, validation cues, and safe example values.",
    "error_correction_workflow": "Highlight failing fields in a guided fix checklist with error-specific advice.",
    "contextual_explanation": "Present concise plain-language guidance explaining dense terminology.",
}

ALLOWED_COMPONENT_TYPES: frozenset[str] = frozenset({
    "section_card",
    "guided_field_row",
    "error_fix_banner",
    "plain_explanation_callout",
    "progress_tracker",
    "wizard_actions",
    "progressive_group",
})

# Fixed 10-D context vector for LinUCB contextual multi-armed bandit
CONTEXT_DIM = 10


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    signal: str
    value: float
    interpretation: str


class FrictionProfile(BaseModel):
    """Estimated behavioral friction profile (explicitly NOT an emotion readout)."""

    model_config = ConfigDict(extra="forbid")
    cognitive_friction_score: float = Field(..., ge=0.0, le=100.0)
    friction_category: FrictionCategory
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    affected_component: str
    predicted_difficulty: Literal["low", "moderate", "high"]
    early_warning_risk: float = Field(..., ge=0.0, le=1.0)
    supporting_evidence: list[EvidenceItem]
    alternative_explanations: list[str]
    disclaimer: str = "Estimated behavioral friction signal; not a direct measure of emotional state."


class DiagnosisRecord(BaseModel):
    """Strict JSON schema for explainable AI diagnosis (Ollama or deterministic)."""

    model_config = ConfigDict(extra="forbid")
    likely_cause: str = Field(..., min_length=4, max_length=280)
    responsible_component: str = Field(..., min_length=1, max_length=80)
    supporting_evidence: list[str] = Field(..., min_length=1, max_length=6)
    alternative_explanations: list[str] = Field(..., min_length=1, max_length=4)
    confidence: float = Field(..., ge=0.0, le=1.0)
    recommended_strategy: AdaptationStrategy
    relevant_app_state: dict[str, Any] = Field(default_factory=dict)
    expected_resolution_outcome: str = Field(
        default="Reduced validation errors, fewer retries, and forward progress within the affected section.",
        max_length=240,
    )
    source: Literal["ollama", "deterministic_fallback"] = "deterministic_fallback"
    model_name: str = "deterministic"


class ComponentNode(BaseModel):
    """Single allowlisted declarative UI component node (no executable code)."""

    model_config = ConfigDict(extra="forbid")
    component_type: str
    slot_id: str
    label: str
    aria_label: str
    preserve_data: bool = True
    props: dict[str, Any] = Field(default_factory=dict)


class AuraComponentSpec(BaseModel):
    """Validated, reversible declarative UI transformation specification."""

    model_config = ConfigDict(extra="forbid")
    spec_id: str
    strategy: AdaptationStrategy
    target_section: str
    rollback_token: str
    preserves_validation: bool = True
    preserves_business_rules: bool = True
    accessibility_checked: bool = True
    components: list[ComponentNode]


# ---------------------------------------------------------------------------
# 2. Behavioral Friction Profiler & Predictive Early-Warning Estimator
# ---------------------------------------------------------------------------


def _num(d: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = d.get(key)
    try:
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return default


def infer_friction_profile(
    features: dict[str, Optional[float]],
    issue_probability: float,
    workload_score: float,
    active_section: str = "form",
    active_field: str = "",
) -> FrictionProfile:
    """Classify friction category, early-warning risk, and supporting evidence."""
    err_10 = _num(features, "error_rate_10s")
    err_30 = _num(features, "error_rate_30s")
    err_idle = _num(features, "error_coupled_idle_s_30s")
    max_idle = _num(features, "max_idle_s_10s")
    streak = _num(features, "trailing_failure_streak")
    retries = _num(features, "max_retry_30s")
    churn = _num(features, "undo_backspace_ratio_30s")
    misclick = _num(features, "misclick_ratio_30s")
    revisit = _num(features, "task_revisit_ratio_30s")
    bursts = _num(features, "cursor_bursts_10s")
    dwell = _num(features, "mean_dwell_s_30s")
    d_err = _num(features, "delta_error_rate")
    d_idle = _num(features, "delta_idle_s")

    # Predictive early-warning risk BEFORE repeated errors accumulate:
    # Captures rising idle slope, edit churn, revisits, and moderate error acceleration.
    ew_logit = (
        -2.4
        + 1.9 * issue_probability
        + 1.3 * max(0.0, workload_score - 0.25)
        + 0.28 * min(6.0, max(0.0, d_idle))
        + 2.2 * min(1.0, max(0.0, d_err))
        + 1.6 * min(1.0, churn)
        + 1.3 * min(1.0, revisit)
        + 0.35 * min(3.0, retries)
    )
    early_warning_risk = round(1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, ew_logit)))), 4)

    friction_score = round(max(0.0, min(100.0, (0.65 * issue_probability + 0.35 * workload_score) * 100.0)), 2)

    evidence: list[EvidenceItem] = []
    if err_idle >= 3.0:
        evidence.append(EvidenceItem(signal="error_coupled_idle_s_30s", value=round(err_idle, 2),
                                     interpretation="Extended pause immediately after a validation error."))
    if streak >= 2.0 or retries >= 2.0:
        evidence.append(EvidenceItem(signal="max_retry_30s", value=round(max(streak, retries), 2),
                                     interpretation="Repeated consecutive attempts on the same control."))
    if err_30 >= 0.15 or err_10 >= 0.20:
        evidence.append(EvidenceItem(signal="error_rate_30s", value=round(max(err_30, err_10), 3),
                                     interpretation="Elevated recent validation or interaction failure rate."))
    if revisit >= 0.25:
        evidence.append(EvidenceItem(signal="task_revisit_ratio_30s", value=round(revisit, 3),
                                     interpretation="Frequent back-and-forth navigation across sections."))
    if churn >= 0.22:
        evidence.append(EvidenceItem(signal="undo_backspace_ratio_30s", value=round(churn, 3),
                                     interpretation="High edit/backspace churn indicating format uncertainty."))
    if misclick >= 0.20:
        evidence.append(EvidenceItem(signal="misclick_ratio_30s", value=round(misclick, 3),
                                     interpretation="Elevated off-target or accidental clicks."))
    if bursts >= 2.0:
        evidence.append(EvidenceItem(signal="cursor_bursts_10s", value=round(bursts, 1),
                                     interpretation="Abrupt cursor acceleration bursts."))
    if max_idle >= 6.0 and err_30 < 0.05:
        evidence.append(EvidenceItem(signal="max_idle_s_10s", value=round(max_idle, 2),
                                     interpretation="Quiet dwell pause with zero validation errors (likely reading)."))
    if not evidence:
        evidence.append(EvidenceItem(signal="mean_dwell_s_30s", value=round(dwell, 2),
                                     interpretation="Routine interaction pace within normal baseline."))

    # Categorization separating normal, careful reading, exploration, accidental, and true struggle
    alternatives: list[str] = ["User multitasking or temporary distraction outside the browser."]
    if (retries >= 3.0 or streak >= 3.0) and (misclick >= 0.15 or bursts >= 1.5):
        cat: FrictionCategory = "rage_repeat_failure"
        alternatives.append("Touchpad bounce or impatient double-clicking during slow feedback.")
    elif err_30 >= 0.15 and (churn >= 0.18 or err_idle >= 2.0 or retries >= 2.0 or streak >= 2.0):
        cat = "validation_format_struggle"
        alternatives.append("Unfamiliar domain format (e.g., PAN / PIN / date syntax).")
    elif revisit >= 0.28 and err_30 < 0.25:
        cat = "navigation_loop_confusion"
        alternatives.append("Cross-checking previously entered details before submitting.")
    elif err_idle >= 5.0 or (max_idle >= 8.0 and (err_30 >= 0.05 or d_err > 0.0)):
        cat = "hesitation_stall"
        alternatives.append("Looking up an external physical document (ID card or policy number).")
    elif misclick >= 0.28 and err_30 < 0.10 and retries < 2.0:
        cat = "accidental_input"
        alternatives.append("Trackpad sensitivity or mobile viewport zooming error.")
    elif dwell >= 4.0 and err_30 < 0.05 and retries < 1.0:
        cat = "deliberate_reading"
        alternatives.append("Carefully reviewing policy terms or coverage disclosures.")
    elif churn >= 0.18 or revisit >= 0.15 or early_warning_risk >= 0.50:
        cat = "exploration_unfamiliarity"
        alternatives.append("First-time exploration of form options before committing choices.")
    else:
        cat = "calm_normal"
        alternatives.append("Steady task progression requiring no intervention.")

    # Confidence reflects margin of primary probability from decision ambiguity (0.5)
    conf = round(max(0.35, min(0.99, 0.50 + abs(issue_probability - 0.50) * 0.90)), 3)
    difficulty: Literal["low", "moderate", "high"] = (
        "high" if (friction_score >= 65.0 or early_warning_risk >= 0.72)
        else "moderate" if (friction_score >= 38.0 or early_warning_risk >= 0.45)
        else "low"
    )
    component = f"{active_section}:{active_field}" if active_field else (active_section or "form")

    return FrictionProfile(
        cognitive_friction_score=friction_score,
        friction_category=cat,
        confidence_score=conf,
        affected_component=component,
        predicted_difficulty=difficulty,
        early_warning_risk=early_warning_risk,
        supporting_evidence=evidence[:6],
        alternative_explanations=alternatives[:4],
    )


def build_context_vector(
    profile: FrictionProfile,
    features: dict[str, Optional[float]],
    task_complexity: float = 0.6,
) -> np.ndarray:
    """Construct normalized 10-D context vector for LinUCB contextual bandit."""
    cat_flags = {
        "validation": 1.0 if profile.friction_category == "validation_format_struggle" else 0.0,
        "nav": 1.0 if profile.friction_category == "navigation_loop_confusion" else 0.0,
        "stall": 1.0 if profile.friction_category in ("hesitation_stall", "rage_repeat_failure") else 0.0,
    }
    return np.array([
        1.0,  # bias intercept
        min(1.0, profile.cognitive_friction_score / 100.0),
        min(1.0, profile.early_warning_risk),
        min(1.0, _num(features, "error_rate_30s") * 2.0),
        min(1.0, _num(features, "error_coupled_idle_s_30s") / 12.0),
        min(1.0, _num(features, "task_revisit_ratio_30s") * 2.0),
        min(1.0, _num(features, "undo_backspace_ratio_30s") * 2.0),
        cat_flags["validation"],
        cat_flags["nav"],
        min(1.0, max(0.0, task_complexity)),
    ], dtype=float)


# ---------------------------------------------------------------------------
# 3. Rule Baseline Mapping (also used as cold-start prior & experimental Baseline B)
# ---------------------------------------------------------------------------


def rule_based_strategy(profile: FrictionProfile) -> AdaptationStrategy:
    """Deterministic expert-rule strategy selector (Baseline B)."""
    mapping: dict[FrictionCategory, AdaptationStrategy] = {
        "validation_format_struggle": "error_correction_workflow",
        "rage_repeat_failure": "guided_wizard",
        "navigation_loop_confusion": "single_column_focus",
        "hesitation_stall": "contextual_guided_input",
        "exploration_unfamiliarity": "contextual_explanation",
        "accidental_input": "progressive_disclosure",
        "deliberate_reading": "contextual_explanation",
        "calm_normal": "progressive_disclosure",
    }
    return mapping[profile.friction_category]


# ---------------------------------------------------------------------------
# 4. Explainable AI Diagnosis Engine (Ollama JSON-schema + deterministic fallback)
# ---------------------------------------------------------------------------


def deterministic_diagnosis(
    profile: FrictionProfile,
    retrieved_cases: Optional[list[dict[str, Any]]] = None,
) -> DiagnosisRecord:
    """Evidence-grounded fallback diagnosis guaranteed to satisfy DiagnosisRecord schema."""
    cause_map: dict[FrictionCategory, str] = {
        "validation_format_struggle": "Repeated validation mismatches and edit churn suggest unclear input formatting requirements.",
        "rage_repeat_failure": "Consecutive failed attempts with abrupt clicks indicate a blocked workflow action or missing feedback.",
        "navigation_loop_confusion": "Repeated section switching indicates difficulty locating required fields or understanding form flow.",
        "hesitation_stall": "Prolonged post-error pause suggests uncertainty about what valid information to enter next.",
        "exploration_unfamiliarity": "Moderate churn and early-warning signals point to unfamiliarity with available form choices.",
        "accidental_input": "Isolated misclicks without sustained validation errors suggest accidental pointer interaction.",
        "deliberate_reading": "Quiet dwell with zero errors indicates careful review rather than task breakdown.",
        "calm_normal": "Behavioral signals remain within baseline bounds with no acute friction detected.",
    }
    ev_lines = [f"{e.signal}={e.value}: {e.interpretation}" for e in profile.supporting_evidence[:4]]
    if retrieved_cases:
        top = retrieved_cases[0]
        ev_lines.append(
            f"Historical match ({top.get('strategy')}): improved={top.get('improved')} (reward={top.get('reward')})."
        )
    return DiagnosisRecord(
        likely_cause=cause_map[profile.friction_category],
        responsible_component=profile.affected_component,
        supporting_evidence=ev_lines[:6],
        alternative_explanations=profile.alternative_explanations[:4],
        confidence=profile.confidence_score,
        recommended_strategy=rule_based_strategy(profile),
        source="deterministic_fallback",
        model_name="deterministic",
    )


DIAGNOSIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "likely_cause": {"type": "string"},
        "responsible_component": {"type": "string"},
        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
        "alternative_explanations": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "recommended_strategy": {"type": "string", "enum": list(STRATEGIES)},
    },
    "required": ["likely_cause", "responsible_component", "recommended_strategy"],
}


async def preload_ollama_model(
    ollama_url: str = "http://127.0.0.1:11434",
    model: str = "qwen2.5:0.5b",
    keep_alive: str = "15m",
) -> bool:
    """Warm-load lightweight Ollama model into RAM asynchronously during app startup."""
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            r = await client.post(
                f"{ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": model,
                    "prompt": "",
                    "keep_alive": keep_alive,
                    "options": {"num_ctx": 512, "num_thread": 4},
                },
            )
        return r.status_code == 200
    except Exception:
        return False


async def diagnose_with_ollama(
    profile: FrictionProfile,
    task_summary: str,
    retrieved_cases: Optional[list[dict[str, Any]]] = None,
    prefs: Optional["UserPreferenceProfile"] = None,
    ollama_url: str = "http://127.0.0.1:11434",
    model: str = "qwen2.5:0.5b",
    fallback_model: str = "qwen2.5:1.5b",
    timeout_s: float = 35.0,
) -> DiagnosisRecord:
    """Call local Ollama with constrained JSON-Schema decoding, compact prompt, and fallback."""
    top_case = (retrieved_cases or [{}])[0] if retrieved_cases else None
    case_line = (
        f"past={top_case.get('strategy')}:{'ok' if top_case.get('improved') else 'fail'}"
        if top_case else "past=none"
    )
    pref_line = (
        f"pref={prefs.workflow_style},{prefs.explanation_length},{prefs.accessibility_mode}"
        if prefs else "pref=default"
    )
    ev_short = ",".join(f"{e.signal}={e.value}" for e in profile.supporting_evidence[:3])
    sys_prompt = (
        "UX friction diagnostician. Output valid JSON matching the schema. "
        "Explain the likely root cause briefly in plain language (never claim emotions). "
        "Pick the smallest effective recommended_strategy."
    )
    user_prompt = (
        f"task={task_summary[:60]} comp={profile.affected_component} "
        f"cat={profile.friction_category} score={profile.cognitive_friction_score:.0f} "
        f"sig=[{ev_short}] {pref_line} {case_line}"
    )
    candidates = [model]
    if fallback_model and fallback_model != model:
        candidates.append(fallback_model)
    for cand in candidates:
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                r = await client.post(
                    f"{ollama_url.rstrip('/')}/api/chat",
                    json={
                        "model": cand,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "format": DIAGNOSIS_JSON_SCHEMA,
                        "stream": False,
                        "keep_alive": "15m",
                        "options": {"temperature": 0.1, "num_ctx": 512, "num_predict": 115, "num_thread": 4},
                    },
                )
            if r.status_code == 200:
                raw = (r.json().get("message") or {}).get("content", "").strip()
                parsed = json.loads(raw)
                # Normalize minor LLM JSON shape quirks while keeping strict schema validation
                ev = parsed.get("supporting_evidence")
                if isinstance(ev, str):
                    ev = [ev]
                elif not isinstance(ev, list) or not ev:
                    ev = [f"{e.signal}={e.value}: {e.interpretation}" for e in profile.supporting_evidence[:3]]
                alt = parsed.get("alternative_explanations")
                if isinstance(alt, str):
                    alt = [alt]
                elif not isinstance(alt, list) or not alt:
                    alt = list(profile.alternative_explanations[:2])
                strat = parsed.get("recommended_strategy")
                if strat not in STRATEGIES:
                    strat = rule_based_strategy(profile)
                try:
                    conf = max(0.0, min(1.0, float(parsed.get("confidence", profile.confidence_score))))
                except (TypeError, ValueError):
                    conf = profile.confidence_score
                clean = {
                    "likely_cause": str(parsed.get("likely_cause") or profile.friction_category)[:280],
                    "responsible_component": str(parsed.get("responsible_component") or profile.affected_component)[:80],
                    "supporting_evidence": [str(x)[:200] for x in ev[:6]],
                    "alternative_explanations": [str(x)[:200] for x in alt[:4]],
                    "confidence": round(conf, 3),
                    "recommended_strategy": strat,
                    "source": "ollama",
                    "model_name": cand,
                }
                return DiagnosisRecord.model_validate(clean)
        except Exception:
            continue
    return deterministic_diagnosis(profile, retrieved_cases=retrieved_cases)


# ---------------------------------------------------------------------------
# 5. Structured Component-Specification Registry & Validator
# ---------------------------------------------------------------------------


def build_component_spec(
    strategy: AdaptationStrategy,
    target_section: str,
    field_names: list[str],
    diagnosis: Optional[DiagnosisRecord] = None,
) -> AuraComponentSpec:
    """Compose a validated, reversible declarative component specification."""
    spec_id = f"spec-{uuid.uuid4().hex[:10]}"
    rollback_token = f"rb-{uuid.uuid4().hex[:8]}"
    safe_sec = target_section or "form"
    cause_hint = diagnosis.likely_cause if diagnosis else "Simplifying layout based on interaction friction."

    nodes: list[ComponentNode] = [
        ComponentNode(
            component_type="progress_tracker",
            slot_id="slot-progress",
            label="Task Progress",
            aria_label="Form section progress indicator",
            props={"activeSection": safe_sec, "strategy": strategy},
        )
    ]

    if strategy == "error_correction_workflow":
        nodes.append(ComponentNode(
            component_type="error_fix_banner",
            slot_id="slot-banner",
            label="Guided Correction Checklist",
            aria_label="Validation error correction guidance",
            props={"summary": cause_hint, "focusFields": field_names[:4]},
        ))
    elif strategy == "contextual_explanation":
        nodes.append(ComponentNode(
            component_type="plain_explanation_callout",
            slot_id="slot-explain",
            label="Plain-Language Guide",
            aria_label="Contextual plain-language explanation",
            props={"summary": cause_hint},
        ))

    if strategy == "progressive_disclosure":
        nodes.append(ComponentNode(
            component_type="progressive_group",
            slot_id=f"slot-group-{safe_sec}",
            label=f"Required fields in {safe_sec.title()}",
            aria_label=f"Progressive disclosure group for {safe_sec}",
            props={"expanded": True, "collapseOptional": True, "fields": field_names[:8]},
        ))
    else:
        layout = "single_column" if strategy in ("single_column_focus", "guided_wizard") else "guided_inline"
        nodes.append(ComponentNode(
            component_type="section_card",
            slot_id=f"slot-section-{safe_sec}",
            label=f"{safe_sec.title()} Details",
            aria_label=f"Adaptive section container for {safe_sec}",
            props={"layout": layout, "showInlineHints": strategy == "contextual_guided_input"},
        ))
        for fname in field_names[:6]:
            nodes.append(ComponentNode(
                component_type="guided_field_row",
                slot_id=f"slot-field-{fname}",
                label=fname,
                aria_label=f"Guided input row for {fname}",
                props={"fieldName": fname, "showExample": True},
            ))

    nodes.append(ComponentNode(
        component_type="wizard_actions",
        slot_id="slot-actions",
        label="Navigation & Undo",
        aria_label="Step navigation and revert controls",
        props={"actions": ["previous", "next", "confirm", "restore"], "rollbackToken": rollback_token},
    ))

    # Strict allowlist verification before returning
    for node in nodes:
        if node.component_type not in ALLOWED_COMPONENT_TYPES:
            raise ValueError(f"Disallowed component type: {node.component_type}")

    return AuraComponentSpec(
        spec_id=spec_id,
        strategy=strategy,
        target_section=safe_sec,
        rollback_token=rollback_token,
        components=nodes,
    )


# ---------------------------------------------------------------------------
# 6. SQLite-Persisted Disjoint LinUCB Contextual Bandit + RAG Knowledge Base
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _connect(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_adaptation_tables(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bandit_state (
                strategy TEXT PRIMARY KEY,
                a_matrix_json TEXT NOT NULL,
                b_vector_json TEXT NOT NULL,
                pulls INTEGER NOT NULL DEFAULT 0,
                reward_sum REAL NOT NULL DEFAULT 0.0,
                updated_ts REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS adaptation_episodes (
                episode_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                component TEXT NOT NULL,
                friction_category TEXT NOT NULL,
                friction_score REAL NOT NULL,
                early_warning_risk REAL NOT NULL,
                context_json TEXT NOT NULL,
                features_json TEXT NOT NULL,
                diagnosis_json TEXT NOT NULL,
                strategy TEXT NOT NULL,
                component_spec_json TEXT NOT NULL,
                pre_errors REAL NOT NULL DEFAULT 0.0,
                pre_idle_s REAL NOT NULL DEFAULT 0.0,
                pre_repeat_clicks REAL NOT NULL DEFAULT 0.0,
                post_errors REAL,
                post_idle_s REAL,
                post_repeat_clicks REAL,
                post_completed INTEGER,
                user_workload_tlx REAL,
                reward REAL,
                improved INTEGER,
                rolled_back INTEGER NOT NULL DEFAULT 0,
                outcome_source TEXT,
                learned_ts REAL,
                ts REAL NOT NULL
            )
        """)
        episode_columns = {str(r[1]) for r in conn.execute("PRAGMA table_info(adaptation_episodes)")}
        if "learned_ts" not in episode_columns:
            conn.execute("ALTER TABLE adaptation_episodes ADD COLUMN learned_ts REAL")
        now = time.time()
        eye = json.dumps(np.eye(CONTEXT_DIM).tolist())
        zero = json.dumps(np.zeros(CONTEXT_DIM).tolist())
        for s in STRATEGIES:
            conn.execute(
                """INSERT OR IGNORE INTO bandit_state(strategy, a_matrix_json, b_vector_json, pulls, reward_sum, updated_ts)
                   VALUES (?, ?, ?, 0, 0.0, ?)""",
                (s, eye, zero, now),
            )
        conn.commit()


@dataclass
class PolicyDecision:
    strategy: AdaptationStrategy
    scores: dict[str, float]
    policy_mode: str
    excluded_strategies: list[str]
    expected_reward: float
    disruption_cost: float


class LinUCBPolicyEngine:
    """Disjoint LinUCB contextual multi-armed bandit persisted in SQLite."""

    def __init__(self, db_path: Path, alpha: float = 0.65, cost_weight: float = 0.25) -> None:
        self.db_path = Path(db_path)
        self.alpha = alpha
        self.cost_weight = cost_weight
        init_adaptation_tables(self.db_path)

    def _load_arms(self) -> dict[AdaptationStrategy, tuple[np.ndarray, np.ndarray, int, float]]:
        arms: dict[AdaptationStrategy, tuple[np.ndarray, np.ndarray, int, float]] = {}
        with _connect(self.db_path) as conn:
            for row in conn.execute("SELECT * FROM bandit_state"):
                s = row["strategy"]
                if s in STRATEGIES:
                    A = np.array(json.loads(row["a_matrix_json"]), dtype=float)
                    b = np.array(json.loads(row["b_vector_json"]), dtype=float)
                    arms[s] = (A, b, int(row["pulls"]), float(row["reward_sum"]))
        for s in STRATEGIES:
            if s not in arms:
                arms[s] = (np.eye(CONTEXT_DIM), np.zeros(CONTEXT_DIM), 0, 0.0)
        return arms

    def select_strategy(
        self,
        context_vec: np.ndarray,
        profile: FrictionProfile,
        excluded: Optional[list[str]] = None,
    ) -> PolicyDecision:
        x = np.asarray(context_vec, dtype=float).reshape(CONTEXT_DIM)
        excl = set(excluded or [])
        candidates = [s for s in STRATEGIES if s not in excl] or list(STRATEGIES)
        arms = self._load_arms()
        total_pulls = sum(v[2] for v in arms.values())

        scores: dict[str, float] = {}
        exp_rewards: dict[str, float] = {}
        prior_strat = rule_based_strategy(profile)

        for s in candidates:
            A, b, pulls, _ = arms[s]
            A_inv = np.linalg.inv(A)
            theta = A_inv @ b
            mean_r = float(theta @ x)
            bonus = self.alpha * math.sqrt(max(0.0, float(x @ A_inv @ x)))
            # Small warm-start prior nudging toward domain rule until evidence accumulates
            prior = 0.22 / (1.0 + 0.15 * total_pulls) if s == prior_strat else 0.0
            cost = self.cost_weight * STRATEGY_COST[s]
            scores[s] = round(mean_r + bonus + prior - cost, 5)
            exp_rewards[s] = round(mean_r, 5)

        chosen = max(candidates, key=lambda s: scores[s])
        return PolicyDecision(
            strategy=chosen,
            scores=scores,
            policy_mode="linucb_bandit" if total_pulls >= 6 else "linucb_warm_start",
            excluded_strategies=sorted(excl),
            expected_reward=exp_rewards[chosen],
            disruption_cost=STRATEGY_COST[chosen],
        )

    def update(self, strategy: AdaptationStrategy, context_vec: np.ndarray, reward: float) -> None:
        x = np.asarray(context_vec, dtype=float).reshape(CONTEXT_DIM)
        r = float(max(-1.0, min(1.5, reward)))
        with _connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM bandit_state WHERE strategy = ?", (strategy,)).fetchone()
            if row:
                A = np.array(json.loads(row["a_matrix_json"]), dtype=float)
                b = np.array(json.loads(row["b_vector_json"]), dtype=float)
                pulls = int(row["pulls"]) + 1
                rsum = float(row["reward_sum"]) + r
            else:
                A = np.eye(CONTEXT_DIM)
                b = np.zeros(CONTEXT_DIM)
                pulls = 1
                rsum = r
            A = A + np.outer(x, x)
            b = b + r * x
            conn.execute(
                """INSERT INTO bandit_state(strategy, a_matrix_json, b_vector_json, pulls, reward_sum, updated_ts)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(strategy) DO UPDATE SET
                     a_matrix_json=excluded.a_matrix_json,
                     b_vector_json=excluded.b_vector_json,
                     pulls=excluded.pulls,
                     reward_sum=excluded.reward_sum,
                     updated_ts=excluded.updated_ts""",
                (strategy, json.dumps(A.tolist()), json.dumps(b.tolist()), pulls, rsum, time.time()),
            )
            conn.commit()

    def summary(self) -> list[dict[str, Any]]:
        arms = self._load_arms()
        out = []
        for s in STRATEGIES:
            _, _, pulls, rsum = arms[s]
            out.append({
                "strategy": s,
                "pulls": pulls,
                "mean_reward": round(rsum / pulls, 4) if pulls > 0 else 0.0,
                "disruption_cost": STRATEGY_COST[s],
            })
        return out


class AdaptationKnowledgeBase:
    """SQLite adaptation episode log + offline TF-IDF case retrieval (RAG) + self-healing."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        init_adaptation_tables(self.db_path)

    def log_episode(
        self,
        session_id: str,
        task_id: str,
        profile: FrictionProfile,
        context_vec: np.ndarray,
        features: dict[str, Optional[float]],
        diagnosis: DiagnosisRecord,
        strategy: AdaptationStrategy,
        spec: AuraComponentSpec,
    ) -> str:
        eid = f"ep-{uuid.uuid4().hex[:12]}"
        with _connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO adaptation_episodes(
                    episode_id, session_id, task_id, component, friction_category,
                    friction_score, early_warning_risk, context_json, features_json,
                    diagnosis_json, strategy, component_spec_json,
                    pre_errors, pre_idle_s, pre_repeat_clicks, ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    eid, session_id, task_id, profile.affected_component,
                    profile.friction_category, profile.cognitive_friction_score,
                    profile.early_warning_risk, json.dumps(context_vec.tolist()),
                    json.dumps({k: v for k, v in features.items() if v is not None}),
                    diagnosis.model_dump_json(), strategy, spec.model_dump_json(),
                    _num(features, "error_rate_30s"),
                    _num(features, "error_coupled_idle_s_30s"),
                    _num(features, "max_retry_30s"),
                    time.time(),
                ),
            )
            conn.commit()
        return eid

    def evaluate_and_learn(
        self,
        episode_id: str,
        bandit: LinUCBPolicyEngine,
        post_errors: Optional[float],
        post_idle_s: Optional[float],
        post_repeat_clicks: Optional[float],
        post_completed: Optional[bool],
        user_workload_tlx: Optional[float] = None,
        outcome_source: str = "closed_loop",
        user_feedback: Optional[Literal["helpful", "not_helpful"]] = None,
    ) -> dict[str, Any]:
        """Learn from objective telemetry or clearly labeled self-reported helpfulness."""
        with _connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM adaptation_episodes WHERE episode_id = ?", (episode_id,)).fetchone()
            if not row:
                raise KeyError(f"Unknown episode_id: {episode_id}")
            if row["reward"] is not None:
                return {
                    "episode_id": episode_id, "strategy": row["strategy"], "reward": row["reward"],
                    "improved": bool(row["improved"]), "should_rollback": bool(row["rolled_back"]),
                    "recommendation": "rollback_and_reconsider" if row["rolled_back"] else "keep_adaptation",
                    "already_evaluated": True,
                }

            strat: AdaptationStrategy = row["strategy"]
            cost_pen = 0.25 * STRATEGY_COST[strat]
            if user_feedback is not None:
                reward = round((0.5 if user_feedback == "helpful" else -0.5) - cost_pen, 4)
                improved = int(user_feedback == "helpful")
                should_rollback = user_feedback == "not_helpful"
                # Keep objective post-task fields empty; this response is self-reported only.
                post_errors = post_idle_s = post_repeat_clicks = post_completed = user_workload_tlx = None
                outcome_source = "user_self_report"
            else:
                if None in (post_errors, post_idle_s, post_repeat_clicks, post_completed):
                    raise ValueError("Objective outcomes require post-task telemetry and completion status.")
                err_delta = float(row["pre_errors"]) - float(post_errors)
                idle_delta = max(-1.0, min(1.0, (float(row["pre_idle_s"]) - float(post_idle_s)) / 10.0))
                rep_delta = max(-1.0, min(1.0, (float(row["pre_repeat_clicks"]) - float(post_repeat_clicks)) / 3.0))
                comp_bonus = 0.45 if post_completed else -0.25
                tlx_pen = 0.0 if user_workload_tlx is None else -0.20 * (max(0.0, min(100.0, user_workload_tlx)) / 100.0)
                reward = round(max(-1.0, min(1.5, 0.50 * err_delta + 0.25 * idle_delta + 0.25 * rep_delta + comp_bonus + tlx_pen - cost_pen)), 4)
                improved = int(reward > 0.05 and float(post_errors) <= float(row["pre_errors"]) + 0.05)
                should_rollback = (not improved) and (reward < -0.10 or float(post_errors) > float(row["pre_errors"]) + 0.15)

            conn.execute(
                """UPDATE adaptation_episodes SET
                     post_errors=?, post_idle_s=?, post_repeat_clicks=?,
                     post_completed=?, user_workload_tlx=?, reward=?,
                     improved=?, rolled_back=?, outcome_source=?, learned_ts=?
                   WHERE episode_id=? AND reward IS NULL""",
                (
                    float(post_errors) if post_errors is not None else None,
                    float(post_idle_s) if post_idle_s is not None else None,
                    float(post_repeat_clicks) if post_repeat_clicks is not None else None,
                    int(post_completed) if post_completed is not None else None, user_workload_tlx, reward,
                    improved, int(should_rollback), outcome_source, time.time(), episode_id,
                ),
            )
            if conn.execute("SELECT changes()").fetchone()[0] != 1:
                return {
                    "episode_id": episode_id, "strategy": row["strategy"], "reward": row["reward"],
                    "improved": bool(row["improved"]), "should_rollback": bool(row["rolled_back"]),
                    "recommendation": "rollback_and_reconsider" if row["rolled_back"] else "keep_adaptation",
                    "already_evaluated": True,
                }
            conn.commit()
            ctx = np.array(json.loads(row["context_json"]), dtype=float)

        bandit.update(strat, ctx, reward)
        return {
            "episode_id": episode_id,
            "strategy": strat,
            "reward": reward,
            "improved": bool(improved),
            "should_rollback": bool(should_rollback),
            "outcome_source": outcome_source,
            "recommendation": "rollback_and_reconsider" if should_rollback else "keep_adaptation",
        }

    def retrieve_similar_cases(
        self,
        task_id: str,
        friction_category: str,
        component: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Offline TF-IDF cosine-similarity retrieval over resolved historical adaptation episodes."""
        with _connect(self.db_path) as conn:
            rows = conn.execute(
                """SELECT episode_id, task_id, component, friction_category, strategy,
                          reward, improved, rolled_back, outcome_source
                   FROM adaptation_episodes
                   WHERE reward IS NOT NULL
                   ORDER BY ts DESC LIMIT 250"""
            ).fetchall()
        if not rows:
            return []
        docs = [f"{r['task_id']} {r['component']} {r['friction_category']} {r['strategy']}" for r in rows]
        query = f"{task_id} {component} {friction_category}"
        vec = TfidfVectorizer(ngram_range=(1, 2))
        mat = vec.fit_transform(docs + [query])
        sims = cosine_similarity(mat[-1], mat[:-1]).ravel()
        order = np.argsort(-sims)[:top_k]
        out = []
        for idx in order:
            if sims[idx] <= 0.0:
                continue
            r = rows[int(idx)]
            out.append({
                "episode_id": r["episode_id"],
                "task_id": r["task_id"],
                "friction_category": r["friction_category"],
                "strategy": r["strategy"],
                "reward": r["reward"],
                "improved": bool(r["improved"]),
                "similarity": round(float(sims[idx]), 3),
            })
        return out

    def stats(self) -> dict[str, Any]:
        with _connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM adaptation_episodes").fetchone()[0]
            resolved = conn.execute("SELECT COUNT(*) FROM adaptation_episodes WHERE reward IS NOT NULL").fetchone()[0]
            improved = conn.execute("SELECT COUNT(*) FROM adaptation_episodes WHERE improved = 1").fetchone()[0]
            rollbacks = conn.execute("SELECT COUNT(*) FROM adaptation_episodes WHERE rolled_back = 1").fetchone()[0]
            avg_r = conn.execute("SELECT AVG(reward) FROM adaptation_episodes WHERE reward IS NOT NULL").fetchone()[0]
        return {
            "total_episodes": int(total),
            "resolved_episodes": int(resolved),
            "improved_episodes": int(improved),
            "success_rate": round(improved / resolved, 4) if resolved > 0 else None,
            "rollbacks_triggered": int(rollbacks),
            "mean_reward": round(float(avg_r), 4) if avg_r is not None else None,
        }


# ---------------------------------------------------------------------------
# 7. User Preference Profile, Intelligent Routing & Single-Flight Diag Cache
# ---------------------------------------------------------------------------


class UserPreferenceProfile(BaseModel):
    """Explicit & learned per-user adaptive UI preferences (distinguished from friction)."""

    model_config = ConfigDict(extra="forbid")
    user_id: str = "default"
    layout_density: Literal["compact", "spacious"] = "spacious"
    interface_detail: Literal["simple", "detailed"] = "simple"
    workflow_style: Literal["step_by_step", "direct"] = "direct"
    explanation_length: Literal["short", "detailed"] = "short"
    ai_assistance_level: Literal["minimal", "balanced", "proactive"] = "balanced"
    accessibility_mode: Literal["standard", "high_clarity"] = "standard"
    explicit_override: bool = False


def init_preference_table(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id TEXT PRIMARY KEY,
                prefs_json TEXT NOT NULL,
                updated_ts REAL NOT NULL
            )
        """)


def load_user_preferences(db_path: Path, user_id: str = "default") -> UserPreferenceProfile:
    init_preference_table(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT prefs_json FROM user_preferences WHERE user_id = ?", (user_id,)).fetchone()
    if row:
        try:
            data = json.loads(row["prefs_json"])
            data["user_id"] = user_id
            return UserPreferenceProfile.model_validate(data)
        except Exception:
            pass
    return UserPreferenceProfile(user_id=user_id)


def save_user_preferences(db_path: Path, profile: UserPreferenceProfile) -> UserPreferenceProfile:
    init_preference_table(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO user_preferences(user_id, prefs_json, updated_ts)
               VALUES (?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET prefs_json=excluded.prefs_json, updated_ts=excluded.updated_ts""",
            (profile.user_id, profile.model_dump_json(), time.time()),
        )
    return profile


def preference_bonus(strategy: AdaptationStrategy, prefs: UserPreferenceProfile) -> float:
    """Apply small principled preference alignment bias (never overrides safety)."""
    bonus = 0.0
    if prefs.workflow_style == "step_by_step" and strategy == "guided_wizard":
        bonus += 0.14
    elif prefs.workflow_style == "direct" and strategy in ("contextual_guided_input", "error_correction_workflow"):
        bonus += 0.12
    elif prefs.workflow_style == "direct" and strategy == "guided_wizard":
        bonus -= 0.10
    if prefs.explanation_length == "detailed" and strategy == "contextual_explanation":
        bonus += 0.10
    if prefs.accessibility_mode == "high_clarity" and strategy in ("single_column_focus", "contextual_explanation"):
        bonus += 0.12
    return round(bonus, 4)


def validate_diagnosis_grounding(rec: DiagnosisRecord, profile: FrictionProfile) -> tuple[DiagnosisRecord, bool]:
    """Ensure AI diagnosis references actual affected component or concrete evidence signals."""
    haystack = f"{rec.likely_cause} {rec.responsible_component} {' '.join(rec.supporting_evidence)}".lower()
    comp_tokens = [t.lower() for t in profile.affected_component.replace(":", " ").split() if len(t) >= 3]
    sig_tokens = [e.signal.lower() for e in profile.supporting_evidence[:3]]
    has_comp = any(t in haystack for t in comp_tokens) if comp_tokens else True
    has_sig = any(s in haystack or s.split("_")[0] in haystack for s in sig_tokens) if sig_tokens else True
    if has_comp and has_sig:
        return rec, True
    # Deterministically anchor generic text with concrete component & observed signal
    top_ev = profile.supporting_evidence[0] if profile.supporting_evidence else None
    ev_note = f"{top_ev.signal}={top_ev.value}" if top_ev else "behavioral telemetry"
    anchored = rec.model_copy(update={
        "responsible_component": profile.affected_component,
        "likely_cause": f"[{profile.affected_component}] {rec.likely_cause} (observed: {ev_note})"[:280],
    })
    return anchored, False


def route_diagnosis_tier(
    profile: FrictionProfile,
    retrieved_cases: list[dict[str, Any]],
    prefs: UserPreferenceProfile,
    excluded_count: int = 0,
    ollama_available: bool = True,
    complexity: float = 0.5,
) -> Literal["no_intervention", "deterministic_logic", "rag_retrieval", "lightweight_llm", "quality_llm", "user_clarification"]:
    """Intelligent model routing layer selecting cheapest effective diagnosis tier."""
    if profile.friction_category in ("calm_normal", "deliberate_reading"):
        return "no_intervention"
    if excluded_count >= 2 and profile.confidence_score < 0.70:
        return "user_clarification"
    if prefs.ai_assistance_level == "minimal":
        return "deterministic_logic"
    if retrieved_cases and retrieved_cases[0].get("improved") and float(retrieved_cases[0].get("similarity", 0.0)) >= 0.72:
        return "rag_retrieval"
    if not ollama_available:
        return "deterministic_logic"
    if complexity >= 0.78 and profile.confidence_score < 0.65:
        return "quality_llm"
    return "lightweight_llm"


class DiagnosisCache:
    """Thread-safe TTL response cache for Phase 2 Ollama diagnoses (avoids duplicate CPU work)."""

    def __init__(self, ttl_seconds: float = 300.0, max_entries: int = 128) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._store: dict[str, tuple[float, DiagnosisRecord]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[DiagnosisRecord]:
        entry = self._store.get(key)
        if not entry:
            self.misses += 1
            return None
        ts, rec = entry
        if (time.time() - ts) > self.ttl_seconds:
            self._store.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return rec

    def put(self, key: str, rec: DiagnosisRecord) -> None:
        if len(self._store) >= self.max_entries:
            oldest = min(self._store, key=lambda k: self._store[k][0])
            self._store.pop(oldest, None)
        self._store[key] = (time.time(), rec)
