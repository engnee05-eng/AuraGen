"""Unified Cognitive-Load ML Pipeline, Snapshot Classifier, and Proactive Trigger Engine.

Consolidates:
  1. Telemetry & Window schemas (`TelemetryEvent`, `WindowSample`)
  2. Leakage-free causal windowing (`extract_windows`, `windows_to_matrix`, `WINDOW_FEATURE_NAMES`)
  3. Public/JSONL/bootstrap dataset loaders (`load_public_workload_csv`, `load_tutortrace_*`, etc.)
  4. Subject-grouped LOSO / GroupKFold evaluation & calibration (`evaluate_subject_cv`, `train_pipeline`)
  5. Calibrated 14-feature snapshot fallback classifier (`predict_cognitive_load`, `load_cognitive_model`)
  6. Stateful dual-output proactive assistance trigger policy (`ProactiveTriggerEngine`, `TriggerConfig`)

Usage:
  python -B cognitive.py                    # Train HistGradientBoosting trigger bundle
  python -B cognitive.py --snapshot         # Train 14-feature snapshot classifier
  python -B cognitive.py --csv path.csv     # Train trigger bundle on public CSV
  python -B cognitive.py --jsonl path.jsonl # Train trigger bundle on production JSONL
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import threading
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Literal, Optional, Sequence

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = DATA_DIR
DEFAULT_BUNDLE_PATH = DATA_DIR / "cognitive_trigger_bundle.joblib"
BUNDLE_PATH = DEFAULT_BUNDLE_PATH
METADATA_PATH = DATA_DIR / "model_metadata.json"
DEFAULT_BOOTSTRAP_PATH = DATA_DIR / "bootstrap_telemetry.jsonl"
DEFAULT_TUTORTRACE_DIR = DATA_DIR / "public" / "tutortrace" / "window_level"
DATASET_PATH = DATA_DIR / "cognitive_load_dataset.csv"
MODEL_JOBLIB_PATH = DATA_DIR / "cognitive_load_model.joblib"
MODEL_META_PATH = DATA_DIR / "cognitive_load_model.json"


# ---------------------------------------------------------------------------
# 1. Telemetry & Window Pydantic Schemas
# ---------------------------------------------------------------------------

EventType = Literal[
    "focus",
    "input",
    "backspace",
    "click",
    "misclick",
    "validation_error",
    "idle_tick",
    "submit_attempt",
    "undo",
    "cursor_burst",
    "physio_sample",
]

RegimeType = Literal["normal", "deliberate", "genuine_struggle"]


class TelemetryEvent(BaseModel):
    """Single non-PII interaction or physiological telemetry sample."""

    model_config = ConfigDict(extra="ignore")

    user_id: str = Field(..., min_length=1, max_length=64)
    session_id: str = Field(..., min_length=1, max_length=64)
    timestamp: float = Field(..., ge=0.0, description="Seconds since epoch or session start.")
    task_id: str = Field(default="general", min_length=1, max_length=64)
    event_type: EventType
    error_flag: int = Field(default=0, ge=0, le=1)
    retry_count: int = Field(default=0, ge=0, le=100)
    idle_ms: float = Field(default=0.0, ge=0.0, le=300_000.0)
    dwell_ms: float = Field(default=0.0, ge=0.0, le=300_000.0)
    cursor_velocity: float = Field(default=0.0, ge=0.0, le=10_000.0)

    hr_bpm: Optional[float] = Field(default=None, ge=30.0, le=220.0)
    hrv_rmssd: Optional[float] = Field(default=None, ge=1.0, le=300.0)
    eda_us: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    gaze_fixation_ms: Optional[float] = Field(default=None, ge=0.0, le=10_000.0)
    saccade_rate: Optional[float] = Field(default=None, ge=0.0, le=30.0)

    workload_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    struggle_label: Optional[int] = Field(default=None, ge=0, le=1)
    regime: Optional[RegimeType] = None
    is_synthetic: bool = False

    @field_validator("user_id", "session_id", "task_id")
    @classmethod
    def _strip_ids(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Identifier cannot be blank")
        return cleaned


class WindowSample(BaseModel):
    """Aggregated causal time-window feature row ready for training or inference."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    session_id: str
    task_id: str
    window_end: float
    features: dict[str, Optional[float]]
    workload_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    struggle_label: Optional[int] = Field(default=None, ge=0, le=1)
    regime: Optional[RegimeType] = None
    is_synthetic: bool = False


# ---------------------------------------------------------------------------
# 2. Causal Zero-Leakage Rolling Window Feature Extraction
# ---------------------------------------------------------------------------

TASK_CATEGORY_MAP: dict[str, int] = {
    "policy": 0,
    "personal": 1,
    "employment": 2,
    "contact": 3,
    "kyc": 4,
}
DEFAULT_TASK_CATEGORY = 5

WINDOW_FEATURE_NAMES: list[str] = [
    "task_code",                  # 0: categorical feature (0..5)
    "error_rate_10s",             # 1: monotonic +1
    "error_rate_30s",             # 2: monotonic +1
    "trailing_failure_streak",    # 3: monotonic +1
    "max_retry_30s",              # 4: monotonic +1
    "max_idle_s_10s",             # 5: 0
    "error_coupled_idle_s_30s",   # 6: monotonic +1
    "undo_backspace_ratio_30s",   # 7: monotonic +1
    "misclick_ratio_30s",         # 8: monotonic +1
    "task_revisit_ratio_30s",     # 9: monotonic +1
    "action_velocity_10s",        # 10: 0
    "action_velocity_drop",       # 11: 0
    "cursor_bursts_10s",          # 12: 0
    "mean_cursor_velocity_10s",   # 13: 0 (NaN when missing)
    "mean_dwell_s_30s",           # 14: 0
    "cursor_vel_z_user",          # 15: 0 (NaN until warmed/missing)
    "hr_z_user",                  # 16: 0 (NaN when wearable absent)
    "hrv_z_user",                 # 17: 0 (NaN when wearable absent)
    "eda_z_user",                 # 18: 0 (NaN when wearable absent)
    "gaze_fixation_z_user",       # 19: 0 (NaN when gaze absent)
    "delta_error_rate",           # 20: 0
    "delta_idle_s",               # 21: 0
]

CATEGORICAL_FEATURE_INDICES: list[int] = [0]

MONOTONIC_CONSTRAINTS: list[int] = [
    0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]


def encode_task_id(task_id: str) -> float:
    return float(TASK_CATEGORY_MAP.get((task_id or "").strip().lower(), DEFAULT_TASK_CATEGORY))


@dataclass
class _RunningStats:
    """Welford online mean/variance for strictly causal per-user normalization."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def zscore_and_update(self, value: Optional[float], min_samples: int = 3, default_scale: float = 1.0) -> Optional[float]:
        if value is None or not np.isfinite(value):
            return None
        if self.count >= min_samples:
            var = self.m2 / max(1, self.count - 1)
            std = max(default_scale * 0.25, float(np.sqrt(max(0.0, var))))
            z = float(np.clip((value - self.mean) / std, -5.0, 5.0))
        else:
            z = None
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        return z


def _window_slice(events: Sequence[TelemetryEvent], start_t: float, end_t: float) -> list[TelemetryEvent]:
    return [e for e in events if start_t <= e.timestamp <= end_t]


def _trailing_streak(events: Sequence[TelemetryEvent]) -> int:
    streak = 0
    for e in reversed(events):
        if e.error_flag == 1 or e.event_type in ("validation_error", "misclick"):
            streak += 1
        elif e.event_type in ("input", "click", "focus") and e.error_flag == 0:
            break
    return streak


def _task_revisit_ratio(events: Sequence[TelemetryEvent]) -> float:
    if len(events) < 2:
        return 0.0
    seen: set[str] = set()
    transitions = 0
    revisits = 0
    prev_task = events[0].task_id
    seen.add(prev_task)
    for e in events[1:]:
        if e.task_id != prev_task:
            transitions += 1
            if e.task_id in seen:
                revisits += 1
            seen.add(e.task_id)
            prev_task = e.task_id
    return revisits / max(1, transitions)


def _mean_opt(vals: list[Optional[float]]) -> Optional[float]:
    clean = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else None


def _round_opt(val: Optional[float], ndigits: int = 4) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), ndigits)


def extract_windows(
    events: Sequence[TelemetryEvent],
    short_window_s: float = 10.0,
    long_window_s: float = 30.0,
    stride_s: float = 5.0,
    min_events_in_long: int = 2,
) -> list[WindowSample]:
    """Convert event sequences into causally-windowed, NaN-preserving samples."""
    by_session: dict[tuple[str, str], list[TelemetryEvent]] = defaultdict(list)
    for ev in events:
        by_session[(ev.user_id, ev.session_id)].append(ev)

    ordered_keys = sorted(
        by_session.keys(),
        key=lambda k: (k[0], min(e.timestamp for e in by_session[k]), k[1]),
    )

    user_stats: dict[str, dict[str, _RunningStats]] = defaultdict(
        lambda: {
            "cursor_vel": _RunningStats(),
            "hr": _RunningStats(),
            "hrv": _RunningStats(),
            "eda": _RunningStats(),
            "fix": _RunningStats(),
        }
    )

    samples: list[WindowSample] = []

    for uid, sid in ordered_keys:
        sess_events = sorted(by_session[(uid, sid)], key=lambda e: e.timestamp)
        if not sess_events:
            continue
        t_start = sess_events[0].timestamp + short_window_s
        t_end = sess_events[-1].timestamp
        if t_end < t_start:
            t_start = t_end

        u_stat = user_stats[uid]
        prev_err_rate = 0.0
        prev_idle_s = 0.0

        cur_t = t_start
        while cur_t <= t_end + 1e-9:
            w10 = _window_slice(sess_events, cur_t - short_window_s, cur_t)
            w30 = _window_slice(sess_events, cur_t - long_window_s, cur_t)
            w_prior = _window_slice(sess_events, cur_t - long_window_s, cur_t - short_window_s - 1e-6)

            if len(w30) >= min_events_in_long:
                active_task = w10[-1].task_id if w10 else w30[-1].task_id
                err10 = float(np.mean([1.0 if (e.error_flag == 1 or e.event_type in ("validation_error", "misclick")) else 0.0 for e in w10])) if w10 else 0.0
                err30 = float(np.mean([1.0 if (e.error_flag == 1 or e.event_type in ("validation_error", "misclick")) else 0.0 for e in w30]))
                streak = float(_trailing_streak(w30))
                max_retry = float(max(e.retry_count for e in w30))
                max_idle_10 = float(max((e.idle_ms for e in w10), default=0.0) / 1000.0)

                has_issue_context = (err30 > 0.08) or (streak >= 1) or (max_retry >= 1)
                undo_bs = sum(1 for e in w30 if e.event_type in ("undo", "backspace")) / len(w30)
                misclicks = sum(1 for e in w30 if e.event_type == "misclick") / len(w30)
                revisit = _task_revisit_ratio(w30)

                error_coupled_idle = (
                    float(max((e.idle_ms for e in w30), default=0.0) / 1000.0)
                    if (has_issue_context or undo_bs >= 0.25 or revisit >= 0.30)
                    else 0.0
                )

                vel10 = len(w10) / short_window_s
                prior_dur = max(1.0, long_window_s - short_window_s)
                vel_prior = len(w_prior) / prior_dur
                vel_drop = float(max(0.0, vel_prior - vel10)) if w_prior else 0.0

                bursts10 = float(sum(1 for e in w10 if e.event_type == "cursor_burst"))
                cvel_samples = [e.cursor_velocity for e in w10 if e.cursor_velocity > 0]
                mean_cvel10: Optional[float] = float(np.mean(cvel_samples)) if cvel_samples else None
                mean_dwell30 = float(np.mean([e.dwell_ms for e in w30]) / 1000.0)

                cvel_z = u_stat["cursor_vel"].zscore_and_update(mean_cvel10, default_scale=250.0)
                hr_val = _mean_opt([e.hr_bpm for e in w30])
                hrv_val = _mean_opt([e.hrv_rmssd for e in w30])
                eda_val = _mean_opt([e.eda_us for e in w30])
                fix_val = _mean_opt([e.gaze_fixation_ms for e in w30])

                hr_z = u_stat["hr"].zscore_and_update(hr_val, default_scale=4.0)
                hrv_z = u_stat["hrv"].zscore_and_update(hrv_val, default_scale=6.0)
                eda_z = u_stat["eda"].zscore_and_update(eda_val, default_scale=0.5)
                fix_z = u_stat["fix"].zscore_and_update(fix_val, default_scale=45.0)

                feat_dict: dict[str, Optional[float]] = {
                    "task_code": encode_task_id(active_task),
                    "error_rate_10s": round(err10, 4),
                    "error_rate_30s": round(err30, 4),
                    "trailing_failure_streak": streak,
                    "max_retry_30s": max_retry,
                    "max_idle_s_10s": round(max_idle_10, 3),
                    "error_coupled_idle_s_30s": round(error_coupled_idle, 3),
                    "undo_backspace_ratio_30s": round(undo_bs, 4),
                    "misclick_ratio_30s": round(misclicks, 4),
                    "task_revisit_ratio_30s": round(revisit, 4),
                    "action_velocity_10s": round(vel10, 4),
                    "action_velocity_drop": round(vel_drop, 4),
                    "cursor_bursts_10s": bursts10,
                    "mean_cursor_velocity_10s": _round_opt(mean_cvel10, 2),
                    "mean_dwell_s_30s": round(mean_dwell30, 3),
                    "cursor_vel_z_user": _round_opt(cvel_z, 4),
                    "hr_z_user": _round_opt(hr_z, 4),
                    "hrv_z_user": _round_opt(hrv_z, 4),
                    "eda_z_user": _round_opt(eda_z, 4),
                    "gaze_fixation_z_user": _round_opt(fix_z, 4),
                    "delta_error_rate": round(err10 - prev_err_rate, 4),
                    "delta_idle_s": round(max_idle_10 - prev_idle_s, 3),
                }
                prev_err_rate = err10
                prev_idle_s = max_idle_10

                wl_vals = [e.workload_score for e in w10 if e.workload_score is not None] or [e.workload_score for e in w30 if e.workload_score is not None]
                lbl_vals = [e.struggle_label for e in w10 if e.struggle_label is not None] or [e.struggle_label for e in w30 if e.struggle_label is not None]
                regimes = [e.regime for e in w10 if e.regime is not None] or [e.regime for e in w30 if e.regime is not None]

                samples.append(WindowSample(
                    user_id=uid,
                    session_id=sid,
                    task_id=active_task,
                    window_end=round(cur_t, 2),
                    features=feat_dict,
                    workload_score=round(float(np.mean(wl_vals[-3:])), 4) if wl_vals else None,
                    struggle_label=int(round(float(np.mean(lbl_vals[-3:])))) if lbl_vals else None,
                    regime=regimes[-1] if regimes else None,
                    is_synthetic=all(e.is_synthetic for e in w30),
                ))
            cur_t += stride_s

    return samples


def windows_to_matrix(
    samples: Sequence[WindowSample],
    feature_names: Sequence[str] = WINDOW_FEATURE_NAMES,
) -> np.ndarray:
    """Convert WindowSample feature dicts to a float64 matrix preserving missing values as np.nan."""
    X = np.full((len(samples), len(feature_names)), np.nan, dtype=np.float64)
    for i, s in enumerate(samples):
        for j, k in enumerate(feature_names):
            val = s.features.get(k)
            if val is not None and np.isfinite(val):
                X[i, j] = float(val)
    return X


# ---------------------------------------------------------------------------
# 3. Dataset Loaders & Synthetic Bootstrap Sequences
# ---------------------------------------------------------------------------

PUBLIC_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "user_id": ("user_id", "subject_id", "subject", "participant_id", "participant"),
    "session_id": ("session_id", "session", "trial_id", "trial"),
    "timestamp": ("timestamp", "time_s", "time", "ts"),
    "task_id": ("task_id", "task", "section", "step_id", "condition"),
    "event_type": ("event_type", "event", "action"),
    "error_flag": ("error_flag", "error", "is_error", "has_error"),
    "retry_count": ("retry_count", "retries", "attempt"),
    "idle_ms": ("idle_ms", "hesitation_ms", "pause_ms"),
    "dwell_ms": ("dwell_ms", "step_dwell_ms", "duration_ms"),
    "cursor_velocity": ("cursor_velocity", "mouse_speed", "pointer_velocity"),
    "hr_bpm": ("hr_bpm", "hr", "heart_rate"),
    "hrv_rmssd": ("hrv_rmssd", "rmssd", "hrv"),
    "eda_us": ("eda_us", "eda", "gsr", "scl"),
    "gaze_fixation_ms": ("gaze_fixation_ms", "fixation_ms", "fixation_duration"),
    "saccade_rate": ("saccade_rate", "saccades_per_s"),
    "workload_score": ("workload_score", "cognitive_load", "nasa_tlx", "tlx_norm"),
    "struggle_label": ("struggle_label", "issue_label", "needs_help", "label"),
}

VALID_EVENT_TYPES = {
    "focus", "input", "backspace", "click", "misclick",
    "validation_error", "idle_tick", "submit_attempt", "undo",
    "cursor_burst", "physio_sample",
}


def _pick(row: dict[str, str], field: str, custom_map: Optional[dict[str, str]] = None) -> Optional[str]:
    if custom_map and field in custom_map and custom_map[field] in row:
        val = row[custom_map[field]]
        return val if val != "" else None
    for alias in PUBLIC_COLUMN_ALIASES.get(field, (field,)):
        if alias in row and row[alias] != "":
            return row[alias]
        for key in row:
            if key.strip().lower() == alias.lower() and row[key] != "":
                return row[key]
    return None


def _opt_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except (ValueError, TypeError):
        return None


def load_public_workload_csv(
    csv_path: Path,
    column_mapping: Optional[dict[str, str]] = None,
    tlx_max: float = 100.0,
) -> list[TelemetryEvent]:
    """Load a public cognitive-load / physiological / gaze CSV into TelemetryEvent objects."""
    events: list[TelemetryEvent] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            uid = _pick(row, "user_id", column_mapping) or "subj_0"
            sid = _pick(row, "session_id", column_mapping) or f"{uid}_sess_0"
            ts = _opt_float(_pick(row, "timestamp", column_mapping))
            if ts is None:
                ts = float(idx) * 2.0
            raw_ev = (_pick(row, "event_type", column_mapping) or "physio_sample").strip().lower()
            ev_type = raw_ev if raw_ev in VALID_EVENT_TYPES else "physio_sample"
            raw_wl = _opt_float(_pick(row, "workload_score", column_mapping))
            if raw_wl is not None and raw_wl > 1.0:
                raw_wl = min(1.0, max(0.0, raw_wl / max(1.0, tlx_max)))
            raw_lbl = _opt_float(_pick(row, "struggle_label", column_mapping))
            lbl = int(raw_lbl >= 0.5) if raw_lbl is not None else (
                1 if (raw_wl is not None and raw_wl >= 0.65 and int(_opt_float(_pick(row, "error_flag", column_mapping)) or 0) == 1) else None
            )

            events.append(TelemetryEvent(
                user_id=uid,
                session_id=sid,
                timestamp=ts,
                task_id=_pick(row, "task_id", column_mapping) or "task_1",
                event_type=ev_type,
                error_flag=int(_opt_float(_pick(row, "error_flag", column_mapping)) or 0),
                retry_count=int(_opt_float(_pick(row, "retry_count", column_mapping)) or 0),
                idle_ms=float(_opt_float(_pick(row, "idle_ms", column_mapping)) or 0.0),
                dwell_ms=float(_opt_float(_pick(row, "dwell_ms", column_mapping)) or 0.0),
                cursor_velocity=float(_opt_float(_pick(row, "cursor_velocity", column_mapping)) or 0.0),
                hr_bpm=_opt_float(_pick(row, "hr_bpm", column_mapping)),
                hrv_rmssd=_opt_float(_pick(row, "hrv_rmssd", column_mapping)),
                eda_us=_opt_float(_pick(row, "eda_us", column_mapping)),
                gaze_fixation_ms=_opt_float(_pick(row, "gaze_fixation_ms", column_mapping)),
                saccade_rate=_opt_float(_pick(row, "saccade_rate", column_mapping)),
                workload_score=raw_wl,
                struggle_label=lbl,
                is_synthetic=False,
            ))
    events.sort(key=lambda e: (e.user_id, e.session_id, e.timestamp))
    return events


def load_telemetry_jsonl(jsonl_path: Path) -> list[TelemetryEvent]:
    events: list[TelemetryEvent] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(TelemetryEvent.model_validate_json(line))
    events.sort(key=lambda e: (e.user_id, e.session_id, e.timestamp))
    return events


def save_telemetry_jsonl(events: Iterable[TelemetryEvent], jsonl_path: Path) -> int:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.model_dump_json() + "\n")
            count += 1
    return count


def load_production_db_windows(db_path: Path = DATA_DIR / "auragen.db") -> list[WindowSample]:
    """Load outcome-labeled non-PII production telemetry windows from SQLite for retraining."""
    from core import load_labeled_telemetry_windows

    rows = load_labeled_telemetry_windows(Path(db_path))
    samples: list[WindowSample] = []
    for row in rows:
        raw_feats = row.get("features") or {}
        clean_feats: dict[str, Optional[float]] = {}
        for name in WINDOW_FEATURE_NAMES:
            val = raw_feats.get(name)
            if val is None or isinstance(val, bool):
                clean_feats[name] = None
            else:
                try:
                    fval = float(val)
                    clean_feats[name] = fval if np.isfinite(fval) else None
                except (ValueError, TypeError):
                    clean_feats[name] = None
        if clean_feats.get("task_code") is None:
            clean_feats["task_code"] = encode_task_id(row.get("task_id", "policy"))

        uid = row["user_id"]
        sid = row["session_id"]
        subject_group = uid if uid != "anon" else f"anon_{sid}"
        lbl = int(row["outcome_label"])
        samples.append(WindowSample(
            user_id=subject_group,
            session_id=sid,
            task_id=row.get("task_id", "policy"),
            window_end=round(float(row["ts"]), 2),
            features=clean_feats,
            workload_score=None,
            struggle_label=lbl,
            regime="genuine_struggle" if lbl == 1 else "normal",
            is_synthetic=False,
        ))
    return samples


def generate_bootstrap_sessions(
    n_users: int = 36,
    sessions_per_user: int = 5,
    seed: int = 42,
) -> list[TelemetryEvent]:
    """Generate synthetic behavioral + physiological telemetry sequences for cold-start training."""
    rng = np.random.default_rng(seed)
    tasks = ["policy", "personal", "employment", "contact", "kyc"]
    all_events: list[TelemetryEvent] = []

    norm_modes = ["steady", "transient_self_correct", "idle_zero_minimal", "autofill_burst"]
    delib_modes = ["careful_reader", "fast_navigator", "playful_cursor"]
    strug_modes = ["backtrack_loop", "error_hesitation", "silent_churn_backtrack", "target_frustration", "validation_stall_only"]
    norm_idx = delib_idx = strug_idx = 0

    for u_idx in range(n_users):
        uid = f"user_{u_idx:03d}"
        base_hr = float(rng.uniform(60.0, 84.0))
        base_hrv = float(rng.uniform(28.0, 68.0))
        base_eda = float(rng.uniform(1.2, 4.5))
        base_speed = float(rng.uniform(350.0, 780.0))

        for s_idx in range(sessions_per_user):
            sid = f"{uid}_sess_{s_idx:02d}"
            if sessions_per_user == 2:
                regime = "genuine_struggle" if s_idx == 1 else ("normal" if u_idx % 2 == 0 else "deliberate")
            else:
                cycle = ["normal", "genuine_struggle", "deliberate", "normal", "genuine_struggle"]
                regime = cycle[(u_idx + s_idx) % len(cycle)]
            # Randomly drop wearable/cursor channels or inject non-issue physio arousal across multiple calm subjects.
            has_wearables = rng.random() < 0.72
            zero_cursor_mode = rng.random() < 0.15
            calm_arousal = has_wearables and (rng.random() < 0.40)
            t = 0.0
            n_warmup = int(rng.integers(10, 14)) if has_wearables else int(rng.integers(6, 10))
            for k in range(n_warmup):
                t += float(rng.uniform(2.0, 3.2))
                vel_w = 0.0 if zero_cursor_mode else float(np.clip(rng.normal(base_speed, 110), 60, 1100))
                all_events.append(TelemetryEvent(
                    user_id=uid,
                    session_id=sid,
                    timestamp=round(t, 2),
                    task_id=tasks[0],
                    event_type="input" if k % 2 else "focus",
                    error_flag=0,
                    retry_count=0,
                    idle_ms=float(rng.uniform(400, 1800)),
                    dwell_ms=float(rng.uniform(1400, 3200)),
                    cursor_velocity=vel_w,
                    hr_bpm=float(np.clip(rng.normal(base_hr, 1.8), 45, 160)) if has_wearables else None,
                    hrv_rmssd=float(np.clip(rng.normal(base_hrv, 3.0), 8, 180)) if has_wearables else None,
                    eda_us=float(np.clip(rng.normal(base_eda, 0.22), 0.2, 30)) if has_wearables else None,
                    gaze_fixation_ms=float(np.clip(rng.normal(240, 30), 110, 650)) if has_wearables else None,
                    saccade_rate=float(np.clip(rng.normal(2.8, 0.5), 0.5, 8.0)) if has_wearables else None,
                    workload_score=float(np.clip(rng.uniform(0.12, 0.26), 0.0, 1.0)),
                    struggle_label=0,
                    regime="normal",
                    is_synthetic=True,
                ))

            if regime == "normal":
                sub_mode = norm_modes[norm_idx % len(norm_modes)]
                norm_idx += 1
                n_steps = int(rng.integers(14, 22))
            elif regime == "deliberate":
                sub_mode = delib_modes[delib_idx % len(delib_modes)]
                delib_idx += 1
                n_steps = int(rng.integers(14, 22))
            else:
                sub_mode = strug_modes[strug_idx % len(strug_modes)]
                strug_idx += 1
                n_steps = int(rng.integers(18, 24))
            task_idx = 1
            retry_streak = 0

            for step in range(n_steps):
                if regime == "normal":
                    if sub_mode == "transient_self_correct" and step == 5:
                        # Single isolated typo fixed cleanly on next event (teaches brief error_coupled_idle <= 3.4s is benign).
                        t += float(rng.uniform(2.2, 3.2))
                        ev_type = "validation_error"
                        err = 1
                        retry_streak = 0
                        idle = float(rng.uniform(1800, 3400))
                        vel = 0.0 if zero_cursor_mode else float(np.clip(rng.normal(base_speed * 0.9, 120), 60, 1100))
                        wl_base = float(rng.uniform(0.24, 0.38))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 1.0, -1.0, 0.15, 250.0
                    elif sub_mode == "transient_self_correct":
                        t += float(rng.uniform(1.8, 2.8))
                        if step % 4 == 0 and task_idx < len(tasks) - 1:
                            task_idx += 1
                        ev_type = str(rng.choice(["focus", "input", "click"], p=[0.20, 0.60, 0.20]))
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(250, 1800))
                        vel = 0.0 if zero_cursor_mode else float(np.clip(rng.normal(base_speed, 130), 60, 1150))
                        wl_base = float(rng.uniform(0.14, 0.28))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 0.0, 0.0, 0.0, 240.0
                    elif sub_mode == "idle_zero_minimal":
                        t += float(rng.uniform(2.2, 4.0))
                        if step % 5 == 0 and task_idx < len(tasks) - 1:
                            task_idx += 1
                        ev_type = "focus" if step % 2 == 0 else "input"
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(150, 2200))
                        vel = 0.0
                        wl_base = float(rng.uniform(0.10, 0.22))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 0.0, 0.0, 0.0, 235.0
                    elif sub_mode == "autofill_burst":
                        # Rapid multi-field/section autofill or paste with 0 errors and 0 churn (benign power-user burst).
                        t += float(rng.uniform(0.7, 1.5))
                        if step % 2 == 0 and task_idx < len(tasks) - 1:
                            task_idx += 1
                        ev_type = "input"
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(80, 750))
                        vel = 0.0 if zero_cursor_mode else float(np.clip(rng.normal(base_speed * 1.1, 150), 120, 1400))
                        wl_base = float(rng.uniform(0.12, 0.24))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 0.0, 0.0, 0.0, 225.0
                    else:
                        t += float(rng.uniform(1.8, 3.5))
                        if step % 4 == 0 and task_idx < len(tasks) - 1:
                            task_idx += 1
                        ev_type = str(rng.choice(["focus", "input", "click"], p=[0.25, 0.55, 0.20]))
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(300, 2600))
                        vel = 0.0 if zero_cursor_mode else float(np.clip(rng.normal(base_speed, 140), 50, 1200))
                        wl_base = float(rng.uniform(0.14, 0.28))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 0.0, 0.0, 0.0, 240.0
                    lbl = 0

                elif regime == "deliberate":
                    if sub_mode == "careful_reader":
                        t += float(rng.uniform(3.5, 6.5))
                        if step % 5 == 0 and task_idx < len(tasks) - 1:
                            task_idx += 1
                        ev_type = "idle_tick" if step % 3 == 1 else str(rng.choice(["focus", "input"]))
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(6500, 24000)) if ev_type == "idle_tick" else float(rng.uniform(1500, 4500))
                        vel = float(np.clip(rng.normal(base_speed * 0.55, 90), 20, 700))
                        wl_base = float(rng.uniform(0.26, 0.44))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 2.0, -2.0, 0.3, 340.0
                    elif sub_mode == "fast_navigator":
                        t += float(rng.uniform(0.6, 1.4))
                        if step % 2 == 0 and task_idx < len(tasks) - 1:
                            task_idx += 1
                        ev_type = str(rng.choice(["click", "input", "focus"], p=[0.45, 0.35, 0.20]))
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(120, 900))
                        vel = float(np.clip(rng.uniform(1150, 2600), 900, 3200))
                        wl_base = float(rng.uniform(0.20, 0.38))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 3.0, -2.0, 0.3, 210.0
                    else:
                        t += float(rng.uniform(1.0, 2.2))
                        ev_type = "cursor_burst" if step % 2 == 0 else "input"
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(250, 1600))
                        vel = float(np.clip(rng.uniform(1400, 2900), 1100, 3500))
                        wl_base = float(rng.uniform(0.22, 0.40))
                        hr_shift, hrv_shift, eda_shift, fix_mean = 1.5, -1.0, 0.2, 230.0
                    lbl = 0

                else:
                    if sub_mode == "error_hesitation":
                        t += float(rng.uniform(1.8, 3.8))
                        ev_type = str(rng.choice(["validation_error", "idle_tick", "backspace", "input"], p=[0.36, 0.30, 0.20, 0.14]))
                        err = 1 if ev_type in ("validation_error", "backspace") or rng.random() < 0.38 else 0
                        retry_streak = min(10, retry_streak + 1) if err else max(0, retry_streak)
                        idle = float(rng.uniform(5000, 14000)) if ev_type == "idle_tick" else float(rng.uniform(2500, 7500))
                        vel = float(np.clip(rng.normal(base_speed * 0.8, 180), 40, 1400))
                    elif sub_mode == "backtrack_loop":
                        t += float(rng.uniform(0.9, 1.8))
                        task_idx = 0 if (step % 2 == 1) else 2
                        if step < (n_steps // 2):
                            ev_type = "undo" if step < 4 else str(rng.choice(["undo", "backspace", "focus"], p=[0.42, 0.43, 0.15]))
                            err = 0
                        else:
                            ev_type = str(rng.choice(["undo", "backspace", "focus", "validation_error"], p=[0.28, 0.37, 0.15, 0.20]))
                            err = 1 if ev_type in ("undo", "backspace", "validation_error") else 0
                        retry_streak = min(10, retry_streak + 1) if err else retry_streak
                        idle = float(rng.uniform(2400, 5800))
                        vel = float(np.clip(rng.normal(base_speed * 1.3, 250), 220, 2200))
                    elif sub_mode == "silent_churn_backtrack":
                        # High edit churn + section revisiting WITHOUT formal validation errors (Trace 6 regime).
                        t += float(rng.uniform(0.9, 1.8))
                        task_idx = 0 if (step % 2 == 1) else 2
                        ev_type = "undo" if step < 4 else str(rng.choice(["undo", "backspace", "focus", "input"], p=[0.35, 0.40, 0.20, 0.05]))
                        err = 0
                        retry_streak = 0
                        idle = float(rng.uniform(2800, 6800))
                        vel = float(np.clip(rng.normal(base_speed * 1.15, 220), 180, 1900))
                    elif sub_mode == "validation_stall_only":
                        # User hits 1-2 field format errors and freezes/stares without cursor thrashing (keyboard/regex stall).
                        t += float(rng.uniform(3.2, 6.0))
                        ev_type = "validation_error" if step % 3 == 0 else "idle_tick"
                        err = 1 if ev_type == "validation_error" else 0
                        retry_streak = min(6, retry_streak + 1) if err else retry_streak
                        idle = float(rng.uniform(8500, 17500))
                        vel = float(np.clip(rng.uniform(0.0, 95.0), 0.0, 150.0))
                    else:
                        t += float(rng.uniform(0.7, 1.8))
                        ev_type = str(rng.choice(["misclick", "validation_error", "submit_attempt", "cursor_burst"], p=[0.35, 0.30, 0.20, 0.15]))
                        err = 1 if ev_type in ("misclick", "validation_error", "submit_attempt") else 0
                        retry_streak = min(12, retry_streak + (1 if err else 0))
                        idle = float(rng.uniform(800, 4200))
                        vel = float(np.clip(rng.uniform(1250, 2700), 700, 3400))

                    wl_base = float(rng.uniform(0.54, 0.74))
                    hr_shift = float(rng.uniform(10.0, 16.0))
                    hrv_shift = float(-rng.uniform(11.0, 17.0))
                    eda_shift = float(rng.uniform(1.8, 3.2))
                    fix_mean = float(rng.uniform(440.0, 560.0))
                    lbl = 1

                if lbl == 0 and calm_arousal:
                    # Teach workload regressor to track physio arousal independently while issue_model ignores stress alone.
                    hr_shift = float(rng.uniform(10.0, 17.0))
                    hrv_shift = float(-rng.uniform(11.0, 18.0))
                    eda_shift = float(rng.uniform(1.8, 3.4))
                    fix_mean = float(rng.uniform(430.0, 580.0))

                phys_active = has_wearables
                phys_load = (
                    0.0
                    if not phys_active
                    else float(np.clip((hr_shift / 36.0) + (-hrv_shift / 40.0) + (eda_shift / 9.5) + max(0.0, (fix_mean - 260.0) / 1100.0), 0.0, 0.36))
                )
                wl = float(np.clip(wl_base + phys_load, 0.08, 0.96))

                all_events.append(TelemetryEvent(
                    user_id=uid,
                    session_id=sid,
                    timestamp=round(t, 2),
                    task_id=tasks[task_idx],
                    event_type=ev_type,
                    error_flag=err,
                    retry_count=retry_streak,
                    idle_ms=round(idle, 1),
                    dwell_ms=round(float(rng.uniform(2200, 9500) if lbl else rng.uniform(1000, 6500)), 1),
                    cursor_velocity=round(vel, 1),
                    hr_bpm=round(float(np.clip(rng.normal(base_hr + hr_shift, 2.5), 45, 190)), 2) if phys_active else None,
                    hrv_rmssd=round(float(np.clip(rng.normal(base_hrv + hrv_shift, 3.5), 5, 180)), 2) if phys_active else None,
                    eda_us=round(float(np.clip(rng.normal(base_eda + eda_shift, 0.35), 0.2, 40)), 3) if phys_active else None,
                    gaze_fixation_ms=round(float(np.clip(rng.normal(fix_mean, 45), 100, 1200)), 1) if phys_active else None,
                    saccade_rate=round(float(np.clip(rng.normal(4.8 if lbl else 2.9, 0.7), 0.5, 12.0)), 2) if phys_active else None,
                    workload_score=round(wl, 3),
                    struggle_label=lbl,
                    regime="deliberate" if (regime == "deliberate") else regime,
                    is_synthetic=True,
                ))
    return all_events


def load_tutortrace_csv(csv_path: Path) -> list[TelemetryEvent]:
    events: list[TelemetryEvent] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            uid = _pick(row, "user_id") or row.get("student_id") or "tt_user_0"
            sid = _pick(row, "session_id") or f"{uid}_tt"
            ts = _opt_float(_pick(row, "timestamp"))
            if ts is None:
                ts = float(idx) * 5.0
            state = (row.get("behavioral_state") or row.get("state") or "").strip().lower()
            err_flag = int(_opt_float(_pick(row, "error_flag")) or (1 if state == "debugging" else 0))
            imminent_help = int(_opt_float(row.get("help_imminent") or row.get("query_imminent") or row.get("seeking_help")) or (1 if state == "seekinghelp" else 0))
            struggle = 1 if (imminent_help == 1 or (state == "debugging" and err_flag == 1)) else 0
            regime = "genuine_struggle" if struggle else ("deliberate" if state == "thinking" else "normal")
            ev_type = "validation_error" if err_flag else ("idle_tick" if state == "thinking" else "input")
            events.append(TelemetryEvent(
                user_id=uid,
                session_id=sid,
                timestamp=ts,
                task_id=_pick(row, "task_id") or row.get("problem_id") or "coding_task",
                event_type=ev_type,
                error_flag=err_flag,
                retry_count=int(_opt_float(_pick(row, "retry_count")) or 0),
                idle_ms=float(_opt_float(_pick(row, "idle_ms")) or (8000.0 if state == "thinking" else 1000.0)),
                dwell_ms=float(_opt_float(_pick(row, "dwell_ms")) or 5000.0),
                workload_score=0.78 if struggle else (0.38 if state == "thinking" else 0.22),
                struggle_label=struggle,
                regime=regime,
                is_synthetic=False,
            ))
    events.sort(key=lambda e: (e.user_id, e.session_id, e.timestamp))
    return events


def load_tutortrace_windows(
    window_dir: Path = DEFAULT_TUTORTRACE_DIR,
    max_rows_per_file: Optional[int] = None,
    prospective_only: bool = False,
) -> list[WindowSample]:
    window_dir = Path(window_dir)
    files = sorted(window_dir.glob("deployment_*_windows.csv"))
    if not files:
        return []

    samples: list[WindowSample] = []
    for fpath in files:
        dep_tag = fpath.stem.replace("_windows", "")
        prev_by_student: dict[str, tuple[float, float]] = {}
        count_in_file = 0
        with fpath.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if max_rows_per_file is not None and count_in_file >= max_rows_per_file:
                    break
                count_in_file += 1
                sid_raw = (row.get("student_id") or "").strip()
                if not sid_raw:
                    continue
                uid = f"tt_{dep_tag}_{sid_raw}"
                win_end = float(_opt_float(row.get("window_end_s")) or 30.0)
                code_ev = float(_opt_float(row.get("code_events")) or 0.0)
                term_runs = float(_opt_float(row.get("terminal_runs")) or 0.0)
                term_errs = float(_opt_float(row.get("terminal_errors")) or 0.0)
                test_res = float(_opt_float(row.get("test_results")) or 0.0)
                ev_density = float(_opt_float(row.get("event_density")) or 0.0)
                longest_idle = float(_opt_float(row.get("longest_idle_s")) or 0.0)
                thinking_s = float(_opt_float(row.get("thinking_time_s")) or 0.0)
                cum_code_rate = float(_opt_float(row.get("cum_code_rate")) or 0.0)
                del_ratio = float(np.clip(_opt_float(row.get("delete_ratio")) or 0.0, 0.0, 1.0))
                self_fix = int(_opt_float(row.get("error_self_fix")) or 0)
                segs = float(_opt_float(row.get("segments_in_window")) or 1.0)
                pct_dbg = float(_opt_float(row.get("pct_debugging")) or 0.0)
                pct_help = float(_opt_float(row.get("pct_seekingHelp")) or 0.0)
                state = (row.get("current_state") or "").strip()
                q_imm_30 = int(_opt_float(row.get("label_query_imminence_30s")) or 0)

                # Leakage-free observable execution friction features only (never use pct_seekingHelp in X).
                denom = max(1.0, code_ev + term_runs + test_res)
                unfixed_pen = 0.20 if (term_errs > 0 and self_fix == 0) else 0.0
                err_rate = min(1.0, (term_errs / denom) + unfixed_pen)
                err10 = min(1.0, err_rate * 1.1)
                if prospective_only:
                    has_issue_signal = q_imm_30 == 1
                else:
                    has_issue_signal = (
                        state == "seekingHelp"
                        or pct_help >= 0.20
                        or (q_imm_30 == 1 and longest_idle >= 3.0)
                    )
                err_coupled_idle = longest_idle if (term_errs > 0 or del_ratio >= 0.30) else 0.0
                revisit_ratio = min(1.0, max(0.0, (segs - 1.0) / 4.0))
                vel_drop = max(0.0, cum_code_rate - ev_density)

                prev_err, prev_idle = prev_by_student.get(uid, (err10, longest_idle))
                prev_by_student[uid] = (err10, longest_idle)

                struggle = 1 if has_issue_signal else 0
                if struggle == 1:
                    regime = "genuine_struggle"
                elif state == "thinking" and longest_idle >= 6.0 and term_errs == 0 and pct_dbg == 0:
                    regime = "deliberate"
                else:
                    regime = "normal"

                # TutorTrace lacks measured subjective/physiological workload ground truth; omit from workload regressor.
                wl = None

                features: dict[str, Optional[float]] = {
                    "task_code": float(DEFAULT_TASK_CATEGORY),
                    "error_rate_10s": round(err10, 4),
                    "error_rate_30s": round(err_rate, 4),
                    "trailing_failure_streak": min(10.0, term_errs + (1.0 if (term_errs > 0 and self_fix == 0) else 0.0)),
                    "max_retry_30s": min(10.0, term_errs + (1.0 if self_fix == 0 and term_errs > 0 else 0.0)),
                    "max_idle_s_10s": round(longest_idle, 3),
                    "error_coupled_idle_s_30s": round(err_coupled_idle, 3),
                    "undo_backspace_ratio_30s": round(del_ratio, 4),
                    "misclick_ratio_30s": None,
                    "task_revisit_ratio_30s": round(revisit_ratio, 4),
                    "action_velocity_10s": round(ev_density, 4),
                    "action_velocity_drop": round(vel_drop, 4),
                    "cursor_bursts_10s": None,
                    "mean_cursor_velocity_10s": None,
                    "mean_dwell_s_30s": round(thinking_s, 3),
                    "cursor_vel_z_user": None,
                    "hr_z_user": None,
                    "hrv_z_user": None,
                    "eda_z_user": None,
                    "gaze_fixation_z_user": None,
                    "delta_error_rate": round(err10 - prev_err, 4),
                    "delta_idle_s": round(longest_idle - prev_idle, 3),
                }

                samples.append(WindowSample(
                    user_id=uid,
                    session_id=uid,
                    task_id=dep_tag,
                    window_end=win_end,
                    features=features,
                    workload_score=round(wl, 4) if wl is not None else None,
                    struggle_label=struggle,
                    regime=regime,
                    is_synthetic=False,
                ))
    return samples


def load_universe_features_csv(csv_path: Path) -> list[TelemetryEvent]:
    return load_public_workload_csv(
        csv_path,
        column_mapping={"user_id": "subject", "task_id": "condition", "workload_score": "workload"},
        tlx_max=7.0,
    )


def load_clare_csv(csv_path: Path) -> list[TelemetryEvent]:
    return load_public_workload_csv(
        csv_path,
        column_mapping={"user_id": "participant", "workload_score": "cognitive_load"},
        tlx_max=10.0,
    )


# ---------------------------------------------------------------------------
# 4. Subject-Grouped Evaluation, Calibration & Bundle Training
# ---------------------------------------------------------------------------


def _build_estimator(estimator_factory: Callable, X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray):
    sig = inspect.signature(estimator_factory)
    if len(sig.parameters) >= 3:
        return estimator_factory(X_tr, y_tr, g_tr)
    return estimator_factory()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_t))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            acc = float(np.mean(y_t[mask]))
            conf = float(np.mean(p[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return round(float(ece), 4)


def compute_threshold_tradeoffs(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    regimes: Optional[np.ndarray] = None,
    candidates: tuple[float, ...] = (0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85),
) -> list[dict]:
    rows = []
    delib_mask = (regimes == "deliberate") if regimes is not None else None
    for tau in candidates:
        pred = (oof_probs >= tau).astype(int)
        row = {
            "threshold": round(float(tau), 2),
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        }
        if delib_mask is not None and np.any(delib_mask):
            row["deliberate_fpr"] = round(float(np.mean(pred[delib_mask])), 4)
        rows.append(row)
    return rows


def evaluate_subject_cv(
    estimator_factory: Callable,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    regimes: Optional[np.ndarray] = None,
    use_loso: bool = True,
    max_splits: int = 8,
) -> tuple[np.ndarray, dict]:
    unique_users = np.unique(groups)
    if use_loso and len(unique_users) <= 30:
        splitter = LeaveOneGroupOut()
        cv_name = f"LOSO ({len(unique_users)} subjects)"
    else:
        n_splits = min(max_splits, len(unique_users))
        splitter = GroupKFold(n_splits=n_splits)
        cv_name = f"GroupKFold ({n_splits} folds)"

    oof_probs = np.zeros(len(y), dtype=np.float64)
    for train_idx, test_idx in splitter.split(X, y, groups=groups):
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Subject leakage in CV split!"
        est = _build_estimator(estimator_factory, X[train_idx], y[train_idx], groups[train_idx])
        est.fit(X[train_idx], y[train_idx])
        probs = est.predict_proba(X[test_idx])
        cls_list = list(getattr(est, "classes_", [0, 1]))
        oof_probs[test_idx] = probs[:, cls_list.index(1)] if 1 in cls_list else 0.0

    oof_pred = (oof_probs >= 0.5).astype(int)
    clipped_probs = np.clip(oof_probs, 1e-6, 1.0 - 1e-6)
    roc_auc = round(float(roc_auc_score(y, oof_probs)), 4) if len(np.unique(y)) >= 2 else 0.5
    metrics = {
        "cv": cv_name,
        "precision": round(float(precision_score(y, oof_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, oof_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, oof_pred, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "pr_auc": round(float(average_precision_score(y, oof_probs)), 4),
        "log_loss": round(float(log_loss(y, clipped_probs)), 4),
        "brier_score": round(float(brier_score_loss(y, oof_probs)), 4),
        "ece": compute_ece(y, oof_probs, n_bins=10),
        "threshold_tradeoffs": compute_threshold_tradeoffs(oof_probs, y, regimes=regimes),
    }
    if regimes is not None:
        delib_mask = regimes == "deliberate"
        if np.any(delib_mask):
            metrics["deliberate_fpr_at_0_5"] = round(float(np.mean(oof_probs[delib_mask] >= 0.5)), 4)
    return oof_probs, metrics


def tune_precision_thresholds(
    oof_issue_probs: np.ndarray,
    oof_load_preds: np.ndarray,
    y_true: np.ndarray,
    regimes: Optional[np.ndarray] = None,
    min_precision: float = 0.95,
) -> dict:
    best = None
    for tau_issue in np.linspace(0.55, 0.88, 34):
        for tau_load in np.linspace(0.40, 0.70, 16):
            trigger = (oof_issue_probs >= tau_issue) & (oof_load_preds >= tau_load)
            if not np.any(trigger):
                continue
            prec = float(precision_score(y_true, trigger, zero_division=0))
            rec = float(recall_score(y_true, trigger, zero_division=0))
            f1 = float(f1_score(y_true, trigger, zero_division=0))
            delib_fpr = float(np.mean(trigger[regimes == "deliberate"])) if (regimes is not None and np.any(regimes == "deliberate")) else 0.0
            if prec >= min_precision and delib_fpr <= 0.02:
                cand = (rec, prec, -delib_fpr, tau_issue, tau_load, f1, delib_fpr)
                if best is None or cand > best:
                    best = cand

    if best is None:
        tau_issue, tau_load = 0.60, 0.45
        trigger = (oof_issue_probs >= tau_issue) & (oof_load_preds >= tau_load)
        prec = float(precision_score(y_true, trigger, zero_division=0))
        rec = float(recall_score(y_true, trigger, zero_division=0))
        f1 = float(f1_score(y_true, trigger, zero_division=0))
        delib_fpr = float(np.mean(trigger[regimes == "deliberate"])) if (regimes is not None and np.any(regimes == "deliberate")) else 0.0
        return {
            "issue_threshold": tau_issue,
            "load_threshold": tau_load,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "deliberate_fpr": round(delib_fpr, 4),
        }

    rec, prec, _, tau_i, tau_l, f1, d_fpr = best
    return {
        "issue_threshold": round(float(tau_i), 3),
        "load_threshold": round(float(tau_l), 3),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "deliberate_fpr": round(d_fpr, 4),
    }


def evaluate_workload_cv(
    reg_factory: Callable[[], object],
    X: np.ndarray,
    y_load: np.ndarray,
    groups: np.ndarray,
    use_loso: bool = True,
    max_splits: int = 8,
) -> tuple[np.ndarray, dict]:
    unique_users = np.unique(groups)
    splitter = LeaveOneGroupOut() if (use_loso and len(unique_users) <= 30) else GroupKFold(n_splits=min(max_splits, len(unique_users)))
    oof = np.zeros(len(y_load), dtype=np.float64)
    for tr, te in splitter.split(X, y_load, groups=groups):
        assert set(groups[tr]).isdisjoint(set(groups[te])), "Subject leakage in workload CV split!"
        reg = reg_factory()
        reg.fit(X[tr], y_load[tr])
        oof[te] = np.clip(reg.predict(X[te]), 0.0, 1.0)
    return oof, {
        "mae": round(float(mean_absolute_error(y_load, oof)), 4),
        "rmse": round(float(root_mean_squared_error(y_load, oof)), 4),
    }


def _grouped_calib_splits(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, n_calib_splits: int):
    n_groups = max(2, len(np.unique(g_tr)))
    k = min(n_calib_splits, n_groups)
    if len(np.unique(y_tr)) >= 2 and k >= 2:
        try:
            splits = list(StratifiedGroupKFold(n_splits=k).split(X_tr, y_tr, groups=g_tr))
            if all(len(np.unique(y_tr[tr])) >= 2 for tr, _ in splits):
                return splits
        except ValueError:
            pass
    return list(GroupKFold(n_splits=k).split(X_tr, y_tr, groups=g_tr))


def _make_hgb_calibrated(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    n_calib_splits: int = 3,
    cat_indices: Optional[list[int]] = None,
    mono_cst: Optional[list[int]] = None,
):
    pos_count = int(np.sum(y_tr == 1))
    n_rows = len(y_tr)
    min_leaf = min(28, max(3, pos_count // 6)) if n_rows < 300 else min(28, max(8, pos_count // 6))
    l2_reg = 0.5 if n_rows < 300 else 2.5
    base = HistGradientBoostingClassifier(
        max_iter=180,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=min_leaf,
        l2_regularization=l2_reg,
        categorical_features=CATEGORICAL_FEATURE_INDICES if cat_indices is None else cat_indices,
        monotonic_cst=MONOTONIC_CONSTRAINTS if mono_cst is None else mono_cst,
        random_state=42,
    )
    splits = _grouped_calib_splits(X_tr, y_tr, g_tr, n_calib_splits)
    return CalibratedClassifierCV(base, method="sigmoid", cv=splits)


def _make_logreg_baseline(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, n_calib_splits: int = 3):
    base = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ])
    splits = _grouped_calib_splits(X_tr, y_tr, g_tr, n_calib_splits)
    return CalibratedClassifierCV(base, method="sigmoid", cv=splits)


def _make_workload_reg():
    return HistGradientBoostingRegressor(
        max_iter=180,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=25,
        l2_regularization=2.5,
        categorical_features=CATEGORICAL_FEATURE_INDICES,
        monotonic_cst=MONOTONIC_CONSTRAINTS,
        random_state=42,
    )


def _evaluate_sustained_policy(
    windows: Sequence[WindowSample],
    oof_probs: np.ndarray,
    oof_load: np.ndarray,
    y_issue: np.ndarray,
    regimes: np.ndarray,
    issue_threshold: float,
    load_threshold: float,
    min_sustained: int = 2,
    high_conf_bypass: float = 0.82,
) -> dict:
    """Evaluate sustained multi-window + high-confidence bypass policy actually deployed at runtime."""
    by_sess: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, w in enumerate(windows):
        by_sess[(w.user_id, w.session_id)].append(idx)
    preds = np.zeros(len(windows), dtype=int)
    for idxs in by_sess.values():
        streak = 0
        for idx in idxs:
            crossed = (oof_probs[idx] >= issue_threshold) and (oof_load[idx] >= load_threshold)
            streak = streak + 1 if crossed else 0
            if crossed and (streak >= min_sustained or oof_probs[idx] >= high_conf_bypass):
                preds[idx] = 1
    delib_mask = regimes == "deliberate"
    return {
        "precision": round(float(precision_score(y_issue, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_issue, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_issue, preds, zero_division=0)), 4),
        "deliberate_fpr": round(float(np.mean(preds[delib_mask])), 4) if np.any(delib_mask) else 0.0,
    }


def evaluate_nested_policy_cv(
    windows: Sequence[WindowSample],
    oof_probs: np.ndarray,
    oof_load: np.ndarray,
    y_issue: np.ndarray,
    groups: np.ndarray,
    regimes: np.ndarray,
    use_loso: bool = True,
    max_splits: int = 5,
    min_sustained: int = 2,
    high_conf_bypass: float = 0.82,
    min_precision: float = 0.95,
) -> dict:
    """Strictly leakage-free outer evaluation of tuned dual-gate thresholds + sustained policy."""
    unique_users = np.unique(groups)
    if use_loso and len(unique_users) <= 30:
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=min(max_splits, len(unique_users)))

    nested_preds = np.zeros(len(windows), dtype=int)
    fold_taus_i: list[float] = []
    fold_taus_l: list[float] = []
    for tr_idx, te_idx in splitter.split(oof_probs.reshape(-1, 1), y_issue, groups=groups):
        fold_thr = tune_precision_thresholds(
            oof_probs[tr_idx],
            oof_load[tr_idx],
            y_issue[tr_idx],
            regimes=regimes[tr_idx],
            min_precision=min_precision,
        )
        ti = float(fold_thr["issue_threshold"])
        tl = float(fold_thr["load_threshold"])
        fold_taus_i.append(ti)
        fold_taus_l.append(tl)

        by_sess: dict[tuple[str, str], list[int]] = defaultdict(list)
        for idx in te_idx:
            w = windows[idx]
            by_sess[(w.user_id, w.session_id)].append(idx)
        for idxs in by_sess.values():
            streak = 0
            for idx in idxs:
                crossed = (oof_probs[idx] >= ti) and (oof_load[idx] >= tl)
                streak = streak + 1 if crossed else 0
                if crossed and (streak >= min_sustained or oof_probs[idx] >= high_conf_bypass):
                    nested_preds[idx] = 1

    delib_mask = regimes == "deliberate"
    return {
        "protocol": "Nested Subject-Isolated GroupKFold",
        "precision": round(float(precision_score(y_issue, nested_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_issue, nested_preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_issue, nested_preds, zero_division=0)), 4),
        "deliberate_fpr": round(float(np.mean(nested_preds[delib_mask])), 4) if np.any(delib_mask) else 0.0,
        "median_issue_threshold": round(float(np.median(fold_taus_i)), 3) if fold_taus_i else 0.60,
        "median_load_threshold": round(float(np.median(fold_taus_l)), 3) if fold_taus_l else 0.45,
    }


def train_pipeline(
    csv_path: Optional[Path] = None,
    jsonl_path: Optional[Path] = None,
    tutortrace_dir: Optional[Path] = DEFAULT_TUTORTRACE_DIR,
    db_path: Optional[Path] = DATA_DIR / "auragen.db",
    artifacts_dir: Path = ARTIFACTS_DIR,
    save: bool = True,
    blend_tutortrace: bool = False,
) -> dict:
    """Run causal NaN-safe windowing, LOSO/GroupKFold evaluation, grouped calibration, and export."""
    tt_windows: list = []
    prod_windows: list[WindowSample] = []
    active_prod_windows: list[WindowSample] = []
    if csv_path is not None:
        events = load_public_workload_csv(csv_path)
        windows = [w for w in extract_windows(events) if w.struggle_label is not None]
    elif jsonl_path is not None:
        events = load_telemetry_jsonl(jsonl_path)
        windows = [w for w in extract_windows(events) if w.struggle_label is not None]
    else:
        if tutortrace_dir is not None and Path(tutortrace_dir).exists():
            tt_windows = load_tutortrace_windows(Path(tutortrace_dir), prospective_only=True)
        if db_path is not None and Path(db_path).exists():
            prod_windows = load_production_db_windows(Path(db_path))
            prod_subjects = {w.user_id for w in prod_windows}
            prod_classes = {w.struggle_label for w in prod_windows if w.struggle_label is not None}
            if len(prod_windows) >= 20 and len(prod_subjects) >= 3 and len(prod_classes) >= 2:
                active_prod_windows = prod_windows
        events = generate_bootstrap_sessions(n_users=36, sessions_per_user=5, seed=42)
        if save:
            save_telemetry_jsonl(events, DEFAULT_BOOTSTRAP_PATH)
        boot_windows = [w for w in extract_windows(events) if w.struggle_label is not None]
        if blend_tutortrace and tt_windows:
            windows = tt_windows + active_prod_windows + boot_windows
        else:
            windows = active_prod_windows + boot_windows

    if len(windows) < 30:
        raise ValueError(f"Insufficient labeled windows ({len(windows)}) for grouped training.")

    X = windows_to_matrix(windows, feature_names=WINDOW_FEATURE_NAMES)
    y_issue = np.array([int(w.struggle_label) for w in windows], dtype=np.int64)
    groups = np.array([w.user_id for w in windows])
    regimes = np.array([w.regime or ("genuine_struggle" if w.struggle_label == 1 else "normal") for w in windows])

    n_calib = min(3, max(2, len(np.unique(groups)) - 1))

    oof_hgb, hgb_metrics = evaluate_subject_cv(
        lambda x_tr, y_tr, g_tr: _make_hgb_calibrated(x_tr, y_tr, g_tr, n_calib),
        X, y_issue, groups, regimes=regimes, use_loso=True, max_splits=5,
    )
    _, lr_metrics = evaluate_subject_cv(
        lambda x_tr, y_tr, g_tr: _make_logreg_baseline(x_tr, y_tr, g_tr, n_calib),
        X, y_issue, groups, regimes=regimes, use_loso=True, max_splits=5,
    )

    wl_indices = [i for i, w in enumerate(windows) if w.workload_score is not None]
    if len(wl_indices) < 20:
        raise ValueError("Insufficient measured workload labels to train workload_model cleanly.")
    X_wl = X[wl_indices]
    y_wl = np.array([float(windows[i].workload_score) for i in wl_indices], dtype=np.float64)
    g_wl = groups[wl_indices]
    oof_load_subset, load_metrics = evaluate_workload_cv(_make_workload_reg, X_wl, y_wl, g_wl, use_loso=True, max_splits=5)

    final_load_model = _make_workload_reg()
    final_load_model.fit(X_wl, y_wl)

    # Preserve strict OOF predictions on measured-workload rows and out-of-sample inference elsewhere.
    if len(wl_indices) == len(windows):
        oof_load = oof_load_subset
    else:
        oof_load = np.clip(final_load_model.predict(X), 0.0, 1.0)
        oof_load[wl_indices] = oof_load_subset

    thresholds = tune_precision_thresholds(oof_hgb, oof_load, y_issue, regimes=regimes, min_precision=0.95)
    deployed_policy_metrics = evaluate_nested_policy_cv(
        windows,
        oof_hgb,
        oof_load,
        y_issue,
        groups,
        regimes,
        use_loso=True,
        max_splits=5,
        min_precision=0.95,
    )

    final_issue_model = _make_hgb_calibrated(X, y_issue, groups, n_calib)
    final_issue_model.fit(X, y_issue)

    tutortrace_real_metrics = None
    if tt_windows:
        X_tt_full = windows_to_matrix(tt_windows, feature_names=WINDOW_FEATURE_NAMES)
        active_cols = [
            j for j in range(X_tt_full.shape[1])
            if np.unique(X_tt_full[~np.isnan(X_tt_full[:, j]), j]).size >= 2
        ]
        if active_cols:
            X_tt = X_tt_full[:, active_cols]
            tt_cat = [new_i for new_i, orig_j in enumerate(active_cols) if orig_j in CATEGORICAL_FEATURE_INDICES]
            tt_mono = [MONOTONIC_CONSTRAINTS[orig_j] for orig_j in active_cols]
            y_tt = np.array([int(w.struggle_label) for w in tt_windows], dtype=np.int64)
            g_tt = np.array([w.user_id for w in tt_windows])
            r_tt = np.array([w.regime or "normal" for w in tt_windows])
            if len(np.unique(y_tt)) >= 2:
                _, tutortrace_real_metrics = evaluate_subject_cv(
                    lambda x_tr, y_tr, g_tr: _make_hgb_calibrated(x_tr, y_tr, g_tr, 3, cat_indices=tt_cat, mono_cst=tt_mono),
                    X_tt, y_tt, g_tt, regimes=r_tt, use_loso=False, max_splits=5,
                )

    synthetic_frac = round(float(np.mean([1.0 if w.is_synthetic else 0.0 for w in windows])), 4)
    metadata = {
        "version": "2.3.0",
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "selectedModel": "HistGradientBoostingClassifier (Grouped Sigmoid Calibrated)",
        "workloadModel": "HistGradientBoostingRegressor",
        "categoricalFeatures": CATEGORICAL_FEATURE_INDICES,
        "monotonicConstraints": MONOTONIC_CONSTRAINTS,
        "nativeNanRouting": True,
        "featureNames": WINDOW_FEATURE_NAMES,
        "windowCount": len(windows),
        "workloadWindowCount": len(wl_indices),
        "realTutorTraceWindows": len(tt_windows) if blend_tutortrace else 0,
        "tutortraceBenchmarkedWindows": len(tt_windows),
        "realProductionWindows": len(active_prod_windows),
        "loggedProductionWindowsAvailable": len(prod_windows),
        "subjectCount": int(len(np.unique(groups))),
        "syntheticFraction": synthetic_frac,
        "thresholds": thresholds,
        "deployedPolicyMetrics": deployed_policy_metrics,
        "primaryMetrics": hgb_metrics,
        "tutortraceRealMetrics": tutortrace_real_metrics,
        "baselineMetrics": {"LogisticRegression_Calibrated": lr_metrics},
        "workloadMetrics": load_metrics,
    }

    if save:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "issue_model": final_issue_model,
            "workload_model": final_load_model,
            "feature_names": WINDOW_FEATURE_NAMES,
            "metadata": metadata,
        }
        joblib.dump(bundle, artifacts_dir / "cognitive_trigger_bundle.joblib")
        (artifacts_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


# ---------------------------------------------------------------------------
# 5. Calibrated 14-Feature Snapshot Classifier Fallback
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "cursor_velocity", "erratic_bursts", "idle_seconds", "active_error_idle",
    "click_error_rate", "same_control_clicks", "validation_errors", "rapid_submit_count",
    "field_switches", "revisit_ratio", "edit_churn_rate", "completion_ratio",
    "progress_rate", "typing_steadiness",
]
CLASS_NAMES = ["normal", "deliberate", "genuine_struggle"]
_MODEL_BUNDLE = None


def _clip(arr, lo, hi):
    return np.clip(arr, lo, hi)


def generate_cognitive_dataset(n_samples: int = 12000, seed: int = 42):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    n_normal = int(n_samples * 0.35)
    n_delib = int(n_samples * 0.30)
    n_struggle = n_samples - n_normal - n_delib

    def add_rows(count, label, fn):
        for _ in range(count):
            rows.append(fn())
            labels.append(label)

    def sample_normal():
        sub = rng.choice(["steady", "idle_zero", "single_typo", "autofill_burst"], p=[0.48, 0.18, 0.18, 0.16])
        if sub == "autofill_burst":
            return [
                float(_clip(rng.normal(640, 220), 0, 1450)), 0, float(_clip(rng.uniform(0.1, 2.0), 0.0, 3.0)), 0.0,
                float(_clip(rng.beta(1.0, 30.0), 0.0, 0.06)), 1, 0, 0, int(_clip(rng.integers(3, 10), 2, 12)),
                float(_clip(rng.beta(1.0, 22.0), 0.0, 0.08)), float(_clip(rng.beta(1.0, 25.0), 0.0, 0.08)),
                float(_clip(rng.uniform(0.25, 1.0), 0.2, 1.0)), float(_clip(rng.uniform(5.0, 14.0), 3.5, 18.0)),
                float(_clip(rng.uniform(0.82, 1.0), 0.7, 1.0)),
            ]
        if sub == "idle_zero":
            return [
                0.0, 0, float(_clip(rng.uniform(0.0, 2.5), 0.0, 3.0)), 0.0, 0.0,
                int(rng.choice([0, 1])), 0, 0, 0, 0.0, 0.0,
                float(_clip(rng.uniform(0.0, 0.35), 0.0, 1.0)),
                float(_clip(rng.uniform(0.0, 1.2), 0.0, 2.0)),
                float(_clip(rng.uniform(0.0, 1.0), 0.0, 1.0)),
            ]
        if sub == "single_typo":
            return [
                float(_clip(rng.normal(480, 180), 40, 1100)), 0, float(_clip(rng.uniform(1.0, 4.5), 0.5, 5.5)),
                float(_clip(rng.uniform(0.5, 3.0), 0.0, 4.0)), float(_clip(rng.beta(1.1, 14.0), 0.0, 0.16)),
                1, 1, 0, int(_clip(rng.poisson(3.0) + 1, 0, 10)),
                float(_clip(rng.beta(1.2, 10.0), 0.0, 0.22)), float(_clip(rng.beta(1.3, 12.0), 0.0, 0.20)),
                float(_clip(rng.uniform(0.10, 0.90), 0.0, 1.0)), float(_clip(rng.normal(3.6, 1.1), 1.5, 9.0)),
                float(_clip(rng.uniform(0.68, 0.96), 0.0, 1.0)),
            ]
        completion = float(_clip(rng.uniform(0.08, 0.96), 0.0, 1.0))
        switches = int(_clip(rng.poisson(3.2) + 1, 0, 14))
        return [
            float(_clip(rng.normal(520, 210), 40, 1150)),
            int(_clip(rng.poisson(0.15), 0, 1)),
            float(_clip(rng.exponential(2.2), 0.0, 7.5)),
            0.0 if rng.random() < 0.92 else float(_clip(rng.uniform(0.2, 1.8), 0.0, 2.5)),
            float(_clip(rng.beta(1.1, 18.0), 0.0, 0.18)),
            int(_clip(rng.choice([1, 1, 1, 2]), 1, 2)),
            0 if rng.random() < 0.92 else 1,
            0 if rng.random() < 0.96 else 1,
            switches,
            float(_clip(rng.beta(1.2, 9.0), 0.0, 0.25)),
            float(_clip(rng.beta(1.4, 12.0), 0.0, 0.22)),
            completion,
            float(_clip(rng.normal(4.8, 1.5), 1.5, 11.0)),
            float(_clip(rng.uniform(0.72, 1.0), 0.0, 1.0)),
        ]

    def sample_deliberate():
        sub = rng.choice(["careful_reader", "fast_navigator", "playful_cursor", "intentional_review"], p=[0.35, 0.25, 0.20, 0.20])
        if sub == "careful_reader":
            return [
                float(_clip(rng.normal(240, 120), 10, 650)), 0, float(_clip(rng.uniform(7.5, 28.0), 6.0, 35.0)), 0.0,
                float(_clip(rng.beta(1.0, 30.0), 0.0, 0.08)), 1, 0, 0, int(_clip(rng.poisson(2.5), 0, 8)),
                float(_clip(rng.beta(1.1, 14.0), 0.0, 0.16)), float(_clip(rng.beta(1.2, 16.0), 0.0, 0.14)),
                float(_clip(rng.uniform(0.15, 0.90), 0.0, 1.0)), float(_clip(rng.uniform(1.2, 4.2), 0.5, 7.0)),
                float(_clip(rng.uniform(0.78, 1.0), 0.0, 1.0)),
            ]
        if sub == "fast_navigator":
            return [
                float(_clip(rng.uniform(1150, 2600), 900, 3200)), int(rng.choice([0, 0, 1])), float(_clip(rng.uniform(0.2, 2.5), 0.0, 4.0)), 0.0,
                float(_clip(rng.beta(1.0, 25.0), 0.0, 0.09)), int(_clip(rng.choice([1, 2, 2]), 1, 2)), 0, 0, int(_clip(rng.integers(3, 10), 2, 14)),
                float(_clip(rng.beta(1.1, 14.0), 0.0, 0.15)), float(_clip(rng.beta(1.1, 18.0), 0.0, 0.12)),
                float(_clip(rng.uniform(0.25, 1.0), 0.0, 1.0)), float(_clip(rng.uniform(5.5, 14.0), 3.5, 16.0)),
                float(_clip(rng.uniform(0.80, 1.0), 0.0, 1.0)),
            ]
        if sub == "playful_cursor":
            return [
                float(_clip(rng.uniform(1350, 2900), 1100, 3500)), int(_clip(rng.integers(2, 5), 2, 6)), float(_clip(rng.uniform(0.2, 3.5), 0.0, 4.5)), 0.0,
                float(_clip(rng.beta(1.0, 28.0), 0.0, 0.08)), 1, 0, 0, int(_clip(rng.integers(0, 3), 0, 4)),
                float(_clip(rng.beta(1.0, 18.0), 0.0, 0.12)), float(_clip(rng.beta(1.0, 20.0), 0.0, 0.10)),
                float(_clip(rng.uniform(0.10, 0.95), 0.0, 1.0)), float(_clip(rng.uniform(3.0, 9.0), 1.5, 12.0)),
                float(_clip(rng.uniform(0.75, 1.0), 0.0, 1.0)),
            ]
        return [
            float(_clip(rng.normal(680, 220), 150, 1300)), 0, float(_clip(rng.uniform(1.5, 6.5), 0.5, 8.0)), 0.0,
            float(_clip(rng.beta(1.0, 24.0), 0.0, 0.10)), 1, 0, 0, int(_clip(rng.integers(5, 13), 4, 16)),
            float(_clip(rng.uniform(0.10, 0.26), 0.05, 0.30)), float(_clip(rng.beta(1.2, 16.0), 0.0, 0.15)),
            float(_clip(rng.uniform(0.72, 1.0), 0.65, 1.0)), float(_clip(rng.uniform(3.2, 7.5), 2.0, 10.0)),
            float(_clip(rng.uniform(0.78, 1.0), 0.0, 1.0)),
        ]

    def sample_struggle():
        sub = rng.choice(["error_hesitation", "thrashing", "target_rage", "submit_loop", "lost_cursor"], p=[0.28, 0.24, 0.20, 0.14, 0.14])
        if sub == "error_hesitation":
            idle = float(_clip(rng.uniform(6.5, 26.0), 5.0, 35.0))
            return [
                float(_clip(rng.normal(420, 200), 20, 1100)), int(_clip(rng.poisson(0.6), 0, 3)), idle,
                float(_clip(idle * rng.uniform(0.55, 1.0), 3.0, 30.0)), float(_clip(rng.beta(2.0, 10.0), 0.05, 0.45)),
                int(_clip(rng.choice([1, 2, 2, 3]), 1, 4)), int(_clip(rng.integers(1, 5), 1, 6)), 0 if rng.random() < 0.7 else 1,
                int(_clip(rng.integers(2, 8), 1, 12)), float(_clip(rng.uniform(0.22, 0.65), 0.1, 0.85)),
                float(_clip(rng.uniform(0.24, 0.72), 0.12, 0.90)), float(_clip(rng.uniform(0.10, 0.78), 0.0, 0.90)),
                float(_clip(rng.uniform(0.4, 2.4), 0.1, 3.8)), float(_clip(rng.uniform(0.15, 0.58), 0.0, 0.75)),
            ]
        if sub == "thrashing":
            switches = int(_clip(rng.integers(5, 16), 4, 20))
            return [
                float(_clip(rng.normal(920, 340), 200, 1900)), int(_clip(rng.integers(1, 4), 0, 5)),
                float(_clip(rng.uniform(3.0, 12.0), 1.5, 18.0)), float(_clip(rng.uniform(1.5, 9.0), 0.5, 14.0)),
                float(_clip(rng.beta(2.4, 8.0), 0.08, 0.55)), int(_clip(rng.integers(2, 5), 1, 6)), int(_clip(rng.integers(1, 4), 1, 6)),
                int(rng.choice([0, 0, 1])), switches, float(_clip(rng.uniform(0.38, 0.85), 0.30, 0.95)),
                float(_clip(rng.uniform(0.32, 0.82), 0.22, 0.95)), float(_clip(rng.uniform(0.12, 0.72), 0.0, 0.85)),
                float(_clip(rng.uniform(0.3, 2.2), 0.1, 3.5)), float(_clip(rng.uniform(0.10, 0.48), 0.0, 0.65)),
            ]
        if sub == "target_rage":
            return [
                float(_clip(rng.normal(1250, 420), 400, 2600)), int(_clip(rng.integers(1, 5), 0, 6)),
                float(_clip(rng.uniform(1.0, 8.0), 0.0, 12.0)), float(_clip(rng.uniform(1.0, 6.0), 0.0, 10.0)),
                float(_clip(rng.uniform(0.28, 0.85), 0.20, 1.0)), int(_clip(rng.integers(3, 8), 3, 12)), int(_clip(rng.integers(1, 5), 1, 7)),
                int(rng.choice([0, 1, 1])), int(_clip(rng.integers(2, 9), 1, 14)), float(_clip(rng.uniform(0.20, 0.60), 0.05, 0.80)),
                float(_clip(rng.uniform(0.18, 0.55), 0.05, 0.80)), float(_clip(rng.uniform(0.10, 0.80), 0.0, 0.92)),
                float(_clip(rng.uniform(0.4, 2.6), 0.1, 4.0)), float(_clip(rng.uniform(0.15, 0.55), 0.0, 0.70)),
            ]
        if sub == "submit_loop":
            return [
                float(_clip(rng.normal(980, 320), 300, 2100)), int(_clip(rng.poisson(1.1), 0, 4)),
                float(_clip(rng.uniform(0.5, 6.0), 0.0, 10.0)), float(_clip(rng.uniform(1.5, 6.0), 0.5, 10.0)),
                float(_clip(rng.uniform(0.18, 0.60), 0.05, 0.85)), int(_clip(rng.integers(2, 6), 2, 8)), int(_clip(rng.integers(2, 6), 1, 8)),
                int(_clip(rng.integers(2, 5), 2, 7)), int(_clip(rng.integers(3, 10), 2, 15)), float(_clip(rng.uniform(0.25, 0.65), 0.10, 0.85)),
                float(_clip(rng.uniform(0.20, 0.60), 0.08, 0.80)), float(_clip(rng.uniform(0.25, 0.88), 0.10, 0.94)),
                float(_clip(rng.uniform(0.5, 2.8), 0.2, 4.2)), float(_clip(rng.uniform(0.20, 0.55), 0.0, 0.70)),
            ]
        return [
            float(_clip(rng.uniform(1450, 3000), 1200, 3500)), int(_clip(rng.integers(3, 7), 3, 9)),
            float(_clip(rng.uniform(3.0, 10.0), 1.5, 15.0)), float(_clip(rng.uniform(2.0, 8.0), 1.0, 12.0)),
            float(_clip(rng.uniform(0.18, 0.65), 0.10, 0.85)), int(_clip(rng.integers(2, 5), 1, 7)), int(_clip(rng.integers(1, 4), 1, 6)),
            int(rng.choice([0, 0, 1])), int(_clip(rng.integers(4, 13), 3, 18)), float(_clip(rng.uniform(0.30, 0.75), 0.20, 0.90)),
            float(_clip(rng.uniform(0.22, 0.65), 0.12, 0.85)), float(_clip(rng.uniform(0.10, 0.75), 0.0, 0.88)),
            float(_clip(rng.uniform(0.4, 2.3), 0.1, 3.6)), float(_clip(rng.uniform(0.12, 0.50), 0.0, 0.68)),
        ]

    add_rows(n_normal, 0, sample_normal)
    add_rows(n_delib, 1, sample_deliberate)
    add_rows(n_struggle, 2, sample_struggle)

    X = np.array(rows, dtype=np.float64)
    y = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _save_dataset_csv(X: np.ndarray, y: np.ndarray, path: Path = DATASET_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(FEATURE_NAMES + ["label", "label_name"])
        for row, lbl in zip(X, y):
            writer.writerow([round(float(v), 4) for v in row] + [int(lbl), CLASS_NAMES[int(lbl)]])


def train_and_evaluate(n_samples: int = 12000, save: bool = True):
    X, y = generate_cognitive_dataset(n_samples=n_samples, seed=42)
    if save:
        _save_dataset_csv(X, y, DATASET_PATH)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    candidates = {
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=220, max_depth=6, learning_rate=0.06, min_samples_leaf=25, l2_regularization=1.0, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=220, max_depth=12, min_samples_leaf=8, random_state=42, n_jobs=-1),
        "LogisticRegression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.5, random_state=42))]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    benchmarks = {}
    oof_best_probs = np.zeros((len(y_train), 3), dtype=np.float64)
    for name, est in candidates.items():
        oof_probs = np.zeros((len(y_train), 3), dtype=np.float64)
        for tr_idx, va_idx in cv.split(X_train, y_train):
            est.fit(X_train[tr_idx], y_train[tr_idx])
            oof_probs[va_idx] = est.predict_proba(X_train[va_idx])
        if name == "HistGradientBoosting":
            oof_best_probs = oof_probs
        oof_pred = np.argmax(oof_probs, axis=1)
        macro_f1 = float(f1_score(y_train, oof_pred, average="macro"))
        delib_fpr = float(np.mean(oof_pred[y_train == 1] == 2))
        benchmarks[name] = {"cv_macro_f1": round(macro_f1, 4), "cv_deliberate_fpr": round(delib_fpr, 4)}

    best_name = "HistGradientBoosting"
    best_est = candidates[best_name]

    # Select threshold strictly from training OOF probabilities (zero test-set leakage).
    best_tau = 0.65
    for tau in np.linspace(0.65, 0.85, 21):
        if float(np.mean(oof_best_probs[y_train == 1, 2] >= tau)) <= 0.015 and float(np.mean(oof_best_probs[y_train == 2, 2] >= tau)) >= 0.90:
            best_tau = float(round(tau, 3))
            break

    calibrated = CalibratedClassifierCV(best_est, method="sigmoid", cv=5)
    calibrated.fit(X_train, y_train)
    test_probs = calibrated.predict_proba(X_test)

    raw_pred = np.argmax(test_probs, axis=1)
    assist_pred = test_probs[:, 2] >= best_tau
    metadata = {
        "modelType": f"{best_name} (Calibrated Sigmoid)",
        "features": FEATURE_NAMES,
        "classes": CLASS_NAMES,
        "assistThreshold": best_tau,
        "datasetSamples": int(n_samples),
        "metrics": {
            "testAccuracy": round(float(np.mean(raw_pred == y_test)), 4),
            "testMacroF1": round(float(f1_score(y_test, raw_pred, average="macro")), 4),
            "strugglePrecision": round(float(precision_score(y_test == 2, assist_pred)), 4),
            "struggleRecall": round(float(recall_score(y_test == 2, assist_pred)), 4),
            "struggleEce": compute_ece((y_test == 2).astype(int), test_probs[:, 2], n_bins=10),
            "deliberateFalsePositiveRate": round(float(np.mean(assist_pred[y_test == 1])), 4),
            "normalFalsePositiveRate": round(float(np.mean(assist_pred[y_test == 0])), 4),
            "confusionMatrix": confusion_matrix(y_test, raw_pred).tolist(),
        },
        "benchmarks": benchmarks,
        "classificationReport": classification_report(y_test, raw_pred, target_names=CLASS_NAMES, output_dict=True),
    }

    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": calibrated, "metadata": metadata}, MODEL_JOBLIB_PATH)
        MODEL_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    global _MODEL_BUNDLE
    _MODEL_BUNDLE = {"model": calibrated, "metadata": metadata}
    return metadata


def load_cognitive_model():
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE
    if MODEL_JOBLIB_PATH.exists():
        _MODEL_BUNDLE = joblib.load(MODEL_JOBLIB_PATH)
        return _MODEL_BUNDLE
    return None


def extract_features(telemetry: dict) -> np.ndarray:
    t = telemetry if isinstance(telemetry, dict) else {}

    def num(key, default=0.0, lo=0.0, hi=1e6):
        raw = t.get(key)
        if raw is None or isinstance(raw, bool):
            return float(default)
        try:
            v = float(raw)
            return float(max(lo, min(hi, v))) if np.isfinite(v) else float(default)
        except (ValueError, TypeError):
            return float(default)

    vec = [
        num("cursorVelocity", num("cursor_velocity", 0.0), 0.0, 4000.0),
        num("erraticBursts", num("erratic_bursts", 0.0), 0.0, 20.0),
        num("idleSeconds", num("idle_seconds", 0.0), 0.0, 120.0),
        num("activeErrorIdle", num("active_error_idle", 0.0), 0.0, 120.0),
        num("clickErrorRate", num("click_error_rate", 0.0), 0.0, 1.0),
        num("sameControlClicks", num("same_control_clicks", 1.0), 0.0, 30.0),
        num("validationErrors", num("validation_errors", 0.0), 0.0, 30.0),
        num("rapidSubmitCount", num("rapid_submit_count", 0.0), 0.0, 20.0),
        num("fieldSwitches", num("field_switches", 0.0), 0.0, 100.0),
        num("revisitRatio", num("revisit_ratio", 0.0), 0.0, 1.0),
        num("editChurnRate", num("edit_churn_rate", 0.0), 0.0, 1.0),
        num("completionRatio", num("completion_ratio", 0.0), 0.0, 1.0),
        num("progressRate", num("progress_rate", 3.5), 0.0, 30.0),
        num("typingSteadiness", num("typing_steadiness", 0.9), 0.0, 1.0),
    ]
    return np.array([vec], dtype=np.float64)


def predict_cognitive_load(telemetry: dict) -> dict:
    bundle = load_cognitive_model()
    X = extract_features(telemetry)
    if bundle is None:
        err_idle, click_err, val_err, rapid_sub, revisit, churn = float(X[0, 3]), float(X[0, 4]), float(X[0, 6]), float(X[0, 7]), float(X[0, 9]), float(X[0, 10])
        raw = min(1.0, (err_idle * 0.06) + (val_err * 0.18) + (revisit * 0.35) + (churn * 0.35) + (click_err * 0.45) + (rapid_sub * 0.25))
        should_assist = raw >= 0.60
        return {
            "cognitiveScore": int(round(raw * 100)),
            "state": "genuine_struggle" if should_assist else "normal",
            "shouldAssist": should_assist,
            "confidence": round(raw if should_assist else (1.0 - raw), 4),
            "probabilities": {"normal": round(1.0 - raw, 4), "deliberate": 0.0, "genuine_struggle": round(raw, 4)},
            "threshold": 0.60,
            "model": "heuristic_fallback",
        }

    model, meta = bundle["model"], bundle["metadata"]
    tau = float(meta.get("assistThreshold", 0.60))
    probs = model.predict_proba(X)[0]
    p_norm, p_delib, p_struggle = float(probs[0]), float(probs[1]), float(probs[2])
    should_assist = bool(p_struggle >= tau)
    state = "genuine_struggle" if should_assist else ("deliberate" if p_delib >= p_norm else "normal")
    return {
        "cognitiveScore": int(round(min(100.0, max(0.0, p_struggle * 100.0)))),
        "state": state,
        "shouldAssist": should_assist,
        "confidence": round(max(p_norm, p_delib, p_struggle), 4),
        "probabilities": {"normal": round(p_norm, 4), "deliberate": round(p_delib, 4), "genuine_struggle": round(p_struggle, 4)},
        "threshold": tau,
        "model": meta.get("modelType", "ML"),
    }


# ---------------------------------------------------------------------------
# 6. Proactive Assistance Trigger & Policy Engine
# ---------------------------------------------------------------------------


@dataclass
class TriggerConfig:
    issue_threshold: float = 0.60
    load_threshold: float = 0.45
    high_confidence_bypass: float = 0.82
    min_sustained_windows: int = 2
    cooldown_seconds: float = 45.0
    max_assists_per_session: int = 3
    max_assists_per_task: int = 2
    dismissal_backoff_base_s: float = 60.0
    max_dismissal_rate: float = 0.75
    max_sessions: int = 2000
    session_ttl_seconds: float = 3600.0


@dataclass
class SessionAssistState:
    last_assist_at: Optional[float] = None
    last_event_ts: Optional[float] = None
    last_seen_wall: float = field(default_factory=time.monotonic)
    assists_in_session: int = 0
    assists_by_task: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    dismiss_count: int = 0
    ignore_count: int = 0
    accept_count: int = 0
    backoff_until: float = 0.0
    consecutive_high_windows: int = 0
    events: deque[TelemetryEvent] = field(default_factory=lambda: deque(maxlen=400))


class ProactiveTriggerEngine:
    """Stateful dual-output inference and proactive assistance policy engine."""

    def __init__(self, bundle_path: Path = DEFAULT_BUNDLE_PATH, config: Optional[TriggerConfig] = None):
        self.bundle_path = Path(bundle_path)
        self._bundle = None
        self.config = config or TriggerConfig()
        self._sessions: OrderedDict[tuple[str, str], SessionAssistState] = OrderedDict()
        self._lock = threading.Lock()
        self._load_bundle()

    def _load_bundle(self):
        if self.bundle_path.exists():
            self._bundle = joblib.load(self.bundle_path)
            thresh = (self._bundle.get("metadata") or {}).get("thresholds") or {}
            if "issue_threshold" in thresh:
                self.config.issue_threshold = float(thresh["issue_threshold"])
            if "load_threshold" in thresh:
                self.config.load_threshold = float(thresh["load_threshold"])

    def reload(self):
        with self._lock:
            self._bundle = None
            self._load_bundle()

    def _evict_expired_sessions_locked(self, wall_now: float):
        cutoff = wall_now - self.config.session_ttl_seconds
        expired = [k for k, st in self._sessions.items() if st.last_seen_wall < cutoff]
        for k in expired:
            self._sessions.pop(k, None)
        while len(self._sessions) > self.config.max_sessions:
            self._sessions.popitem(last=False)

    def get_session_state(self, user_id: str, session_id: str) -> SessionAssistState:
        wall_now = time.monotonic()
        key = (user_id, session_id)
        if key not in self._sessions:
            self._sessions[key] = SessionAssistState(last_seen_wall=wall_now)
        else:
            self._sessions.move_to_end(key)
            self._sessions[key].last_seen_wall = wall_now
        self._evict_expired_sessions_locked(wall_now)
        return self._sessions[key]

    def reset_session(self, user_id: str, session_id: str):
        with self._lock:
            self._sessions.pop((user_id, session_id), None)

    def mark_assist_shown(
        self,
        user_id: str,
        session_id: str,
        task_id: str = "policy",
        now: Optional[float] = None,
    ) -> dict:
        """Commit cooldown and assist counters when UI actually displays proactive assistance."""
        with self._lock:
            state = self.get_session_state(user_id, session_id)
            ts = float(now if now is not None else (state.last_event_ts if state.last_event_ts is not None else time.time()))
            state.last_assist_at = ts
            state.assists_in_session += 1
            state.assists_by_task[task_id] += 1
            state.consecutive_high_windows = 0
            return {
                "user_id": user_id,
                "session_id": session_id,
                "assists_used": state.assists_in_session,
                "cooldown_remaining_s": round(self.config.cooldown_seconds, 2),
            }

    def _predict_matrix(self, X: np.ndarray) -> tuple[float, float, str]:
        if self._bundle is None:
            row = X[-1]
            err_30 = 0.0 if np.isnan(row[2]) else float(row[2])
            streak = 0.0 if np.isnan(row[3]) else float(row[3])
            err_idle = 0.0 if np.isnan(row[6]) else float(row[6])
            undo_r = 0.0 if np.isnan(row[7]) else float(row[7])
            revisit = 0.0 if np.isnan(row[9]) else float(row[9])
            issue_p = float(np.clip((err_30 * 1.4) + (streak * 0.14) + (err_idle * 0.04) + (undo_r * 0.5) + (revisit * 0.5), 0.0, 0.99))
            load_s = float(np.clip(issue_p * 0.9, 0.05, 0.98))
            return issue_p, load_s, "heuristic_fallback"

        issue_prob = float(self._bundle["issue_model"].predict_proba(X)[-1, 1])
        load_score = float(np.clip(self._bundle["workload_model"].predict(X)[-1], 0.0, 1.0))
        model_name = (self._bundle.get("metadata") or {}).get("selectedModel", "HistGradientBoosting")
        return issue_prob, load_score, model_name

    @staticmethod
    def _derive_reasons_and_help(features: dict[str, Optional[float]], issue_prob: float, load_score: float) -> tuple[list[str], str, str]:
        reasons: list[str] = []
        err10 = float(features.get("error_rate_10s") or 0.0)
        err30 = float(features.get("error_rate_30s") or 0.0)
        streak = float(features.get("trailing_failure_streak") or 0.0)
        err_idle = float(features.get("error_coupled_idle_s_30s") or 0.0)
        undo_r = float(features.get("undo_backspace_ratio_30s") or 0.0)
        misclick_r = float(features.get("misclick_ratio_30s") or 0.0)
        revisit_r = float(features.get("task_revisit_ratio_30s") or 0.0)

        if streak >= 2 or err10 >= 0.25 or err30 >= 0.20:
            reasons.append("CONSECUTIVE_VALIDATION_ERRORS")
        if err_idle >= 4.0:
            reasons.append("ERROR_COUPLED_HESITATION")
        if revisit_r >= 0.28 or undo_r >= 0.25:
            reasons.append("BACKTRACK_EDIT_LOOP")
        if misclick_r >= 0.20:
            reasons.append("TARGET_MISCLICK_FRICTION")
        if load_score >= 0.65:
            reasons.append("HIGH_COGNITIVE_WORKLOAD")
        if not reasons and issue_prob >= 0.5:
            reasons.append("ELEVATED_TASK_FRICTION")

        if "BACKTRACK_EDIT_LOOP" in reasons or "HIGH_COGNITIVE_WORKLOAD" in reasons or len(reasons) >= 2:
            intervention = "guided_wizard"
        elif "CONSECUTIVE_VALIDATION_ERRORS" in reasons or "ERROR_COUPLED_HESITATION" in reasons:
            intervention = "inline_field_tip"
        elif reasons:
            intervention = "step_checklist"
        else:
            intervention = "none"

        summary = ", ".join(reasons) if reasons else "Session progressing normally"
        return reasons, summary, intervention

    def _apply_policy(
        self,
        state: SessionAssistState,
        task_id: str,
        issue_prob: float,
        load_score: float,
        features: dict[str, Optional[float]],
        model_name: str,
        now: float,
        commit_assist: bool = True,
    ) -> dict:
        reasons, summary, intervention = self._derive_reasons_and_help(features, issue_prob, load_score)
        crossed = (issue_prob >= self.config.issue_threshold) and (load_score >= self.config.load_threshold)

        if crossed:
            state.consecutive_high_windows += 1
        else:
            state.consecutive_high_windows = 0

        sustained_ok = (
            state.consecutive_high_windows >= self.config.min_sustained_windows
            or issue_prob >= self.config.high_confidence_bypass
        )

        cooldown_rem = 0.0
        if state.last_assist_at is not None:
            cooldown_rem = max(0.0, self.config.cooldown_seconds - (now - state.last_assist_at))
        if state.backoff_until > now:
            cooldown_rem = max(cooldown_rem, state.backoff_until - now)

        total_feedback = state.dismiss_count + state.ignore_count + state.accept_count
        dismiss_rate = (state.dismiss_count + state.ignore_count) / total_feedback if total_feedback >= 2 else 0.0

        policy_blocks: list[str] = []
        if cooldown_rem > 0.0:
            policy_blocks.append("COOLDOWN_ACTIVE")
        if state.assists_in_session >= self.config.max_assists_per_session:
            policy_blocks.append("SESSION_ASSIST_CAP_REACHED")
        if state.assists_by_task[task_id] >= self.config.max_assists_per_task:
            policy_blocks.append("TASK_ASSIST_CAP_REACHED")
        if dismiss_rate >= self.config.max_dismissal_rate:
            policy_blocks.append("DISMISSAL_RATE_BACKOFF")

        should_assist = bool(crossed and sustained_ok and not policy_blocks)
        if should_assist and commit_assist:
            state.last_assist_at = now
            state.assists_in_session += 1
            state.assists_by_task[task_id] += 1
            state.consecutive_high_windows = 0
            cooldown_rem = self.config.cooldown_seconds
        elif not crossed:
            intervention = "none"

        idle_s = float(features.get("max_idle_s_10s") or 0.0)
        err_idle_s = float(features.get("error_coupled_idle_s_30s") or 0.0)
        cvel = float(features.get("mean_cursor_velocity_10s") or 0.0)
        if crossed:
            regime_state = "genuine_struggle"
        elif (idle_s >= 6.0 and err_idle_s == 0.0) or (cvel >= 1100.0 and issue_prob < 0.35):
            regime_state = "deliberate"
        else:
            regime_state = "normal"

        return {
            "should_assist": should_assist,
            "issue_probability": round(issue_prob, 4),
            "cognitive_load": round(load_score, 4),
            "cognitive_load_score": int(round(load_score * 100.0)),
            "confidence": round(max(issue_prob, 1.0 - issue_prob), 4),
            "state": regime_state,
            "reason": summary if not policy_blocks else f"{summary} (suppressed: {', '.join(policy_blocks)})",
            "reason_codes": reasons + policy_blocks,
            "suggested_intervention": intervention,
            "suggested_help_type": intervention,
            "cooldown_remaining_s": round(cooldown_rem, 2),
            "assists_used": state.assists_in_session,
            "thresholds": {
                "issue_threshold": self.config.issue_threshold,
                "load_threshold": self.config.load_threshold,
            },
            "model": model_name,
        }

    def evaluate_features(
        self,
        user_id: str,
        session_id: str,
        task_id: str,
        features: dict[str, Optional[float]],
        now: Optional[float] = None,
        commit_assist: bool = True,
    ) -> dict:
        ts = float(now if now is not None else time.time())
        X = np.full((1, len(WINDOW_FEATURE_NAMES)), np.nan, dtype=np.float64)
        for j, name in enumerate(WINDOW_FEATURE_NAMES):
            if name == "task_code" and "task_code" not in features:
                X[0, j] = encode_task_id(task_id)
            else:
                val = features.get(name)
                if val is not None and np.isfinite(val):
                    X[0, j] = float(val)

        with self._lock:
            state = self.get_session_state(user_id, session_id)
            state.last_event_ts = ts
            issue_prob, load_score, model_name = self._predict_matrix(X)
            return self._apply_policy(state, task_id, issue_prob, load_score, features, model_name, ts, commit_assist=commit_assist)

    def ingest_event_and_evaluate(self, event: TelemetryEvent, commit_assist: bool = True) -> dict:
        with self._lock:
            state = self.get_session_state(event.user_id, event.session_id)
            eval_ts = max(float(state.last_event_ts or 0.0), float(event.timestamp))
            state.last_event_ts = eval_ts

            # Maintain strict ascending timestamp order so late/out-of-order packets do not corrupt sliding pruning.
            ordered = list(state.events)
            ordered.append(event)
            ordered.sort(key=lambda e: e.timestamp)
            max_ts = ordered[-1].timestamp
            cutoff = max_ts - 180.0
            ordered = [e for e in ordered if e.timestamp >= cutoff]
            state.events = deque(ordered[-400:], maxlen=400)

            windows = extract_windows(list(state.events), short_window_s=10.0, long_window_s=30.0, stride_s=5.0, min_events_in_long=2)
            if not windows:
                return {
                    "should_assist": False,
                    "issue_probability": 0.0,
                    "cognitive_load": 0.15,
                    "cognitive_load_score": 15,
                    "confidence": 1.0,
                    "state": "normal",
                    "reason": "Warming telemetry window",
                    "reason_codes": [],
                    "suggested_intervention": "none",
                    "suggested_help_type": "none",
                    "cooldown_remaining_s": 0.0,
                    "assists_used": state.assists_in_session,
                    "model": "warmup",
                }
            X = windows_to_matrix(windows[-1:], WINDOW_FEATURE_NAMES)
            issue_prob, load_score, model_name = self._predict_matrix(X)
            return self._apply_policy(state, event.task_id, issue_prob, load_score, windows[-1].features, model_name, eval_ts, commit_assist=commit_assist)

    def commit_auxiliary_assist(
        self,
        user_id: str,
        session_id: str,
        task_id: str,
        decision: dict,
        aux_prob: float,
        aux_score: int,
        commit_assist: bool = True,
        now: Optional[float] = None,
    ) -> dict:
        """Apply policy-checked auxiliary consensus override atomically under engine lock."""
        with self._lock:
            state = self.get_session_state(user_id, session_id)
            ts = float(now if now is not None else (state.last_event_ts if state.last_event_ts is not None else time.time()))
            cooldown_rem = 0.0
            if state.last_assist_at is not None:
                cooldown_rem = max(0.0, self.config.cooldown_seconds - (ts - state.last_assist_at))
            if state.backoff_until > ts:
                cooldown_rem = max(cooldown_rem, state.backoff_until - ts)
            total_feedback = state.dismiss_count + state.ignore_count + state.accept_count
            dismiss_rate = (state.dismiss_count + state.ignore_count) / total_feedback if total_feedback >= 2 else 0.0

            blocks: list[str] = []
            if cooldown_rem > 0.0:
                blocks.append("COOLDOWN_ACTIVE")
            if state.assists_in_session >= self.config.max_assists_per_session:
                blocks.append("SESSION_ASSIST_CAP_REACHED")
            if state.assists_by_task[task_id] >= self.config.max_assists_per_task:
                blocks.append("TASK_ASSIST_CAP_REACHED")
            if dismiss_rate >= self.config.max_dismissal_rate:
                blocks.append("DISMISSAL_RATE_BACKOFF")

            updated = dict(decision)
            if blocks:
                merged_codes = list(dict.fromkeys(list(updated.get("reason_codes", [])) + blocks))
                updated["should_assist"] = False
                updated["reason_codes"] = merged_codes
                updated["cooldown_remaining_s"] = round(cooldown_rem, 2)
                updated["assists_used"] = state.assists_in_session
                return updated

            updated["should_assist"] = True
            updated["state"] = "genuine_struggle"
            updated["issue_probability"] = max(float(updated.get("issue_probability", 0.0)), round(float(aux_prob), 4))
            updated["cognitive_load"] = max(float(updated.get("cognitive_load", 0.0)), round(float(aux_prob), 4))
            updated["cognitive_load_score"] = max(int(updated.get("cognitive_load_score", 0)), int(aux_score))
            if updated.get("suggested_intervention") == "none":
                updated["suggested_intervention"] = "guided_wizard"
                updated["suggested_help_type"] = "guided_wizard"
            if commit_assist:
                state.last_assist_at = ts
                state.assists_in_session += 1
                state.assists_by_task[task_id] += 1
                state.consecutive_high_windows = 0
                updated["assists_used"] = state.assists_in_session
                updated["cooldown_remaining_s"] = round(self.config.cooldown_seconds, 2)
            return updated

    @staticmethod
    def build_snapshot_features(telemetry: dict, task_id: str = "policy") -> dict[str, Optional[float]]:
        """Map camelCase/snake_case live snapshot telemetry onto WINDOW_FEATURE_NAMES consistently with window extraction."""
        t = telemetry if isinstance(telemetry, dict) else {}

        def _num(camel: str, snake: str, default: Optional[float] = 0.0) -> Optional[float]:
            raw = t.get(camel)
            if raw is None:
                raw = t.get(snake)
            if raw is None or isinstance(raw, bool):
                return default
            try:
                v = float(raw)
                return v if np.isfinite(v) else default
            except (ValueError, TypeError):
                return default

        total_clicks = max(1.0, _num("totalClicks", "total_clicks", 1.0) or 1.0)
        interactions = max(1.0, _num("interactions", "interactions", 1.0) or 1.0)
        val_errs = max(0.0, _num("validationErrors", "validation_errors", 0.0) or 0.0)
        click_err_rate = max(0.0, min(1.0, _num("clickErrorRate", "click_error_rate", 0.0) or 0.0))
        same_clicks = max(0.0, _num("sameControlClicks", "same_control_clicks", 1.0) or 1.0)
        idle_s = max(0.0, _num("idleSeconds", "idle_seconds", 0.0) or 0.0)
        err_idle_s = max(0.0, _num("activeErrorIdle", "active_error_idle", 0.0) or 0.0)
        edit_churn = max(0.0, min(1.0, _num("editChurnRate", "edit_churn_rate", 0.0) or 0.0))
        revisit = max(0.0, min(1.0, _num("revisitRatio", "revisit_ratio", 0.0) or 0.0))
        rapid_sub = max(0.0, _num("rapidSubmitCount", "rapid_submit_count", 0.0) or 0.0)
        bursts = max(0.0, _num("erraticBursts", "erratic_bursts", 0.0) or 0.0)
        cvel = _num("cursorVelocity", "cursor_velocity", None)
        if cvel is not None and cvel <= 0.0:
            cvel = None
        prog_rate = max(0.0, _num("progressRate", "progress_rate", 3.5) or 3.5)

        eff_actions = max(6.0, interactions, total_clicks)
        err_rate = min(1.0, (val_errs / eff_actions) + (click_err_rate * 0.55) + (rapid_sub * 0.22))
        unfixed_idle_factor = 1.0 if err_idle_s >= 8.0 else 0.5
        streak = min(10.0, (val_errs * unfixed_idle_factor if val_errs <= 1.0 and rapid_sub == 0.0 else val_errs) + (1.0 if click_err_rate >= 0.25 else 0.0) + max(0.0, same_clicks - 2.0))
        max_retry = min(10.0, max(0.0, val_errs - 1.0) + rapid_sub + max(0.0, same_clicks - 1.0))

        has_issue_context = (val_errs >= 1.0 or click_err_rate >= 0.15 or rapid_sub >= 1.0 or edit_churn >= 0.25 or revisit >= 0.30)
        if not has_issue_context:
            effective_err_idle = 0.0
        elif err_idle_s > 0.0:
            effective_err_idle = err_idle_s
        elif edit_churn >= 0.25 or revisit >= 0.30:
            effective_err_idle = idle_s
        else:
            effective_err_idle = 0.0

        effective_idle = max(idle_s, effective_err_idle)

        return {
            "task_code": encode_task_id(task_id),
            "error_rate_10s": round(err_rate, 4),
            "error_rate_30s": round(err_rate * 0.9, 4),
            "trailing_failure_streak": streak,
            "max_retry_30s": max_retry,
            "max_idle_s_10s": round(effective_idle, 3),
            "error_coupled_idle_s_30s": round(effective_err_idle, 3),
            "undo_backspace_ratio_30s": round(min(1.0, edit_churn), 4),
            "misclick_ratio_30s": round(min(1.0, click_err_rate), 4),
            "task_revisit_ratio_30s": round(min(1.0, revisit), 4),
            "action_velocity_10s": round(min(3.0, interactions / 10.0), 4),
            "action_velocity_drop": round(max(0.0, (4.0 - prog_rate) * 0.15), 4),
            "cursor_bursts_10s": bursts,
            "mean_cursor_velocity_10s": cvel,
            "mean_dwell_s_30s": round(max(1.5, effective_idle + (10.0 / max(1.0, total_clicks))), 3),
            "cursor_vel_z_user": _num("cursorVelZ", "cursor_vel_z_user", None),
            "hr_z_user": _num("hrZ", "hr_z_user", None),
            "hrv_z_user": _num("hrvZ", "hrv_z_user", None),
            "eda_z_user": _num("edaZ", "eda_z_user", None),
            "gaze_fixation_z_user": _num("gazeFixationZ", "gaze_fixation_z_user", None),
            "delta_error_rate": 0.0,
            "delta_idle_s": 0.0,
        }

    def evaluate_snapshot(
        self,
        telemetry: dict,
        user_id: str = "anon",
        session_id: str = "default",
        task_id: str = "policy",
        now: Optional[float] = None,
        commit_assist: bool = True,
    ) -> dict:
        features = self.build_snapshot_features(telemetry, task_id=task_id)
        return self.evaluate_features(user_id=user_id, session_id=session_id, task_id=task_id, features=features, now=now, commit_assist=commit_assist)

    def record_feedback(
        self,
        user_id: str,
        session_id: str,
        action: Literal["accepted", "dismissed", "ignored", "helpful"],
        now: Optional[float] = None,
    ) -> dict:
        with self._lock:
            state = self.get_session_state(user_id, session_id)
            if now is not None:
                ts = float(now)
            elif state.last_event_ts is not None and state.last_event_ts < 1_000_000_000.0:
                ts = state.last_event_ts
            else:
                ts = time.time()
            if action in ("dismissed", "ignored"):
                if action == "dismissed":
                    state.dismiss_count += 1
                else:
                    state.ignore_count += 1
                exponent = min(4, state.dismiss_count + state.ignore_count - 1)
                backoff_s = self.config.dismissal_backoff_base_s * (2 ** exponent)
                state.backoff_until = max(state.backoff_until, ts + backoff_s)
            elif action in ("accepted", "helpful"):
                state.accept_count += 1
                state.backoff_until = 0.0
            return {
                "user_id": user_id,
                "session_id": session_id,
                "action": action,
                "dismiss_count": state.dismiss_count,
                "ignore_count": state.ignore_count,
                "accept_count": state.accept_count,
                "backoff_remaining_s": round(max(0.0, state.backoff_until - ts), 2),
            }


_DEFAULT_ENGINE: Optional[ProactiveTriggerEngine] = None


def get_trigger_engine() -> ProactiveTriggerEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = ProactiveTriggerEngine()
    return _DEFAULT_ENGINE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AuraGen Cognitive-Load & Trigger Models.")
    parser.add_argument("--snapshot", action="store_true", help="Train the 14-feature snapshot classifier instead of the window trigger bundle.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional public cognitive-load CSV path.")
    parser.add_argument("--jsonl", type=Path, default=None, help="Optional JSONL telemetry log path.")
    parser.add_argument("--db", type=Path, default=DATA_DIR / "auragen.db", help="Optional production SQLite DB path for blending labeled telemetry logs.")
    args = parser.parse_args()
    if args.snapshot:
        print(json.dumps(train_and_evaluate(), indent=2))
    else:
        print(json.dumps(train_pipeline(csv_path=args.csv, jsonl_path=args.jsonl, db_path=args.db), indent=2))
