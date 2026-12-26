"""Real Human-Subject Research Evaluation & Counterbalanced NASA-TLX Framework.

Supports IRB-ready anonymous data collection strictly separated from simulations:
  - Anonymous participant IDs + explicit consent flag
  - Balanced Latin-Square counterbalancing across 4 interface conditions:
      A_static, B_rule_based, C_ollama_adaptive, D_personalized_self_healing
  - Task completion time, completion status, validation errors, intervention
    accept/reject/resolution tracking, satisfaction (1-5), and 6-item Raw NASA-TLX
  - Anonymized JSON export keeping real vs. simulated records strictly isolated
"""

from __future__ import annotations

import contextlib
import json
import secrets
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

StudyCondition = Literal[
    "A_static",
    "B_rule_based",
    "C_ollama_adaptive",
    "D_personalized_self_healing",
]

# Balanced 4x4 Williams/Latin-Square orderings to mitigate learning & fatigue effects
LATIN_SQUARE_4: tuple[tuple[StudyCondition, ...], ...] = (
    ("A_static", "B_rule_based", "D_personalized_self_healing", "C_ollama_adaptive"),
    ("B_rule_based", "C_ollama_adaptive", "A_static", "D_personalized_self_healing"),
    ("C_ollama_adaptive", "D_personalized_self_healing", "B_rule_based", "A_static"),
    ("D_personalized_self_healing", "A_static", "C_ollama_adaptive", "B_rule_based"),
)


class ConsentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    participant_code: str = Field(..., min_length=2, max_length=40)
    consent_given: bool
    is_simulated: bool = False


class NasaTlxScores(BaseModel):
    """6-item NASA-TLX workload ratings (0-100 scale; unweighted Raw TLX)."""

    model_config = ConfigDict(extra="forbid")
    mental_demand: float = Field(..., ge=0.0, le=100.0)
    physical_demand: float = Field(..., ge=0.0, le=100.0)
    temporal_demand: float = Field(..., ge=0.0, le=100.0)
    performance: float = Field(..., ge=0.0, le=100.0)
    effort: float = Field(..., ge=0.0, le=100.0)
    frustration: float = Field(..., ge=0.0, le=100.0)

    def raw_tlx(self) -> float:
        vals = (
            self.mental_demand,
            self.physical_demand,
            self.temporal_demand,
            self.performance,
            self.effort,
            self.frustration,
        )
        return round(sum(vals) / 6.0, 2)


class StudyTrialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    participant_code: str
    condition: StudyCondition
    scenario_id: str = Field(..., min_length=1, max_length=60)
    completion_time_s: float = Field(..., ge=0.0, le=7200.0)
    completed: bool
    validation_errors: int = Field(default=0, ge=0, le=500)
    interventions_shown: int = Field(default=0, ge=0, le=50)
    interventions_accepted: int = Field(default=0, ge=0, le=50)
    interventions_rejected: int = Field(default=0, ge=0, le=50)
    problem_resolved: bool = True
    satisfaction_1_to_5: Optional[int] = Field(default=None, ge=1, le=5)
    nasa_tlx: Optional[NasaTlxScores] = None
    is_simulated: bool = False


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


def init_study_tables(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_participants (
                participant_code TEXT PRIMARY KEY,
                consent_given INTEGER NOT NULL,
                order_index INTEGER NOT NULL,
                condition_order_json TEXT NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 0,
                enrolled_ts REAL NOT NULL,
                withdrawn_ts REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_trials (
                trial_id TEXT PRIMARY KEY,
                participant_code TEXT NOT NULL,
                condition TEXT NOT NULL,
                scenario_id TEXT NOT NULL,
                completion_time_s REAL NOT NULL,
                completed INTEGER NOT NULL,
                validation_errors INTEGER NOT NULL,
                interventions_shown INTEGER NOT NULL,
                interventions_accepted INTEGER NOT NULL,
                interventions_rejected INTEGER NOT NULL,
                problem_resolved INTEGER NOT NULL,
                satisfaction_1_to_5 INTEGER,
                raw_nasa_tlx REAL,
                nasa_tlx_json TEXT,
                is_simulated INTEGER NOT NULL DEFAULT 0,
                ts REAL NOT NULL
            )
        """)
        columns = {str(r[1]) for r in conn.execute("PRAGMA table_info(study_participants)")}
        if "withdrawn_ts" not in columns:
            conn.execute("ALTER TABLE study_participants ADD COLUMN withdrawn_ts REAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_sequence_allocations (
                allocation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_index INTEGER NOT NULL,
                allocated_ts REAL NOT NULL
            )
        """)


def enroll_participant(db_path: Path, req: ConsentRequest) -> dict:
    if not req.consent_given:
        raise ValueError("Explicit informed consent is required before enrollment.")
    init_study_tables(db_path)
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM study_participants WHERE participant_code = ?",
            (req.participant_code,),
        ).fetchone()
        if existing:
            return {
                "participant_code": existing["participant_code"],
                "consent_given": bool(existing["consent_given"]),
                "condition_order": json.loads(existing["condition_order_json"]),
                "is_simulated": bool(existing["is_simulated"]),
            }
        counts = {int(r[0]): int(r[1]) for r in conn.execute(
            "SELECT order_index, COUNT(*) FROM study_sequence_allocations GROUP BY order_index"
        )}
        minimum = min(counts.get(i, 0) for i in range(len(LATIN_SQUARE_4)))
        candidates = [i for i in range(len(LATIN_SQUARE_4)) if counts.get(i, 0) == minimum]
        order_idx = secrets.choice(candidates)
        order = list(LATIN_SQUARE_4[order_idx])
        conn.execute("INSERT INTO study_sequence_allocations(order_index, allocated_ts) VALUES (?, ?)", (order_idx, time.time()))
        conn.execute(
            """INSERT INTO study_participants(participant_code, consent_given, order_index, condition_order_json, is_simulated, enrolled_ts)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (req.participant_code, 1, order_idx, json.dumps(order), int(req.is_simulated), time.time()),
        )
    return {
        "participant_code": req.participant_code,
        "consent_given": True,
        "condition_order": order,
        "is_simulated": req.is_simulated,
    }


def record_trial(db_path: Path, trial: StudyTrialRecord) -> dict:
    init_study_tables(db_path)
    with _connect(db_path) as conn:
        p = conn.execute(
            "SELECT consent_given, is_simulated FROM study_participants WHERE participant_code = ?",
            (trial.participant_code,),
        ).fetchone()
        if not p or not p["consent_given"]:
            raise PermissionError("Participant not enrolled with valid consent.")
        if conn.execute("SELECT withdrawn_ts FROM study_participants WHERE participant_code = ?", (trial.participant_code,)).fetchone()[0] is not None:
            raise PermissionError("Participant has withdrawn from the study.")
        tid = f"tr-{uuid.uuid4().hex[:10]}"
        raw_tlx = trial.nasa_tlx.raw_tlx() if trial.nasa_tlx else None
        tlx_json = trial.nasa_tlx.model_dump_json() if trial.nasa_tlx else None
        is_sim = int(bool(trial.is_simulated or p["is_simulated"]))
        conn.execute(
            """INSERT INTO study_trials(
                trial_id, participant_code, condition, scenario_id, completion_time_s,
                completed, validation_errors, interventions_shown, interventions_accepted,
                interventions_rejected, problem_resolved, satisfaction_1_to_5,
                raw_nasa_tlx, nasa_tlx_json, is_simulated, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                tid, trial.participant_code, trial.condition, trial.scenario_id,
                trial.completion_time_s, int(trial.completed), trial.validation_errors,
                trial.interventions_shown, trial.interventions_accepted,
                trial.interventions_rejected, int(trial.problem_resolved),
                trial.satisfaction_1_to_5, raw_tlx, tlx_json, is_sim, time.time(),
            ),
        )
    return {"trial_id": tid, "raw_nasa_tlx": raw_tlx, "is_simulated": bool(is_sim)}


def withdraw_participant(db_path: Path, participant_code: str, delete_records: bool = True) -> dict:
    """Withdraw a participant and optionally erase their identifiable study records."""
    init_study_tables(db_path)
    with _connect(db_path) as conn:
        exists = conn.execute("SELECT 1 FROM study_participants WHERE participant_code = ?", (participant_code,)).fetchone()
        if not exists:
            raise KeyError("Unknown participant code.")
        if delete_records:
            conn.execute("DELETE FROM study_trials WHERE participant_code = ?", (participant_code,))
            conn.execute("DELETE FROM study_participants WHERE participant_code = ?", (participant_code,))
            return {"withdrawn": True, "records_deleted": True}
        conn.execute("UPDATE study_participants SET consent_given=0, withdrawn_ts=? WHERE participant_code=?", (time.time(), participant_code))
        return {"withdrawn": True, "records_deleted": False}


def export_anonymized_study_data(db_path: Path, include_simulated: bool = False) -> dict:
    init_study_tables(db_path)
    with _connect(db_path) as conn:
        where = "" if include_simulated else "WHERE is_simulated = 0"
        rows = [dict(r) for r in conn.execute(f"SELECT * FROM study_trials {where} ORDER BY ts ASC").fetchall()]
        real_n = conn.execute("SELECT COUNT(*) FROM study_trials WHERE is_simulated = 0").fetchone()[0]
        sim_n = conn.execute("SELECT COUNT(*) FROM study_trials WHERE is_simulated = 1").fetchone()[0]
    for row in rows:
        row.pop("participant_code", None)
        row.pop("nasa_tlx_json", None)
    return {
        "schema_version": "1.0.0",
        "real_human_trials_total": int(real_n),
        "simulated_trials_total": int(sim_n),
        "include_simulated": bool(include_simulated),
        "trials": rows,
        "note": "Participant identifiers and raw questionnaire payloads are omitted; simulated records are separated via is_simulated.",
    }
