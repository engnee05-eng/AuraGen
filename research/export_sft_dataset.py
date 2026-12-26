"""Versioned, PII-Safe LoRA/QLoRA SFT Dataset Exporter & Validator.

Exports resolved adaptation episodes from SQLite into validated JSONL datasets
ready for external GPU fine-tuning (e.g., Kaggle/Colab T4).
Guarantees:
  - Strict separation of 'real_user' vs 'runtime_telemetry_unverified' data origins
  - Regex PII scrubbing (emails, PAN-like IDs, phone numbers, Aadhaar-like digits)
  - Content-hash duplicate detection and removal
  - Deterministic session/participant-level train / val / test splitting (zero leakage)
  - Treats >=200 verified human records strictly as an eligibility gate, not proof of sufficiency
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "auragen.db"
OUT_DIR = ROOT / "research" / "datasets"

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[REDACTED_PAN]"),
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[REDACTED_ID12]"),
    (re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
)


def scrub_pii(text: str) -> tuple[str, int]:
    """Redact common PII tokens from exported text fields."""
    count = 0
    out = str(text or "")
    for pat, repl in _PII_PATTERNS:
        out, n = pat.subn(repl, out)
        count += n
    return out, count


def _assign_group_split(group_key: str) -> str:
    """Deterministic hash-based 70/15/15 split by session/participant to prevent leakage."""
    bucket = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def export_dataset(db_path: Path = DB_PATH, out_dir: Path = OUT_DIR, version: str = "v1.0.0") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"auragen_diagnosis_sft_{version}.jsonl"
    manifest_path = out_dir / f"auragen_diagnosis_sft_{version}.manifest.json"

    rows = []
    if db_path.exists():
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "adaptation_episodes" in tables:
                rows = conn.execute(
                    "SELECT * FROM adaptation_episodes WHERE reward IS NOT NULL ORDER BY ts ASC"
                ).fetchall()
        finally:
            conn.close()

    exported = 0
    real_count = 0
    syn_count = 0
    skipped = 0
    duplicates_removed = 0
    pii_redactions = 0
    seen_hashes: set[str] = set()
    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    lines: list[str] = []
    split_lines: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for r in rows:
        try:
            diag = json.loads(r["diagnosis_json"])
            feats = json.loads(r["features_json"])
            is_real = (r["outcome_source"] == "human_study")
            origin = "real_user" if is_real else "runtime_telemetry_unverified"
            raw_prompt = (
                f"comp={r['component']} cat={r['friction_category']} "
                f"score={round(float(r['friction_score']), 1)} "
                f"err30={feats.get('error_rate_30s', 0)} churn={feats.get('undo_backspace_ratio_30s', 0)}"
            )
            prompt, n1 = scrub_pii(raw_prompt)
            raw_cause, n2 = scrub_pii(diag.get("likely_cause", ""))
            pii_redactions += n1 + n2

            dedup_key = hashlib.sha256(f"{origin}|{prompt}|{r['strategy']}|{bool(r['improved'])}".encode("utf-8")).hexdigest()
            if dedup_key in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(dedup_key)

            completion = json.dumps({
                "likely_cause": raw_cause,
                "responsible_component": diag.get("responsible_component", r["component"]),
                "supporting_evidence": [scrub_pii(str(e))[0] for e in diag.get("supporting_evidence", [])],
                "recommended_strategy": r["strategy"],
                "outcome_improved": bool(r["improved"]),
            }, ensure_ascii=False)

            group_key = str(r["session_id"] or r["episode_id"])
            split_name = _assign_group_split(group_key)
            rec = {
                "episode_id": r["episode_id"],
                "group_key_hash": hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:12],
                "split": split_name,
                "data_origin": origin,
                "reward": r["reward"],
                "improved": bool(r["improved"]),
                "messages": [
                    {"role": "system", "content": "AuraGen UX friction diagnostician. Output grounded JSON only."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ],
            }
            line = json.dumps(rec, ensure_ascii=False)
            lines.append(line)
            split_lines[split_name].append(line)
            split_counts[split_name] += 1
            exported += 1
            if is_real:
                real_count += 1
            else:
                syn_count += 1
        except Exception:
            skipped += 1

    content = "\n".join(lines) + ("\n" if lines else "")
    jsonl_path.write_text(content, encoding="utf-8")
    for sname, slines in split_lines.items():
        (out_dir / f"auragen_diagnosis_sft_{version}.{sname}.jsonl").write_text(
            "\n".join(slines) + ("\n" if slines else ""), encoding="utf-8"
        )
    sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()

    manifest = {
        "dataset_version": version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "jsonl_file": jsonl_path.name,
        "sha256": sha256,
        "total_records": exported,
        "verified_real_human_records": real_count,
        "unverified_or_runtime_records": syn_count,
        "duplicates_removed": duplicates_removed,
        "pii_redactions_applied": pii_redactions,
        "skipped_invalid_records": skipped,
        "split_counts": split_counts,
        "split_strategy": "deterministic_group_hash_70_15_15_by_session",
        "training_eligible_for_gpu_qlora": real_count >= 200,
        "training_ready_for_gpu_qlora": real_count >= 200,
        "note": (
            "200 verified human-study records is an initial eligibility threshold, NOT proof of "
            "statistical sufficiency. External GPU QLoRA fine-tuning should be evaluated against "
            "prompt-only and RAG-enhanced baselines on held-out participants."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(export_dataset(), indent=2))
