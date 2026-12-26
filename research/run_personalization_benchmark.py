"""Controlled Personalization Benchmark for AuraResolve.

Tests whether identical user problems receive distinct, preference-aligned
interventions and routing tiers across controlled UserPreferenceProfile presets.
Automated unit-level evidence only — NOT a human preference study.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import adaptation  # noqa: E402

OUT_PATH = ROOT / "research" / "results" / "personalization_benchmark.json"

PROFILES = [
    ("beginner_guided_detailed", adaptation.UserPreferenceProfile(
        user_id="p_beginner", layout_density="spacious", interface_detail="detailed",
        workflow_style="step_by_step", explanation_length="detailed",
        ai_assistance_level="proactive", accessibility_mode="standard",
    )),
    ("experienced_direct_compact", adaptation.UserPreferenceProfile(
        user_id="p_expert", layout_density="compact", interface_detail="simple",
        workflow_style="direct", explanation_length="short",
        ai_assistance_level="balanced", accessibility_mode="standard",
    )),
    ("accessibility_high_clarity", adaptation.UserPreferenceProfile(
        user_id="p_a11y", layout_density="spacious", interface_detail="simple",
        workflow_style="step_by_step", explanation_length="detailed",
        ai_assistance_level="balanced", accessibility_mode="high_clarity",
    )),
    ("minimal_ai_autonomy", adaptation.UserPreferenceProfile(
        user_id="p_minimal", layout_density="compact", interface_detail="simple",
        workflow_style="direct", explanation_length="short",
        ai_assistance_level="minimal", accessibility_mode="standard",
    )),
]

def main() -> None:
    # Identical underlying problem: kyc:idNumber repeated validation/format struggle
    feats = {
        "error_rate_30s": 0.35,
        "undo_backspace_ratio_30s": 0.30,
        "error_coupled_idle_s_30s": 4.5,
        "max_retry_30s": 2.0,
    }
    prof = adaptation.infer_friction_profile(feats, 0.86, 0.72, "kyc", "idNumber")
    ctx = adaptation.build_context_vector(prof, feats, task_complexity=0.6)

    rows = []
    chosen_strategies = set()
    chosen_tiers = set()
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "pers.db"
        bandit = adaptation.LinUCBPolicyEngine(db)
        base_dec = bandit.select_strategy(ctx, prof)

        for label, pref in PROFILES:
            adjusted = {
                s: round(v + adaptation.preference_bonus(s, pref), 5)  # type: ignore[arg-type]
                for s, v in base_dec.scores.items()
            }
            best_strat = max(adjusted, key=lambda s: adjusted[s])
            tier = adaptation.route_diagnosis_tier(prof, [], pref, ollama_available=True, complexity=0.6)
            chosen_strategies.add(best_strat)
            chosen_tiers.add(tier)
            rows.append({
                "profile": label,
                "workflow_style": pref.workflow_style,
                "explanation_length": pref.explanation_length,
                "accessibility_mode": pref.accessibility_mode,
                "ai_assistance_level": pref.ai_assistance_level,
                "selected_strategy": best_strat,
                "route_tier": tier,
                "preference_bonus_applied": adaptation.preference_bonus(best_strat, pref),  # type: ignore[arg-type]
                "top3_scores": dict(sorted(adjusted.items(), key=lambda kv: -kv[1])[:3]),
            })

    result = {
        "type": "automated_personalization_benchmark",
        "disclaimer": "Deterministic cold-start policy test with identical friction input; NOT a human preference study.",
        "problem_category": prof.friction_category,
        "affected_component": prof.affected_component,
        "distinct_strategies_selected": len(chosen_strategies),
        "distinct_route_tiers_selected": len(chosen_tiers),
        "minimal_ai_skips_llm": any(r["profile"] == "minimal_ai_autonomy" and r["route_tier"] == "deterministic_logic" for r in rows),
        "profiles": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
