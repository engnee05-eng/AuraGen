"""Deterministic scenario checks for diagnosis routing and intervention choice.

Automated synthetic benchmark only; outcome success is not human validation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import adaptation

CASES = [
    ("confusing_field", "validation_format_struggle", "kyc:idNumber", "error_correction_workflow", {"error_rate_30s": .32, "undo_backspace_ratio_30s": .38, "max_retry_30s": 3}),
    ("repeated_validation", "rage_repeat_failure", "contact:pincode", "guided_wizard", {"error_rate_30s": .45, "max_retry_30s": 4, "misclick_ratio_30s": .2, "cursor_bursts_10s": 2}),
    ("missing_prerequisite", "hesitation_stall", "kyc:idNumber", "contextual_guided_input", {"error_coupled_idle_s_30s": 8, "max_idle_s_10s": 10}),
    ("difficult_navigation", "navigation_loop_confusion", "coverage:sumInsured", "single_column_focus", {"task_revisit_ratio_30s": .42}),
    ("complex_workflow", "navigation_loop_confusion", "form:workflow", "single_column_focus", {"task_revisit_ratio_30s": .4}),
    ("information_overload", "exploration_unfamiliarity", "coverage:options", "contextual_explanation", {"undo_backspace_ratio_30s": .27, "task_revisit_ratio_30s": .2}),
    ("unresponsive_control", "rage_repeat_failure", "contact:submit", "guided_wizard", {"max_retry_30s": 4, "misclick_ratio_30s": .2, "cursor_bursts_10s": 2}),
    ("accessibility_difficulty", "accidental_input", "contact:pincode", "progressive_disclosure", {"misclick_ratio_30s": .38}),
    ("conflicting_preferences", "validation_format_struggle", "kyc:idNumber", "error_correction_workflow", {"error_rate_30s": .3, "undo_backspace_ratio_30s": .3}),
    ("incorrect_input", "validation_format_struggle", "kyc:idNumber", "error_correction_workflow", {"error_rate_30s": .28, "max_retry_30s": 2}),
    ("normal_no_intervention", "calm_normal", "form", "progressive_disclosure", {}),
]

def main() -> None:
    rows = []
    for name, expected, component, strategy, f in CASES:
        prof = adaptation.infer_friction_profile(f, .85 if expected != "calm_normal" else .05,
            .7 if expected != "calm_normal" else .05, component.split(":")[0], component.split(":")[-1] if ":" in component else "")
        diag = adaptation.deterministic_diagnosis(prof)
        rows.append({"scenario": name, "expected_category": expected, "predicted_category": prof.friction_category,
            "expected_component": component, "predicted_component": prof.affected_component,
            "expected_strategy": strategy, "predicted_strategy": diag.recommended_strategy,
            "correct_category": prof.friction_category == expected,
            "correct_component": prof.affected_component == component,
            "correct_strategy": diag.recommended_strategy == strategy,
            "no_intervention_route": prof.friction_category in ("calm_normal", "deliberate_reading"),
            "confidence": prof.confidence_score, "evidence": [e.signal for e in prof.supporting_evidence]})
    result = {"type": "deterministic_synthetic_scenario_benchmark", "n": len(rows), "seed": None,
        "category_accuracy": sum(r["correct_category"] for r in rows)/len(rows),
        "component_accuracy": sum(r["correct_component"] for r in rows)/len(rows),
        "strategy_accuracy": sum(r["correct_strategy"] for r in rows)/len(rows), "scenarios": rows,
        "limitations": ["Expected labels are authored synthetic cases, not independent human annotations.",
          "No browser execution or human outcome is measured.", "Several scenario labels deliberately share the current deterministic profile rules."]}
    out = ROOT / "research" / "results" / "scenario_benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
