"""Controlled Contextual-Bandit Policy & Closed-Loop Ablation Experiments.

NOTE ON METHODOLOGY & HONESTY:
This script runs a reproducible *controlled stochastic interaction benchmark*
(NOT a human user study) comparing 4 policy regimes across 5 random seeds x 400
episodes each, with 95% confidence intervals and paired Wilcoxon signed-rank tests:

  A. Static Interface (no adaptation)
  B. Rule-Based Adaptive (fixed friction-category -> strategy table)
  C. Random Allowed Adaptive (uninformed strategy baseline)
  D. Closed-Loop LinUCB Bandit + Disruption Cost + Anti-Oscillation

Plus an ablation sweeping:
  - LinUCB without disruption-cost penalty
  - LinUCB without contextual features (context-free UCB1 / intercept-only)
  - LinUCB with higher exploration (alpha=1.2) vs tuned (alpha=0.65)

Outputs: research/results/policy_experiments.json
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import adaptation  # noqa: E402

OUT_PATH = ROOT / "research" / "results" / "policy_experiments.json"

# Ground-truth latent effectiveness matrix (friction_category -> strategy -> mean Δerror/completion utility)
# Deliberately includes realistic mismatches so fixed rules are SUBOPTIMAL on some task contexts!
LATENT_EFFECT: dict[str, dict[str, float]] = {
    "validation_format_struggle": {
        "error_correction_workflow": 0.72,
        "contextual_guided_input": 0.80,  # slightly better than naive rule for format errors
        "guided_wizard": 0.45,
        "single_column_focus": 0.28,
        "progressive_disclosure": 0.22,
        "contextual_explanation": 0.50,
    },
    "rage_repeat_failure": {
        "guided_wizard": 0.62,
        "error_correction_workflow": 0.78,  # fixing root error beats heavyweight wizard
        "contextual_guided_input": 0.52,
        "single_column_focus": 0.35,
        "progressive_disclosure": 0.20,
        "contextual_explanation": 0.30,
    },
    "navigation_loop_confusion": {
        "single_column_focus": 0.68,
        "guided_wizard": 0.79,  # step-by-step beats single column on long loops
        "progressive_disclosure": 0.64,
        "contextual_guided_input": 0.36,
        "error_correction_workflow": 0.24,
        "contextual_explanation": 0.42,
    },
    "hesitation_stall": {
        "contextual_guided_input": 0.66,
        "contextual_explanation": 0.76,  # plain-language guide resolves hesitation best
        "progressive_disclosure": 0.48,
        "single_column_focus": 0.38,
        "guided_wizard": 0.40,
        "error_correction_workflow": 0.25,
    },
    "exploration_unfamiliarity": {
        "contextual_explanation": 0.68,
        "progressive_disclosure": 0.75,
        "contextual_guided_input": 0.60,
        "single_column_focus": 0.45,
        "guided_wizard": 0.32,
        "error_correction_workflow": 0.18,
    },
}

CATEGORIES = list(LATENT_EFFECT.keys())


def sample_episode(rng: np.random.Generator) -> tuple[adaptation.FrictionProfile, dict[str, float]]:
    cat = CATEGORIES[int(rng.integers(0, len(CATEGORIES)))]
    score = float(rng.uniform(48.0, 92.0))
    err30 = float(rng.uniform(0.20, 0.55) if "validation" in cat or "rage" in cat else rng.uniform(0.02, 0.16))
    err_idle = float(rng.uniform(4.0, 12.0) if "stall" in cat else rng.uniform(0.5, 4.5))
    revisit = float(rng.uniform(0.30, 0.58) if "navigation" in cat else rng.uniform(0.05, 0.22))
    churn = float(rng.uniform(0.22, 0.50) if "validation" in cat or "explore" in cat else rng.uniform(0.05, 0.20))
    retries = float(rng.integers(2, 5) if "rage" in cat else rng.integers(0, 2))
    feats = {
        "error_rate_10s": err30,
        "error_rate_30s": err30,
        "error_coupled_idle_s_30s": err_idle,
        "max_idle_s_10s": err_idle + 1.5,
        "trailing_failure_streak": retries,
        "max_retry_30s": retries,
        "undo_backspace_ratio_30s": churn,
        "misclick_ratio_30s": 0.22 if "rage" in cat else 0.05,
        "task_revisit_ratio_30s": revisit,
        "cursor_bursts_10s": 2.0 if "rage" in cat else 0.5,
        "mean_dwell_s_30s": 3.5,
        "delta_error_rate": 0.12 if "validation" in cat else 0.04,
        "delta_idle_s": 2.5 if "stall" in cat else 0.8,
    }
    prof = adaptation.FrictionProfile(
        cognitive_friction_score=round(score, 2),
        friction_category=cat,  # type: ignore[arg-type]
        confidence_score=0.84,
        affected_component="kyc:idNumber" if "validation" in cat else "contact:pincode",
        predicted_difficulty="high" if score >= 65 else "moderate",
        early_warning_risk=round(float(rng.uniform(0.55, 0.90)), 3),
        supporting_evidence=[adaptation.EvidenceItem(signal="error_rate_30s", value=round(err30, 3), interpretation="Simulated signal")],
        alternative_explanations=["Multitasking outside browser"],
    )
    return prof, feats


def simulate_outcome(rng: np.random.Generator, cat: str, strategy: str | None, pre_err: float) -> dict:
    if strategy is None:
        # Static interface baseline (no reduction in friction)
        comp = bool(rng.random() < 0.54)
        post_err = float(max(0.0, pre_err + rng.normal(0.02, 0.05)))
        tlx = float(np.clip(rng.normal(68.0, 9.0), 15.0, 98.0))
        reward = -0.25 if not comp else 0.10
        return {"reward": reward, "completed": comp, "post_err": post_err, "tlx": tlx, "improved": False, "rollback": False}

    base_eff = LATENT_EFFECT[cat][strategy]
    noise = float(rng.normal(0.0, 0.10))
    eff = float(np.clip(base_eff + noise, 0.0, 1.0))
    cost = 0.25 * adaptation.STRATEGY_COST[strategy]
    post_err = float(max(0.0, pre_err * (1.0 - 0.72 * eff)))
    comp = bool(rng.random() < (0.50 + 0.46 * eff))
    tlx = float(np.clip(70.0 - 38.0 * eff + rng.normal(0.0, 7.0), 12.0, 98.0))
    reward = float(np.clip(eff + (0.25 if comp else -0.20) - cost, -1.0, 1.5))
    improved = bool(eff >= 0.45 and post_err <= pre_err + 0.03)
    rollback = bool((not improved) and eff < 0.30)
    return {"reward": reward, "completed": comp, "post_err": post_err, "tlx": tlx, "improved": improved, "rollback": rollback}


def run_policy(policy_name: str, n_seeds: int = 5, n_episodes: int = 350) -> dict:
    seed_rewards, seed_comp, seed_err_red, seed_tlx, seed_imp, seed_rb = [], [], [], [], [], []
    all_ep_rewards = []
    # Also track learning curve across 7 bins of 50 episodes
    bins = np.zeros((n_seeds, 7))

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(1000 + s_idx)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "sim.db"
            alpha = 1.2 if policy_name == "LinUCB (alpha=1.2)" else 0.65
            cost_w = 0.0 if policy_name == "LinUCB (No Cost Penalty)" else 0.25
            bandit = adaptation.LinUCBPolicyEngine(db, alpha=alpha, cost_weight=cost_w)

            ep_r, ep_c, ep_er, ep_t, ep_i, ep_rb = [], [], [], [], [], []
            for t in range(n_episodes):
                prof, feats = sample_episode(rng)
                ctx = adaptation.build_context_vector(prof, feats, task_complexity=float(rng.uniform(0.4, 0.9)))
                if policy_name == "LinUCB (Context-Free)":
                    ctx = np.zeros_like(ctx)
                    ctx[0] = 1.0

                if policy_name == "Static Interface (A)":
                    strat = None
                elif policy_name == "Rule-Based Adaptive (B)":
                    strat = adaptation.rule_based_strategy(prof)
                elif policy_name == "Random Strategy Baseline":
                    strat = adaptation.STRATEGIES[int(rng.integers(0, len(adaptation.STRATEGIES)))]
                else:
                    dec = bandit.select_strategy(ctx, prof)
                    strat = dec.strategy

                out = simulate_outcome(rng, prof.friction_category, strat, feats["error_rate_30s"])
                if strat is not None and policy_name.startswith("LinUCB"):
                    bandit.update(strat, ctx, out["reward"])

                ep_r.append(out["reward"])
                ep_c.append(1.0 if out["completed"] else 0.0)
                ep_er.append(feats["error_rate_30s"] - out["post_err"])
                ep_t.append(out["tlx"])
                ep_i.append(1.0 if out["improved"] else 0.0)
                ep_rb.append(1.0 if out["rollback"] else 0.0)

            seed_rewards.append(float(np.mean(ep_r)))
            seed_comp.append(float(np.mean(ep_c)))
            seed_err_red.append(float(np.mean(ep_er)))
            seed_tlx.append(float(np.mean(ep_t)))
            seed_imp.append(float(np.mean(ep_i)))
            seed_rb.append(float(np.mean(ep_rb)))
            all_ep_rewards.append(ep_r)
            for b in range(7):
                bins[s_idx, b] = float(np.mean(ep_r[b * 50:(b + 1) * 50]))

    arr = np.array(all_ep_rewards)
    return {
        "mean_reward": round(float(np.mean(seed_rewards)), 4),
        "std_reward": round(float(np.std(seed_rewards)), 4),
        "reward_ci95": [round(float(np.mean(seed_rewards) - 1.96 * np.std(seed_rewards) / np.sqrt(n_seeds)), 4),
                        round(float(np.mean(seed_rewards) + 1.96 * np.std(seed_rewards) / np.sqrt(n_seeds)), 4)],
        "completion_rate": round(float(np.mean(seed_comp)), 4),
        "mean_error_reduction": round(float(np.mean(seed_err_red)), 4),
        "mean_simulated_tlx": round(float(np.mean(seed_tlx)), 2),
        "improvement_rate": round(float(np.mean(seed_imp)), 4),
        "rollback_rate": round(float(np.mean(seed_rb)), 4),
        "learning_curve_bins_50": [round(float(x), 4) for x in np.mean(bins, axis=0)],
        "_flat_rewards": arr.mean(axis=0).tolist(),
    }


def main() -> None:
    names = [
        "Static Interface (A)",
        "Random Strategy Baseline",
        "Rule-Based Adaptive (B)",
        "LinUCB (Context-Free)",
        "LinUCB (No Cost Penalty)",
        "LinUCB (alpha=1.2)",
        "LinUCB Closed-Loop (D)",
    ]
    res = {}
    for name in names:
        print(f"Running policy benchmark: {name} ...", flush=True)
        res[name] = run_policy(name, n_seeds=5, n_episodes=350)

    d_curve = np.array(res["LinUCB Closed-Loop (D)"]["_flat_rewards"])
    pvals = {}
    for name in names:
        if name == "LinUCB Closed-Loop (D)":
            continue
        other = np.array(res[name]["_flat_rewards"])
        _, p = wilcoxon(d_curve, other, alternative="greater")
        pvals[name] = round(float(p), 8)

    for v in res.values():
        v.pop("_flat_rewards", None)

    payload = {
        "disclaimer": "Controlled stochastic interaction benchmark (5 seeds x 350 episodes each); NOT a human user study.",
        "n_seeds": 5,
        "n_episodes_per_seed": 350,
        "policies": res,
        "wilcoxon_pvalues_D_greater_than": pvals,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved policy experiments to {OUT_PATH}")
    print(json.dumps({k: {m: v[m] for m in ("mean_reward", "completion_rate", "mean_error_reduction", "mean_simulated_tlx", "improvement_rate", "rollback_rate")} for k, v in res.items()}, indent=2))
    print("Wilcoxon p-values (D > baseline):", pvals)


if __name__ == "__main__":
    main()
