"""Generate 300-DPI publication figures for the AuraGen M.Tech Thesis.

Reads strictly verified JSON outputs:
  - research/results/ml_experiments.json
  - research/results/ollama_benchmark.json (optional until run completes)
  - research/results/browser_qa.json
  - research/screenshots/ui_01..ui_05.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "research" / "results"
SHOTS = ROOT / "research" / "screenshots"
OUT = ROOT / "research" / "figures"

# Cohesive academic palette (colorblind-friendly, crisp print contrast)
NAVY = "#0F172A"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"
PURPLE = "#7C3AED"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "legend.fontsize": 8.0,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path.name} ({path.stat().st_size // 1024} KB)")


def fig01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(50, 45.2, "AuraGen Layered Architecture: Dual-Signal Cognitive Engine & Safe Generative UI",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(50, 42.7, "Privacy-first local telemetry scoring, NaN-native inference, AST HTML verification, and closed-loop SQLite adaptation",
            ha="center", va="center", fontsize=8.8, color=SLATE)

    def box(x, y, w, h, title, body, fc, ec, title_c=NAVY):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
                           facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top",
                fontsize=8.6, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center",
                fontsize=7.3, color="#1E293B", linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", color=NAVY, rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32",
                                    color=color, lw=1.25, connectionstyle=f"arc3,rad={rad}"))
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + 1.0, label, ha="center", va="center", fontsize=6.7,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))

    # Tier 1: Client Browser
    box(2.5, 22, 20, 17, "1. Client Browser",
        "5-Section Proposal Form\n• Pointer / idle / churn sensors\n• Focus & validation tracking\n• Guided Wizard Renderer\n• Inline & Sidebar Copilot\n• Zero PII transmitted to AI",
        "#EFF6FF", BLUE, "#1E40AF")

    # Tier 2: Privacy & API Gateway
    box(27.5, 22, 18.5, 17, "2. FastAPI + WS Gateway",
        "Privacy Sanitizer\n• Regex PII stripping\n• SSRF scheme guards\n• Rate limiter & body cap\n• HTTP + WS Streaming\n• Security headers (CSP)",
        "#F0FDFA", TEAL, "#115E59")

    # Tier 3A: Cognitive ML Engine
    box(51.5, 26.5, 22.5, 12.5, "3a. Dual-Gate ML Engine",
        "22 Causal Features (Native NaN)\n• HGB Classifier (Sigmoid Calib.)\n• HGB Workload Regressor\n• Issue ≥ 0.60 & Load ≥ 0.44\n• 2-window sustain · 45s cooldown",
        "#FEF3C7", AMBER, "#92400E")

    # Tier 3B: Multi-Tier Generative Shell
    box(51.5, 10.5, 22.5, 13.0, "3b. Adaptive Shell Router",
        "Tier 1: LRU/TTL Warm Cache\nTier 2: Gemini 2.5 Flash\nTier 3: Ollama QLoRA (auragen-ui)\nTier 4: Deterministic Safe Shell\nCircuit breaker + timeout guard",
        "#F5F3FF", PURPLE, "#5B21B6")

    # Tier 4: Safety Gate & Output
    box(78.5, 18.5, 19.0, 16.5, "4. AST Safety Gate",
        "SafeHTMLCheck Validator\n• Tag & attribute allowlist\n• Blocks <script>, on*, JS URLs\n• Enforces wizard slot contract\n• Required action buttons\n• PDF Summary (local only)",
        "#FEF2F2", CRIMSON, "#991B1B")

    # Storage / Feedback Loop
    box(27.5, 4.0, 19.5, 11.5, "SQLite Feedback Store",
        "auragen.db (wal-safe)\n• Anonymized telemetry windows\n• Accept / dismiss labels\n• /model live audit dashboard\n• Offline retraining pipeline",
        "#F1F5F9", SLATE, NAVY)

    # Bottom right: Evaluation Corpora
    box(78.5, 4.0, 19.0, 10.5, "External Benchmark",
        "Real TutorTrace Corpus\n• D1–D8 (87,439 windows)\n• 655 students · 0% leakage\n• Cross-deploy D1–6 → D7–8",
        "#ECFDF5", "#059669", "#065F46")

    # Arrows (clean non-overlapping routing)
    arrow(22.5, 31.8, 27.5, 31.8, "Events", BLUE)
    arrow(27.5, 26.2, 22.5, 26.2, "Safe HTML", CRIMSON)
    arrow(46.0, 32.8, 51.5, 32.8, "Features", AMBER)
    arrow(62.8, 26.5, 62.8, 23.5, "Trigger", AMBER)
    arrow(46.0, 23.5, 51.5, 17.8, "", PURPLE)
    ax.text(47.2, 19.6, "DOM ctx", fontsize=6.5, color=PURPLE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))
    arrow(74.0, 17.0, 78.5, 23.5, "Draft", PURPLE)
    # Route Verified Markup cleanly ABOVE box 3a back to FastAPI Gateway
    ax.annotate("", xy=(36.8, 39.2), xytext=(88.0, 35.2),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32",
                                color=CRIMSON, lw=1.25, connectionstyle="arc3,rad=0.18"))
    ax.text(62.5, 41.3, "Verified Markup → WebSocket Stream", ha="center", va="center",
            fontsize=6.9, color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.95))
    arrow(37.2, 22.0, 37.2, 15.5, "Log", SLATE)
    arrow(47.0, 9.7, 51.5, 12.2, "", SLATE)
    ax.annotate("", xy=(51.5, 29.0), xytext=(47.0, 11.2),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25",
                                color=SLATE, lw=1.0, ls="--", connectionstyle="arc3,rad=0.06"))
    ax.text(49.2, 23.8, "Retrain", fontsize=6.3, color=SLATE, ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    arrow(78.5, 9.2, 74.0, 12.2, "", "#059669")
    ax.annotate("", xy=(74.0, 29.0), xytext=(78.5, 11.2),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25",
                                color="#059669", lw=1.0, ls="--", connectionstyle="arc3,rad=-0.06"))

    _save(fig, "fig01_architecture.png")


def fig02_roc_pr_calibration(ml: dict) -> None:
    models = ml["exp1_main"]["models"]
    pick = [
        ("AuraGen Dual-Gate HGB (Full)", "AuraGen HGB (Full)", BLUE, "-", 2.0),
        ("Random Forest (Calibrated)", "Random Forest (Calib.)", TEAL, "--", 1.5),
        ("Logistic Regression (Calibrated)", "Logistic Reg. (Calib.)", PURPLE, "-.", 1.5),
        ("Naive Dwell Heuristic", "Naive Dwell Rule", CRIMSON, ":", 1.8),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # ROC
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.0, ls="--", label="Chance (0.500)")
    for key, lbl, c, ls, lw in pick:
        m = models[key]
        ax.plot(m["roc_curve"]["x"], m["roc_curve"]["y"], color=c, ls=ls, lw=lw,
                label=f"{lbl} ({m['roc_auc']:.4f})")
    ax.set_title("(a) ROC Curves (5-Fold GroupKFold)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower right", fontsize=7.2)

    # PR
    ax = axes[1]
    for key, lbl, c, ls, lw in pick:
        m = models[key]
        ax.plot(m["pr_curve"]["x"], m["pr_curve"]["y"], color=c, ls=ls, lw=lw,
                label=f"{lbl} ({m['pr_auc']:.4f})")
    ax.set_title("(b) Precision–Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.2, 1.04)
    ax.legend(loc="lower left", fontsize=7.2)

    # Calibration
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.0, ls="--", label="Perfect Calibration")
    for key, lbl, c, ls, lw in pick:
        m = models[key]
        cc = m["calibration_curve"]
        ax.plot(cc["mean_pred"], cc["frac_pos"], marker="o", markersize=3.8, color=c, ls=ls, lw=lw,
                label=f"{lbl} (ECE {m['ece']:.4f})")
    ax.set_title("(c) Reliability Diagram (10-Bin ECE)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction Positive")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="upper left", fontsize=7.2)

    fig.suptitle("Subject-Isolated Primary Classification Performance (2,175 Windows · 36 Subjects)",
                 fontsize=11.5, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    _save(fig, "fig02_roc_pr_calibration.png")


def fig03_noise_stress_sweep(ml: dict) -> None:
    rows = ml["exp1b_stress"]
    sigmas = [r["noise_sigma"] for r in rows]
    series = [
        ("AuraGen HGB (Monotonic)", BLUE, "o", "-"),
        ("Random Forest", TEAL, "s", "--"),
        ("Calibrated LogReg", PURPLE, "^", "-."),
        ("Naive Dwell Rule", CRIMSON, "D", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))

    ax = axes[0]
    for name, c, mk, ls in series:
        ax.plot(sigmas, [r[name]["pr_auc"] for r in rows], color=c, marker=mk, ls=ls, lw=1.8, markersize=5.5, label=name)
    ax.set_title("(a) PR-AUC vs. Feature Ambiguity Noise")
    ax.set_xlabel(r"Standardized Gaussian Noise $\sigma$")
    ax.set_ylabel("Out-of-Fold PR-AUC")
    ax.set_xticks(sigmas)
    ax.set_ylim(0.75, 1.02)
    ax.legend(loc="lower left", fontsize=7.8)

    ax = axes[1]
    for name, c, mk, ls in series:
        ax.plot(sigmas, [r[name]["deliberate_fpr"] * 100.0 for r in rows], color=c, marker=mk, ls=ls, lw=1.8, markersize=5.5, label=name)
    ax.set_title("(b) Deliberate-Reading False Positive Rate")
    ax.set_xlabel(r"Standardized Gaussian Noise $\sigma$")
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_xticks(sigmas)
    ax.set_ylim(-1.5, 44)
    ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("Noise & Boundary-Ambiguity Stress Sweep (5-Fold GroupKFold)",
                 fontsize=11.2, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    _save(fig, "fig03_noise_stress_sweep.png")


def fig04_missing_modality_shift(ml: dict) -> None:
    rows = ml["exp2_missing_shift"]
    labels = ["Observed\n(72% Wearables)", "50% Sensor\nDropout", "100% Browser-Only\n(Zero Wearables)"]
    strategies = [
        ("Native NaN Routing", BLUE),
        ("Zero Imputation (0.0)", AMBER),
        ("Median Imputation", TEAL),
    ]
    x = np.arange(len(rows))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))

    ax = axes[0]
    for i, (strat, c) in enumerate(strategies):
        vals = [r[strat]["workload_mae"] for r in rows]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=c, label=strat, edgecolor="white", linewidth=0.6)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0025, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=6.6, rotation=0, color=NAVY)
    ax.set_title("(a) Workload Regressor MAE (Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Absolute Error")
    ax.set_ylim(0, max(r[s]["workload_mae"] for r in rows for s, _ in strategies) * 1.25)
    ax.legend(loc="upper left", fontsize=7.6)

    ax = axes[1]
    for i, (strat, c) in enumerate(strategies):
        vals = [r[strat]["brier"] for r in rows]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=c, label=strat, edgecolor="white", linewidth=0.6)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.00018, f"{b.get_height():.4f}",
                    ha="center", va="bottom", fontsize=6.5, color=NAVY)
    ax.set_title("(b) Struggle Classifier Brier Score (Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Brier Score")
    ax.set_ylim(0, max(r[s]["brier"] for r in rows for s, _ in strategies) * 1.25)
    ax.legend(loc="upper left", fontsize=7.6)

    fig.suptitle("Missing-Modality Robustness: Native NaN Routing vs. Imputation Strategies",
                 fontsize=11.2, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    _save(fig, "fig04_missing_modality_shift.png")


def fig05_permutation_importance(ml: dict) -> None:
    imp = ml["exp3_permutation_importance"][:10]
    top = imp[0]
    rest = imp[1:][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.0, 2.2]})

    # Dominant #1 feature
    ax = axes[0]
    ax.barh([top["feature"]], [top["mean_pr_auc_drop"]], xerr=[top["std_pr_auc_drop"]],
            color=BLUE, height=0.45, capsize=4, edgecolor="white")
    ax.text(top["mean_pr_auc_drop"] + 0.015, 0, f"{top['mean_pr_auc_drop']:.4f}\n±{top['std_pr_auc_drop']:.4f}",
            va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.set_title("(a) Dominant #1 Feature")
    ax.set_xlabel(r"Mean $\Delta$ PR-AUC Drop")
    ax.set_xlim(0, top["mean_pr_auc_drop"] * 1.32)

    # Ranks #2-#10
    ax = axes[1]
    names = [r["feature"] for r in rest]
    means = [r["mean_pr_auc_drop"] for r in rest]
    stds = [r["std_pr_auc_drop"] for r in rest]
    y = np.arange(len(rest))
    ax.barh(y, means, xerr=stds, color=TEAL, height=0.62, capsize=2.8, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.set_title("(b) Supporting Features Ranked #2–#10 (Zoomed Scale)")
    ax.set_xlabel(r"Mean $\Delta$ PR-AUC Drop")
    ax.set_xlim(0, max(m + s for m, s in zip(means, stds)) * 1.2)

    fig.suptitle("Permutation Feature Importance on Subject-Isolated Validation (Split Scale)",
                 fontsize=11.2, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    _save(fig, "fig05_permutation_importance.png")


def fig06_tutortrace_benchmark(ml: dict) -> None:
    tasks = ml["exp4_real_tutortrace"]["tasks"]
    panels = [
        ("prospective_query_30s", "group_cv_5fold", "Prospective Query (+30s)\n5-Fold GroupKFold"),
        ("prospective_query_30s", "cross_deployment_d1_6_to_d7_8", "Prospective Query (+30s)\nCross-Deploy D1–6 → D7–8"),
        ("help_seeking_or_imminence", "cross_deployment_d1_6_to_d7_8", "Help-Seeking / Imminence\nCross-Deploy D1–6 → D7–8"),
    ]
    model_order = [
        ("AuraGen HGB (Calibrated)", "HGB", BLUE),
        ("Random Forest (Calibrated)", "RF", TEAL),
        ("Logistic Regression (Calibrated)", "LogReg", PURPLE),
        ("Naive Dwell Heuristic", "Dwell", CRIMSON),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    x = np.arange(len(panels))
    w = 0.19

    for metric_idx, (metric_key, title, ylim) in enumerate([
        ("roc_auc", "(a) ROC-AUC on Real Human Telemetry", (0.25, 1.13)),
        ("pr_auc", "(b) PR-AUC on Real Human Telemetry", (0.0, 0.245)),
    ]):
        ax = axes[metric_idx]
        for i, (mkey, short, c) in enumerate(model_order):
            vals = []
            for tname, split, _ in panels:
                block = tasks[tname][split]
                d = block["models"] if "models" in block else block
                vals.append(d[mkey][metric_key] if mkey in d else 0.0)
            bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=c, label=short, edgecolor="white", linewidth=0.5)
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + (0.012 if metric_key == "roc_auc" else 0.004),
                        f"{v:.3f}", ha="center", va="bottom", fontsize=6.2, rotation=90, color=NAVY)
        if metric_key == "roc_auc":
            ax.axhline(0.5, color="#94A3B8", ls="--", lw=0.9, label="Chance (0.50)")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([p[2] for p in panels], fontsize=7.9)
        ax.set_ylabel(metric_key.upper().replace("_", "-"))
        ax.set_ylim(*ylim)
        ax.legend(loc="upper left", ncol=3, fontsize=7.1)

    fig.suptitle("External Zero-Leakage Validation on Real TutorTrace Corpus (87,439 Windows · 655 Students)",
                 fontsize=11.0, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    _save(fig, "fig06_tutortrace_benchmark.png")


def fig07_policy_ablation(ml: dict) -> None:
    models = ml["exp1_main"]["models"]
    pol = ml["exp1_main"]["policy_ablation"]
    stages = [
        ("Naive Dwell\nHeuristic", models["Naive Dwell Heuristic"]["precision"], models["Naive Dwell Heuristic"]["recall"],
         models["Naive Dwell Heuristic"]["f1"], models["Naive Dwell Heuristic"]["deliberate_fpr"]),
        ("Raw HGB\n(p ≥ 0.50)", pol["raw_prob_ge_0_5"]["precision"], pol["raw_prob_ge_0_5"]["recall"],
         pol["raw_prob_ge_0_5"]["f1"], pol["raw_prob_ge_0_5"]["deliberate_fpr"]),
        ("Single-Window\nDual-Gate", pol["single_window_dual_gate"]["precision"], pol["single_window_dual_gate"]["recall"],
         pol["single_window_dual_gate"]["f1"], pol["single_window_dual_gate"]["deliberate_fpr"]),
        ("Nested Sustained\nDual-Gate (Final)", pol["nested_sustained_dual_gate"]["precision"], pol["nested_sustained_dual_gate"]["recall"],
         pol["nested_sustained_dual_gate"]["f1"], pol["nested_sustained_dual_gate"]["deliberate_fpr"]),
    ]
    x = np.arange(len(stages))
    w = 0.20
    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    metrics = [("Precision", 1, BLUE), ("Recall", 2, TEAL), ("F1 Score", 3, PURPLE), ("Deliberate FPR", 4, CRIMSON)]
    for i, (lbl, idx, c) in enumerate(metrics):
        vals = [s[idx] for s in stages]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=c, label=lbl, edgecolor="white", linewidth=0.6)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=6.8, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8.8)
    ax.set_ylabel("Score / Rate")
    ax.set_ylim(0, 1.13)
    ax.set_title("Decision-Policy Ablation: Eliminating Deliberate-Reading False Interruptions",
                 fontsize=11.0, fontweight="bold", color=NAVY)
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.99), fontsize=8.0)
    plt.tight_layout()
    _save(fig, "fig07_policy_ablation.png")


def fig08_ollama_comparison(ol: dict) -> None:
    models = ol.get("models", {})
    if not models:
        print("Skipping fig08_ollama_comparison.png (no Ollama models in JSON)")
        return
    names = list(models.keys())
    display = {"qwen2.5:1.5b": "Base qwen2.5:1.5b", "auragen-ui:latest": "QLoRA auragen-ui"}
    colors = [AMBER, BLUE]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))

    # (a) Pass rates by task
    ax = axes[0]
    tasks = [("wizard_ui", "Wizard UI\n(n=4)"), ("universal_ui", "OOD Univ.\n(n=3)"), ("field_json", "Field JSON\n(n=3)")]
    x = np.arange(len(tasks))
    w = 0.34
    for i, mname in enumerate(names):
        vals = [models[mname]["by_task"][t]["pass_rate"] * 100.0 for t, _ in tasks]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w, color=colors[i % len(colors)],
                      label=display.get(mname, mname), edgecolor="white")
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}%",
                    ha="center", va="bottom", fontsize=7.5, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in tasks])
    ax.set_ylabel("Strict Contract Pass Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(a) Task Pass Rate by Model")
    ax.legend(loc="upper right", fontsize=7.4)

    # (b) Failure modes
    ax = axes[1]
    fails = [
        ("markdown_fence_count", "MD\nFence"),
        ("disallowed_tag_or_xss_attr_count", "Unsafe\nTag/Attr"),
        ("missing_slots_count", "Missing\nSlots"),
        ("missing_actions_count", "Missing\nActions"),
        ("wrong_start_section_count", "Wrong\nSection"),
    ]
    xf = np.arange(len(fails))
    for i, mname in enumerate(names):
        vals = [models[mname]["failure_breakdown"][fk] for fk, _ in fails]
        ax.bar(xf + (i - 0.5) * w, vals, width=w, color=colors[i % len(colors)],
               label=display.get(mname, mname), edgecolor="white")
    ax.set_xticks(xf)
    ax.set_xticklabels([l for _, l in fails], fontsize=7.5)
    ax.set_ylabel("Failure Count")
    ax.set_title("(b) Safety & Contract Failure Modes")
    ax.legend(loc="upper right", fontsize=7.4)

    # (c) Median Latency (s) + Fallback comparison
    ax = axes[2]
    lat_labels = [display.get(m, m) for m in names] + ["Determ.\nFallback"]
    lat_vals = [((models[m]["overall"]["median_latency_ms"] or 0.0) / 1000.0) for m in names] + [
        (ol["deterministic_fallback"]["median_latency_ms"] / 1000.0)
    ]
    lat_colors = [colors[i % len(colors)] for i in range(len(names))] + [TEAL]
    bars = ax.bar(np.arange(len(lat_labels)), lat_vals, color=lat_colors, width=0.52, edgecolor="white")
    for b, v in zip(bars, lat_vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(lat_vals) * 0.02 + 0.05,
                f"{v:.2f}s" if v >= 0.01 else f"{v*1000:.2f}ms",
                ha="center", va="bottom", fontsize=7.6, color=NAVY)
    ax.set_xticks(np.arange(len(lat_labels)))
    ax.set_xticklabels(lat_labels, fontsize=8.0)
    ax.set_ylabel("Median Latency (seconds)")
    ax.set_ylim(0, max(max(lat_vals) * 1.25, 1.0))
    ax.set_title("(c) Local CPU Generation Latency")

    fig.suptitle("Local Ollama Evaluation: Base qwen2.5:1.5b vs. QLoRA Fine-Tuned auragen-ui vs. Deterministic Fallback",
                 fontsize=10.8, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    _save(fig, "fig08_ollama_comparison.png")


def fig09_live_latency_profile(qa: dict) -> None:
    lats = qa["endpoint_latencies_ms"]
    items = [
        ("POST /api/adapt (cached/fallback)", "POST /api/adapt\n(Cached/Fallback)"),
        ("GET /api/field-guidance", "GET /api/field-guidance\n(Local Guidance)"),
        ("GET /api/model-info", "GET /api/model-info\n(Metadata + SQLite)"),
        ("POST /api/cognitive-score (probe)", "POST /api/cognitive-score\n(Calib. HGB Probe)"),
    ]
    y = np.arange(len(items))
    med = [lats[k]["median_ms"] for k, _ in items]
    p95 = [lats[k]["p95_ms"] for k, _ in items]

    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    h = 0.34
    b1 = ax.barh(y - h / 2, med, height=h, color=BLUE, label="Median Latency (ms)", edgecolor="white")
    b2 = ax.barh(y + h / 2, p95, height=h, color=AMBER, label="p95 Latency (ms)", edgecolor="white")
    ax.set_xscale("log")
    for b, v in zip(b1, med):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=7.6, color=NAVY)
    for b, v in zip(b2, p95):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=7.6, color="#92400E")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in items], fontsize=8.6)
    ax.set_xlabel("Latency in Milliseconds (Log Scale, n = 12 Calls per Endpoint)")
    ax.set_xlim(3, max(p95) * 3.0)
    ax.set_title("Live FastAPI Endpoint Latency Profile (Localhost Windows Test Bench)",
                 fontsize=11.0, fontweight="bold", color=NAVY)
    ax.legend(loc="lower right", fontsize=8.2)
    plt.tight_layout()
    _save(fig, "fig09_live_latency_profile.png")


def fig10_live_ui_walkthrough(qa: dict) -> None:
    tiles = [
        ("ui_01_full_form_copilot.png", "(a) Full Proposal Form & Inline Field Copilot"),
        ("ui_02_cognitive_modal.png", "(b) Cognitive-Friction Assist Offer Modal"),
        ("ui_03_guided_wizard.png", "(c) Adaptive 5-Section Guided Wizard"),
        ("ui_04_receipt_modal.png", "(d) Proposal Reviewed Receipt & PDF Export"),
        ("ui_05_model_dashboard.png", "(e) Live /model Transparency Dashboard"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.2))
    fig.patch.set_facecolor("white")
    for idx, (fname, cap) in enumerate(tiles):
        ax = axes[idx // 3, idx % 3]
        img = Image.open(SHOTS / fname)
        ax.imshow(img)
        ax.set_title(cap, fontsize=8.4, fontweight="bold", color=NAVY, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.9)

    # 6th cell: verified QA summary card
    ax = axes[1, 2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    card = FancyBboxPatch((0.2, 0.3), 9.6, 9.2, boxstyle="round,pad=0.2,rounding_size=0.4",
                          facecolor="#F8FAFC", edgecolor=BLUE, linewidth=1.2)
    ax.add_patch(card)
    ax.text(5.0, 8.6, "Verified Chromium E2E QA", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=NAVY)
    bq = qa["browser_qa"]
    lines = [
        "Viewport: 1440 × 900 (Headless Chromium)",
        f"Calm Anti-Nag Gate: {'PASS' if bq['calm_anti_nag_verified'] else 'FAIL'}",
        f"All 7 Fields Preserved: {'PASS' if bq['all_preserved'] else 'FAIL'}",
        f"PDF Header (%PDF-1.4): {'PASS' if bq['pdf_receipt_valid_header'] else 'FAIL'}",
        f"Receipt PDF Size: {bq['pdf_receipt_bytes']:,} bytes",
        "Layout-Shift Bug Fixed: focusout blur guard",
        "Unit/Integration Tests: 50 / 50 PASSED",
    ]
    for j, line in enumerate(lines):
        ax.text(0.8, 7.1 - j * 0.92, f"• {line}", ha="left", va="center", fontsize=7.6, color="#1E293B")
    ax.set_title("(f) End-to-End Verification Summary", fontsize=8.4, fontweight="bold", color=NAVY, pad=4)

    fig.suptitle("Live AuraGen Browser Verification Gallery (Playwright Automated Capture)",
                 fontsize=11.6, fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout()
    _save(fig, "fig10_live_ui_walkthrough.png")


def fig11_policy_learning_curve(pol: dict) -> None:
    policies = pol["policies"]
    episodes = [25, 75, 125, 175, 225, 275, 325]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1))

    # (a) Learning curve across 350 episodes (50-ep bins)
    ax = axes[0]
    curves = [
        ("LinUCB Closed-Loop (D)", BLUE, "o", "-", 2.1),
        ("LinUCB (No Cost Penalty)", TEAL, "s", "--", 1.5),
        ("LinUCB (Context-Free)", PURPLE, "^", "-.", 1.5),
        ("Rule-Based Adaptive (B)", AMBER, "D", "--", 1.6),
        ("Random Strategy Baseline", SLATE, "x", ":", 1.4),
        ("Static Interface (A)", CRIMSON, "+", ":", 1.5),
    ]
    for name, c, mk, ls, lw in curves:
        if name in policies:
            ax.plot(episodes, policies[name]["learning_curve_bins_50"], color=c, marker=mk,
                    ls=ls, lw=lw, markersize=4.8, label=name)
    ax.set_title("(a) Mean Reward Learning Curve (5 Seeds × 350 Ep.)")
    ax.set_xlabel("Episode Window Midpoint")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_xticks(episodes)
    ax.legend(loc="lower right", fontsize=6.9)

    # (b) Completion Rate vs Simulated Workload (summary bars)
    ax = axes[1]
    order = [
        "Static Interface (A)",
        "Random Strategy Baseline",
        "Rule-Based Adaptive (B)",
        "LinUCB (Context-Free)",
        "LinUCB (No Cost Penalty)",
        "LinUCB Closed-Loop (D)",
    ]
    short_labels = ["Static\n(A)", "Random", "Rules\n(B)", "UCB\nNo-Ctx", "LinUCB\nNo-Cost", "LinUCB\nFull (D)"]
    x = np.arange(len(order))
    w = 0.36
    comp = [policies[n]["completion_rate"] * 100.0 for n in order]
    tlx = [policies[n]["mean_simulated_tlx"] for n in order]
    b1 = ax.bar(x - w / 2, comp, width=w, color=BLUE, label="Completion Rate (%)", edgecolor="white")
    b2 = ax.bar(x + w / 2, tlx, width=w, color=AMBER, label="Sim. Workload (TLX ↓)", edgecolor="white")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontsize=6.3, color=NAVY)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}",
                ha="center", va="bottom", fontsize=6.3, color="#92400E")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.6)
    ax.set_ylabel("Percentage / Score (0–100)")
    ax.set_ylim(0, 108)
    ax.set_title("(b) Controlled Simulator Outcome Comparison")
    ax.legend(loc="upper center", ncol=2, fontsize=7.4)

    fig.suptitle("Contextual-Bandit Policy Evaluation (Controlled Stochastic Benchmark — Not a Human Study)",
                 fontsize=10.6, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    _save(fig, "fig11_policy_learning_curve.png")


def main() -> None:
    ml = json.loads((RES / "ml_experiments.json").read_text(encoding="utf-8"))
    qa = json.loads((RES / "browser_qa.json").read_text(encoding="utf-8"))

    fig01_architecture()
    fig02_roc_pr_calibration(ml)
    fig03_noise_stress_sweep(ml)
    fig04_missing_modality_shift(ml)
    fig05_permutation_importance(ml)
    fig06_tutortrace_benchmark(ml)
    fig07_policy_ablation(ml)
    ol_path = RES / "ollama_benchmark.json"
    if ol_path.exists():
        fig08_ollama_comparison(json.loads(ol_path.read_text(encoding="utf-8")))
    fig09_live_latency_profile(qa)
    fig10_live_ui_walkthrough(qa)
    pol_path = RES / "policy_experiments.json"
    if pol_path.exists():
        fig11_policy_learning_curve(json.loads(pol_path.read_text(encoding="utf-8")))
    print(f"All figures generated inside {OUT}")


if __name__ == "__main__":
    main()
