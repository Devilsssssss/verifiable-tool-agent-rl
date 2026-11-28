"""Generate publication-style figures for README.md from tracked summary JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
ASSETS = ROOT / "assets"

C_GRAY = "#94A3B8"
C_BLUE = "#3B82F6"
C_TEAL = "#10B981"
C_AMBER = "#F59E0B"
C_RED = "#EF4444"
C_NAVY = "#1E293B"


def _load(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


def _style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def plot_benchmark_anchors() -> None:
    ds_v2 = _load("deepseek-v3.2-position-v10-confirmation-120.summary.json")
    ds_v3 = _load("deepseek-v3.2-observable-reason-code-v2-confirmation-120.summary.json")
    sft_v2_45 = _load("observable-reason-code-v2-seed45-confirmation.summary.json")
    sft_v2_46 = _load("observable-reason-code-v2-seed46-confirmation.summary.json")
    v10_cmp = _load("v8-v10-position-v10-confirmation-comparison.summary.json")["position_analysis"]["strata"]
    base_probe = _load("base-position-probe-120-strict-v2.summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: strict-v2 5-family position-balanced
    labels_a = ["Qwen3-1.7B\nBase", "SFT v8\n(Unbalanced)", "SFT v10\n(Balanced s45)", "SFT v10\n(s46/47 avg)", "DeepSeek-V3.2\n(Zero-Shot)"]
    vals_a = [
        base_probe["overall"]["task_success"] * 100,
        v10_cmp["overall"]["baseline_success_rate"] * 100,
        v10_cmp["overall"]["candidate_success_rate"] * 100,
        101 / 120 * 100,
        ds_v2["overall"]["task_success"] * 100,
    ]
    colors_a = [C_GRAY, C_AMBER, C_BLUE, "#60A5FA", C_TEAL]
    bars_a = ax1.bar(labels_a, vals_a, color=colors_a, width=0.58, edgecolor="none")
    _style(ax1)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Strict Success (%)", fontsize=10, fontweight="bold", color=C_NAVY)
    ax1.set_title("A. 5-Family Position-Balanced (strict-v2, n=120)", fontsize=11, fontweight="bold", color=C_NAVY, pad=10)
    notes_a = ["1/120", "60/120\n(pos2: 0/60)", "105/120\n(pos2: 47/60)", "101/120", "118/120\n(98.3%)"]
    for bar, note in zip(bars_a, notes_a, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, note, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_NAVY)

    # Panel B: strict-v3 observable reason-code
    labels_b = ["Qwen3-1.7B\nSFT v2 (s45)", "Qwen3-1.7B\nSFT v2 (s46)", "DeepSeek-V3.2\n(Zero-Shot)"]
    vals_b = [
        sft_v2_45["overall"]["task_success"] * 100,
        sft_v2_46["overall"]["task_success"] * 100,
        ds_v3["overall"]["task_success"] * 100,
    ]
    bars_b = ax2.bar(labels_b, vals_b, color=[C_BLUE, "#60A5FA", C_TEAL], width=0.48)
    _style(ax2)
    ax2.set_ylim(0, 115)
    ax2.set_title("B. Observable Reason-Code v2 (strict-v3, n=120)", fontsize=11, fontweight="bold", color=C_NAVY, pad=10)
    notes_b = ["67/120\n(55.8%)", "80/120\n(66.7%)", "120/120\n(100.0%)"]
    for bar, note in zip(bars_b, notes_b, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, note, ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_NAVY)

    fig.tight_layout(pad=2.0)
    fig.savefig(ASSETS / "benchmark_anchors.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_grpo_diagnosis() -> None:
    p_sft = _load("probe-observable-v2-seed46-24x4.summary.json")
    p_dis = _load("probe-disjoint-v1-seed46-24x4.summary.json")
    sft45_v1 = _load("grpo-disjoint-v1-sft45-blind-120.summary.json")
    grpo45_v1 = _load("grpo-disjoint-v1-grpo45-blind-120.summary.json")
    sft45_v2 = _load("grpo-sparse-v2-sft45-blind2-120.summary.json")
    grpo45_v2 = _load("grpo-sparse-v2-grpo45-blind2-120.summary.json")
    sft46_v2 = _load("grpo-sparse-v2-sft46-blind2-120.summary.json")
    grpo46_v2 = _load("grpo-sparse-v2-grpo46-blind2-120.summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Root Cause of Zero-Variance (24x4 Probe)
    x = np.arange(2)
    w = 0.34
    sft_vals = [p_sft["overall"]["task_success"] * 100, p_sft["mixed_success_groups"] / 24 * 100]
    dis_vals = [p_dis["overall"]["task_success"] * 100, p_dis["mixed_success_groups"] / 24 * 100]
    b1 = axes[0].bar(x - w / 2, sft_vals, w, label="SFT Train Split", color=C_GRAY)
    b2 = axes[0].bar(x + w / 2, dis_vals, w, label="Disjoint RL Pool", color=C_TEAL)
    _style(axes[0])
    axes[0].set_xticks(x, ["Train Success", "Mixed-Outcome\nGroups (3x)"])
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("Percentage (%)", fontsize=9.5, fontweight="bold", color=C_NAVY)
    axes[0].set_title("A. Fixing 0-Variance\n(24x4 Probe: 5/24 -> 15/24)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_NAVY)

    # Panel B: Mode Collapse (1-prompt/step) vs Fixed (4-prompt/step + sparse)
    w3 = 0.25
    v_sft = [sft45_v1["by_family"]["return_eligible"]["task_success"] * 100, sft45_v1["by_family"]["return_expired"]["task_success"] * 100]
    v_bad = [grpo45_v1["by_family"]["return_eligible"]["task_success"] * 100, grpo45_v1["by_family"]["return_expired"]["task_success"] * 100]
    v_fix = [grpo45_v2["by_family"]["return_eligible"]["task_success"] * 100, grpo45_v2["by_family"]["return_expired"]["task_success"] * 100]
    b3 = axes[1].bar(x - w3, v_sft, w3, label="SFT-45", color=C_GRAY)
    b4 = axes[1].bar(x, v_bad, w3, label="1-prompt/step (Collapsed)", color=C_RED)
    b5 = axes[1].bar(x + w3, v_fix, w3, label="4-prompt/step + Sparse", color=C_TEAL)
    _style(axes[1])
    axes[1].set_xticks(x, ["return_eligible", "return_expired"])
    axes[1].set_ylim(0, 118)
    axes[1].set_title("B. Fixing Mode Collapse\n(Seed 45 by Family)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    for bars in (b3, b4, b5):
        for bar in bars:
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_NAVY)

    # Panel C: Dual-Seed Blind Holdout (confirmation_v2, n=120)
    s_blind = [sft45_v2["overall"]["task_success"] * 100, sft46_v2["overall"]["task_success"] * 100]
    g_blind = [grpo45_v2["overall"]["task_success"] * 100, grpo46_v2["overall"]["task_success"] * 100]
    b6 = axes[2].bar(x - w / 2, s_blind, w, label="Matched SFT", color=C_BLUE)
    b7 = axes[2].bar(x + w / 2, g_blind, w, label="Multi-Prompt Sparse GRPO", color=C_TEAL)
    _style(axes[2])
    axes[2].set_xticks(x, ["Seed 45\n(+25.8 pp)", "Seed 46\n(+19.2 pp)"])
    axes[2].set_ylim(0, 118)
    axes[2].set_title("C. Dual-Seed Blind Holdout\n(strict-v3, n=120, 100% Replayed)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper right")
    notes_s = ["61/120\n(50.8%)", "68/120\n(56.7%)"]
    notes_g = ["92/120\n(76.7%)", "91/120\n(75.8%)"]
    for bar, note in zip(b6, notes_s, strict=True):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, note, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_NAVY)
    for bar, note in zip(b7, notes_g, strict=True):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, note, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_NAVY)

    fig.tight_layout(pad=1.8)
    fig.savefig(ASSETS / "grpo_causal_diagnosis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    plot_benchmark_anchors()
    plot_grpo_diagnosis()
    print(f"Saved figures to {ASSETS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
