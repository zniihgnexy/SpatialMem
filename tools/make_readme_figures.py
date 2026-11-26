#!/usr/bin/env python3
"""Draw the results overview shown in the README from the stored result files.

Every number comes from ``results/`` (the prediction-derived score files of the
paper); nothing is typed in by hand.  Two versions are written, one per GitHub
colour theme, with a transparent background:

    assets/figures/results_light.png
    assets/figures/results_dark.png

Usage: python tools/make_readme_figures.py        (needs matplotlib)
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
OUT_DIR = os.path.join(REPO, "assets", "figures")

# Categorical slots 1-3 of a palette validated for colour-vision deficiency on
# both surfaces; the colour follows the system, never its rank in a panel.
THEMES: Dict[str, Dict[str, str]] = {
    "light": {"ours": "#2a78d6", "baseline": "#eb6834", "variant": "#1baf7a",
              "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3de", "ref": "#8a8984"},
    "dark": {"ours": "#3987e5", "baseline": "#d95926", "variant": "#199e70",
             "ink": "#f0efec", "ink2": "#c3c2b7", "grid": "#3b3b39", "ref": "#8f8e88"},
}

VSI_TASKS: List[Tuple[str, str]] = [
    ("room_size_estimation", "Room size"),
    ("object_abs_distance", "Absolute distance"),
    ("obj_appearance_order", "Appearance order"),
    ("object_size_estimation", "Object size"),
    ("object_rel_direction", "Relative direction"),
    ("route_planning", "Route planning"),
    ("object_rel_distance", "Relative distance"),
    ("object_counting", "Counting"),
]


def load_json(*parts: str) -> dict:
    with open(os.path.join(RESULTS, *parts)) as f:
        return json.load(f)


def style_axes(ax: plt.Axes, theme: Dict[str, str]) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["ink2"], length=0, labelsize=10)
    ax.set_facecolor("none")


def panel_title(ax: plt.Axes, theme: Dict[str, str], title: str, subtitle: str) -> None:
    ax.text(0.0, 1.13, title, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            color=theme["ink"], va="bottom")
    ax.text(0.0, 1.05, subtitle, transform=ax.transAxes, fontsize=9.5,
            color=theme["ink2"], va="bottom")


def legend(ax: plt.Axes, theme: Dict[str, str], handles: List[Line2D]) -> None:
    """Legend below the panel, so it never covers a mark."""
    leg = ax.legend(handles=handles, frameon=False, fontsize=9.5, handletextpad=0.5,
                    borderaxespad=0.0, labelspacing=0.5, loc="upper left",
                    bbox_to_anchor=(0.0, -0.13))
    for text in leg.get_texts():
        text.set_color(theme["ink"])


def draw_vsi(ax: plt.Axes, theme: Dict[str, str]) -> None:
    """Per-task profile: where a metric memory helps and where it does not."""
    ci = load_json("suite_results", "vsi_ci.json")
    ours, nosweep, frames = ci["SpatialMem"], ci["SpatialMem w/o sweep"], ci["LLaVA-Video-7B (ours)"]
    rows = sorted(VSI_TASKS, key=lambda t: ours[t[0]]["mean"] - frames[t[0]]["mean"])
    rows = [("overall", "Overall (8 tasks)")] + rows
    for y, (key, _) in enumerate(rows):
        a, b, c = ours[key]["mean"], frames[key]["mean"], nosweep[key]["mean"]
        ax.plot([a, b], [y, y], color=theme["ref"], lw=1.2, zorder=1, solid_capstyle="round")
        ax.scatter([c], [y], s=42, facecolors="none", edgecolors=theme["variant"],
                   linewidths=1.6, zorder=2)
        ax.scatter([b], [y], s=58, marker="D", color=theme["baseline"], zorder=3,
                   edgecolors="none")
        ax.scatter([a], [y], s=78, color=theme["ours"], zorder=4, edgecolors="none")
        delta = a - b
        ax.text(63.5, y, f"{delta:+.1f}", ha="right", va="center", fontsize=9.5,
                color=theme["ink"] if key == "overall" else theme["ink2"],
                fontweight="bold" if key == "overall" else "normal")
    style_axes(ax, theme)
    ax.axhline(0.5, color=theme["grid"], lw=1.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for _, label in rows])
    ax.get_yticklabels()[0].set_fontweight("bold")
    for tick in ax.get_yticklabels():
        tick.set_color(theme["ink"])
    ax.set_xlim(8, 64)
    ax.set_ylim(-0.7, len(rows) - 0.4)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.text(63.5, len(rows) - 0.45, "vs frames", ha="right", va="bottom", fontsize=8.5,
            color=theme["ink2"])
    panel_title(ax, theme, "VSI-Bench",
                "Score per task on 5,130 questions: a different profile, not a higher average.")
    legend(ax, theme, [
        Line2D([], [], marker="o", ls="", color=theme["ours"], markersize=8, label="SpatialMem"),
        Line2D([], [], marker="D", ls="", color=theme["baseline"], markersize=6.5,
               label="LLaVA-Video-7B (32 frames)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=theme["variant"],
               markeredgewidth=1.6, markersize=6.5, label="SpatialMem w/o object nodes"),
    ])


def draw_openeqa(ax: plt.Axes, theme: Dict[str, str]) -> None:
    """Accuracy against the frame budget: memory-selected vs uniformly sampled."""
    budgets = [2, 4, 8]
    series = {
        "ours": ("Frames chosen by the memory", "openeqa_ours_evidence_k{}_notext", "o"),
        "baseline": ("Uniformly sampled frames", "openeqa_frames_gpt4o_k{}", "D"),
    }
    xs = list(range(len(budgets)))
    for key, (_, pattern, marker) in series.items():
        scores = [load_json("openeqa", pattern.format(k) + ".jsonl.score.json") for k in budgets]
        means = [s["overall"] for s in scores]
        for x, s in zip(xs, scores):
            lo, hi = s["overall_ci"]
            ax.plot([x, x], [lo, hi], color=theme[key], lw=1.2, alpha=0.55, zorder=2)
        ax.plot(xs, means, color=theme[key], lw=2.0, marker=marker,
                markersize=8 if marker == "o" else 6.5, zorder=3)
        offset = 1.5 if key == "ours" else -1.7
        for x, m in zip(xs, means):
            ax.text(x + (-0.08 if key == "ours" else 0.08), m + offset, f"{m:.1f}", fontsize=9.5,
                    ha="right" if key == "ours" else "left",
                    va="bottom" if key == "ours" else "top", color=theme["ink"])
    blind = load_json("openeqa", "openeqa_blind_gpt4o.jsonl.score.json")["overall"]
    ax.axhline(blind, color=theme["ref"], lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(len(budgets) - 0.72, blind + 0.5, f"no frames  {blind:.1f}", fontsize=9, ha="right",
            va="bottom", color=theme["ink2"])
    style_axes(ax, theme)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k} frames" for k in budgets])
    for tick in ax.get_xticklabels():
        tick.set_color(theme["ink"])
    ax.set_xlim(-0.45, len(budgets) - 0.55)
    ax.set_ylim(41, 67)
    ax.set_yticks([45, 50, 55, 60, 65])
    ax.yaxis.grid(True, color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    panel_title(ax, theme, "OpenEQA, episodic memory",
                "LLM-Match on 953 questions; whiskers are 95% CIs.")
    legend(ax, theme, [
        Line2D([], [], marker=marker, color=theme[key], lw=2.0,
               markersize=8 if marker == "o" else 6.5, label=label)
        for key, (label, _, marker) in series.items()
    ])


def draw_suite(ax: plt.Axes, theme: Dict[str, str]) -> None:
    """Hierarchy and retrieval against official annotations on 12 ScanNet scenes."""
    table = load_json("suite_results", "T1_aggregate.json")
    systems = [("ConceptGraphs", "ConceptGraphs  (posed RGB-D)", "baseline"),
               ("SpatialMem-RGBD", "SpatialMem  (posed RGB-D)", "variant"),
               ("SpatialMem", "SpatialMem  (RGB only)", "ours")]
    metrics = [("acc_parent", "Correct structural\nparent"), ("sr_obj", "Object found\nwithin 0.5 m")]
    width, gap = 0.24, 0.03
    for g, (metric, _) in enumerate(metrics):
        for i, (name, _, key) in enumerate(systems):
            value, lo, hi = table[name][metric][:3]
            x = g + (i - 1) * (width + gap)
            ax.bar(x, value, width=width, color=theme[key], zorder=3)
            ax.plot([x, x], [lo, hi], color=theme["ink2"], lw=1.1, zorder=4)
            ax.text(x, hi + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=9.5,
                    color=theme["ink"])
    style_axes(ax, theme)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([label for _, label in metrics])
    for tick in ax.get_xticklabels():
        tick.set_color(theme["ink"])
    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.set_ylim(0, 0.56)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.yaxis.grid(True, color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    panel_title(ax, theme, "ScanNet suite, 12 scenes",
                "Fraction of 471 queries; whiskers are 95% CIs.")
    legend(ax, theme, [
        Line2D([], [], marker="s", ls="", color=theme[key], markersize=8, label=label)
        for _, label, key in systems
    ])


def render(mode: str) -> str:
    theme = THEMES[mode]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.6),
                             gridspec_kw={"width_ratios": [1.35, 1.0, 1.0], "wspace": 0.34})
    fig.patch.set_alpha(0.0)
    draw_vsi(axes[0], theme)
    draw_openeqa(axes[1], theme)
    draw_suite(axes[2], theme)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.85, bottom=0.26)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"results_{mode}.png")
    fig.savefig(out, dpi=170, transparent=True)
    plt.close(fig)
    return out


def main() -> None:
    for mode in THEMES:
        print("wrote", os.path.relpath(render(mode), REPO))


if __name__ == "__main__":
    main()
