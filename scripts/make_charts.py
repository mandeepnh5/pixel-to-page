"""Draw the README charts from measured results.

Reward charts use docs/data.json (scripts/generate_site_data.py).
Model charts use results/ (kaggle_jobs/launch.py download full).
A chart is skipped when its data does not exist yet.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "docs" / "charts"

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DIFFICULTIES = ["easy", "medium", "hard"]
DIFFICULTY_COLORS = dict(zip(DIFFICULTIES, (BLUE, ORANGE, AQUA)))

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.titlepad": 14, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
    "legend.frameon": False,
})


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save(fig, name: str) -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHARTS / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved docs/charts/{name}")


def horizontal_bars(labels, values, title, xlabel, name, fmt="{:.2f}", xmax=None) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(labels) + 1.3))
    ax.barh(labels, values, color=BLUE, height=0.55)
    for y, value in enumerate(values):
        ax.annotate(fmt.format(value), (value, y), xytext=(5, 0), textcoords="offset points", va="center")
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel, xlim=(0, xmax or max(values) * 1.12))
    ax.tick_params(length=0)
    ax.grid(axis="x")
    save(fig, name)


def grouped_bars(groups: dict[str, dict], title: str, name: str) -> None:
    """groups maps a series name to {difficulty: value}."""
    columns = [*DIFFICULTIES, "mean"]
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, ((label, values), color) in enumerate(zip(groups.items(), (BLUE, ORANGE, AQUA))):
        xs = [x + (i - (len(groups) - 1) / 2) * width for x in range(len(columns))]
        ax.bar(xs, [values[c] for c in columns], width=width * 0.9, color=color, label=label)
        for x, c in zip(xs, columns):
            ax.annotate(f"{values[c]:.2f}", (x, values[c]), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(len(columns)), columns)
    ax.set(title=title, ylabel="Mean reward (0 to 1)", ylim=(0, 1))
    ax.tick_params(length=0)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(groups))
    save(fig, name)


def reward_charts() -> None:
    from pixeltopage.server.environment import REWARD_WEIGHTS

    weights = sorted(REWARD_WEIGHTS.items(), key=lambda item: -item[1])
    total = sum(REWARD_WEIGHTS.values())
    horizontal_bars([k for k, _ in weights], [100 * v / total for _, v in weights],
                    "Share of the total reward", "Percent of total weight", "reward_weights.png",
                    fmt="{:.0f}%")

    cases = load(ROOT / "docs" / "data.json")
    if not cases:
        return
    order = ["perfect", "minor_diff", "bad_colors", "half_styled", "no_layout", "no_style", "blank"]
    scores = {v: [] for v in order}
    for case in cases:
        for variant in case["variants"]:
            scores[variant["name"]].append(variant["rewards"]["total"])

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for y, variant in enumerate(order):
        ax.scatter(scores[variant], [y] * len(scores[variant]), s=45, color=BLUE, alpha=0.35, linewidths=0)
        mean = sum(scores[variant]) / len(scores[variant])
        ax.scatter([mean], [y], s=90, color=ORANGE, edgecolors="white", linewidths=2, zorder=3)
        ax.annotate(f"{mean:.2f}", (mean, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.scatter([], [], s=45, color=BLUE, alpha=0.35, label="one test page")
    ax.scatter([], [], s=90, color=ORANGE, label="mean of 15 pages")
    ax.set_yticks(range(len(order)), [v.replace("_", " ") for v in order])
    ax.invert_yaxis()
    ax.set_ylim(len(order) - 0.5, -0.7)
    ax.set(title="Reward for each kind of damage to the page", xlabel="Reward", xlim=(-0.03, 1.03))
    ax.tick_params(length=0)
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    save(fig, "reward_by_variant.png")

    shown = ["perfect", "bad_colors", "no_layout", "blank"]
    fig, axes = plt.subplots(3, 5, figsize=(13, 7.6))
    for row, case_id in zip(axes, (0, 5, 10)):
        case = cases[case_id]
        by_name = {v["name"]: v for v in case["variants"]}
        tiles = [(f"{case['difficulty']}: target", case["reference_image"])] + [
            (f"{n.replace('_', ' ')}: {by_name[n]['rewards']['total']:.2f}", by_name[n]["image"])
            for n in shown
        ]
        for ax, (title, image) in zip(row, tiles):
            picture = Image.open(ROOT / "docs" / image).convert("RGB")
            ax.imshow(picture.crop((0, 0, 640, 480)))  # top of the page only
            ax.set_title(title, fontsize=11, fontweight="normal", pad=6)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set(visible=True, color=GRID)
    fig.tight_layout()
    save(fig, "reward_examples.png")


def training_chart() -> None:
    path = RESULTS / "reward_log.csv"
    if not path.exists():
        return
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for difficulty, color in DIFFICULTY_COLORS.items():
        points = [(int(r["episode"]) + 1, float(r["mean_terminal_reward"]))
                  for r in rows if r["difficulty"] == difficulty]
        if points:
            ax.plot(*zip(*points), color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", label=difficulty)
    ax.set(title="Reward on the training pages", xlabel="Training episode",
           ylabel="Mean final reward of the rollouts", ylim=(0, 1))
    ax.tick_params(length=0)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save(fig, "training_curve.png")


def model_charts() -> None:
    trained = load(RESULTS / "eval_base_vs_trained.json")
    if trained and trained["trained"]:
        grouped_bars({"base": trained["base"], "after GRPO": trained["trained"]},
                     "Base vs trained model on held-out pages", "base_vs_trained.png")

    files = {
        "SmolVLM2-500M": load(RESULTS / "eval_SmolVLM2-500M-Video-Instruct.json"),
        "InternVL3.5-1B": trained,
        "LFM2.5-VL-1.6B": load(RESULTS / "eval_LFM2.5-VL-1.6B.json"),
    }
    models = {name: result["base"] for name, result in files.items() if result}
    if len(models) > 1:
        grouped_bars(models, "Small base models on held-out pages", "model_comparison.png")

    benchmark = load(RESULTS / "benchmark_summary.json")
    if benchmark:
        labels = {
            "A": "Developer + Critic (fix list)", "B": "Developer, full history",
            "C": "Developer, last render only", "D": "Full history + simple Critic",
        }
        horizontal_bars([labels[k] for k in benchmark], [v["mean_reward"] for v in benchmark.values()],
                        "Agent loops with InternVL3-1B", "Mean final reward (0 to 1)",
                        "agent_loops.png", xmax=1)


if __name__ == "__main__":
    reward_charts()
    training_chart()
    model_charts()
