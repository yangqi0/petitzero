"""Build reader-facing tables and a figure from the released endpoint counts.

This performs offline analysis only. Run from any directory with:
    python tools/reader_summary.py --output results/reader_summary
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from petitzero.offline import SEEDS, analyze, load_counts  # noqa: E402

POPULATION = "CONFIRM128_RESERVED"
BANDS = ("add_sub_solvable", "requires_mul_or_div")
METHODS = ("SFT", "GRPO", "RFT", "PPO", "PPO_ZERO")
LABELS = {
    "SFT": "SFT",
    "GRPO": "GRPO",
    "RFT": "Online RFT",
    "PPO": "Learned PPO",
    "PPO_ZERO": "Fixed-zero PPO*",
}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def band_summary(data):
    lookup = {
        (row["policy"], row["band"], row["metric"]): row["percent"]
        for row in data["seed_points"]
        if row["population"] == POPULATION
    }
    rows = []
    for method in METHODS:
        for band in BANDS:
            for metric in ("pass@1", "pass@32"):
                policies = (
                    ["SFT"] if method == "SFT" else [f"{method}{s}" for s in SEEDS]
                )
                points = [lookup[policy, band, metric] for policy in policies]
                rows.append(
                    dict(
                        method=method,
                        population=POPULATION,
                        band=band,
                        metric=metric,
                        questions=64,
                        mean_percent=mean(points),
                        sample_SD_pp=stdev(points) if len(points) > 1 else None,
                    )
                )
    return rows, lookup


def sft_group_signal(counts):
    """Exact subset probabilities, averaged equally over evaluation questions.

    For each saved n=32 pool, draw g distinct responses without replacement.
    This is an offline evaluation diagnostic, not a training measurement.
    """
    rows = []
    for band in BANDS:
        selected = [
            row
            for row in counts
            if row["policy"] == "SFT"
            and row["population"] == POPULATION
            and row["original_band"] == band
        ]
        success_rate = mean(row["c"] / row["n"] for row in selected)
        for size in (4, 16):
            all_wrong = mean(
                math.comb(row["n"] - row["c"], size) / math.comb(row["n"], size)
                for row in selected
            )
            all_correct = mean(
                math.comb(row["c"], size) / math.comb(row["n"], size)
                for row in selected
            )
            rows.append(
                dict(
                    population=POPULATION,
                    policy="SFT",
                    band=band,
                    group_size=size,
                    questions=len(selected),
                    homogeneous_all_wrong_percent=100 * (1 - success_rate) ** size,
                    subset_all_wrong_percent=100 * all_wrong,
                    subset_all_correct_percent=100 * all_correct,
                    subset_constant_reward_percent=100 * (all_wrong + all_correct),
                )
            )
    return rows


def plot(rows, lookup, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#2578a8", "#c45a26")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=True)
    summaries = {(r["method"], r["band"], r["metric"]): r for r in rows}
    for ax, metric, title in zip(
        axes,
        ("pass@1", "pass@32"),
        ("Single-sample success · pass@1", "32-sample question coverage · pass@32"),
    ):
        for index, method in enumerate(METHODS):
            for band, color, offset in zip(BANDS, colors, (-0.15, 0.15)):
                row = summaries[method, band, metric]
                y = index + offset
                ax.errorbar(
                    row["mean_percent"],
                    y,
                    xerr=row["sample_SD_pp"],
                    fmt="o",
                    color=color,
                    capsize=3,
                    markersize=5,
                    linewidth=1.8,
                    zorder=3,
                )
                if method != "SFT":
                    for seed, shift, marker in zip(
                        SEEDS, (-0.05, 0, 0.05), ("o", "s", "^")
                    ):
                        ax.scatter(
                            lookup[f"{method}{seed}", band, metric],
                            y + shift,
                            marker=marker,
                            s=20,
                            facecolors="white",
                            edgecolors=color,
                            linewidths=0.8,
                            zorder=4,
                        )
        ax.set_title(title, loc="left", fontsize=12, pad=14)
        ax.set_xlim(-2, 76 if metric == "pass@1" else 103)
        ax.set_xticks(range(0, 76 if metric == "pass@1" else 101, 25))
        ax.set_xlabel("Rate (%)", fontsize=10)
        ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.grid(axis="x", alpha=0.15)
        ax.axhline(3.5, color="#bbbbbb", linestyle=":", linewidth=1)
        ax.tick_params(axis="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    handles = [
        Line2D([], [], color=color, marker="o", linestyle="", label=label)
        for color, label in zip(colors, ("Add/sub solvable", "Requires mul/div"))
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.035,
        "CONFIRM: 64 questions per band. Means ± sample SD; hollow marks: seeds 17/29/43. SFT: one pool.\n"
        "*Fixed-zero PPO: later intervention. Learned PPO includes recovered seed 43; see report.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.92), w_pad=2.4)
    fig.savefig(output / "confirm_by_band.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counts", type=Path, default=ROOT / "data/endpoint_counts.csv"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = load_counts(args.counts)
    summary, lookup = band_summary(analyze(counts))
    signal = sft_group_signal(counts)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "confirm_by_band.csv", summary)
    write_csv(args.output / "sft_group_signal.csv", signal)
    plot(summary, lookup, args.output)
    print(
        f"Wrote offline band summaries, group diagnostics and figure to {args.output}"
    )


if __name__ == "__main__":
    main()
