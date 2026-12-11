#!/usr/bin/env python3
"""Plot per-question GPQA output tokens for each seed and model arm."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = ROOT / "experiments/07-gpqa-alpha5-64x3"
SEEDS = (7001, 7002, 7003)
COLORS = {"w4a8": "#2563EB", "alpha5": "#DC2626"}
EXPECTED_MEANS = {"w4a8": 6845.8, "alpha5": 6965.0}


def load_rows() -> tuple[list[dict], list[str]]:
    questions = json.loads((EXPERIMENT_DIR / "questions.json").read_text())
    record_ids = [row["record_id"] for row in questions]
    question_number = {
        record_id: index for index, record_id in enumerate(record_ids, start=1)
    }
    with (EXPERIMENT_DIR / "paired.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["question_number"] = question_number[row["record_id"]]
        row["seed"] = int(row["seed"])
        row["w4a8_tokens"] = int(row["w4a8_tokens"])
        row["alpha5_tokens"] = int(row["alpha5_tokens"])
    return rows, record_ids


def validate_rows(rows: list[dict], record_ids: list[str]) -> None:
    keys = {(row["record_id"], row["seed"]) for row in rows}
    expected = {
        (record_id, seed)
        for record_id in record_ids
        for seed in SEEDS
    }
    if keys != expected or len(rows) != len(expected):
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise ValueError(
            f"GPQA results are incomplete: {len(rows)=}, "
            f"{missing[:5]=}, {extra[:5]=}"
        )
    for arm in ("w4a8", "alpha5"):
        observed = mean(row[f"{arm}_tokens"] for row in rows)
        if round(observed, 1) != EXPECTED_MEANS[arm]:
            raise ValueError(
                f"GPQA {arm} mean mismatch: "
                f"{observed:.1f} != {EXPECTED_MEANS[arm]:.1f}"
            )


def plot(rows: list[dict]) -> list[Path]:
    indexed = {
        (row["question_number"], row["seed"]): row
        for row in rows
    }
    questions = list(range(1, 199))
    figure, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(18, 11),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#FFFFFF")
    figure.suptitle(
        "GPQA Diamond: Output Tokens by Question and Seed",
        fontsize=19,
        fontweight="bold",
        color="#111827",
    )
    figure.text(
        0.5,
        0.965,
        "Unedited W4A8 vs. alpha=5 edited weights; seeds are not averaged",
        ha="center",
        fontsize=11,
        color="#4B5563",
    )

    for axis, seed in zip(axes, SEEDS):
        baseline = [
            indexed[(question, seed)]["w4a8_tokens"]
            for question in questions
        ]
        edited = [
            indexed[(question, seed)]["alpha5_tokens"]
            for question in questions
        ]
        axis.set_facecolor("#FAFAFA")
        axis.plot(
            questions,
            baseline,
            color=COLORS["w4a8"],
            linewidth=1.25,
            label=f"Unedited W4A8 (mean {mean(baseline):,.0f})",
            zorder=3,
        )
        axis.plot(
            questions,
            edited,
            color=COLORS["alpha5"],
            linewidth=1.25,
            label=f"alpha=5 edited (mean {mean(edited):,.0f})",
            zorder=3,
        )
        axis.set_title(
            f"Seed {seed}",
            loc="left",
            fontsize=12,
            fontweight="bold",
            color="#111827",
        )
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.8, alpha=0.8)
        axis.grid(axis="x", color="#E5E7EB", linewidth=0.45, alpha=0.45)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#9CA3AF")
        axis.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value / 1000:.0f}k" if value else "0")
        )
        axis.set_ylabel("Output tokens", fontsize=10)
        axis.margins(x=0.005, y=0.08)

    axes[-1].set_xlabel("Question number", fontsize=11)
    axes[-1].set_xticks([1, *range(10, 199, 10)])
    axes[-1].tick_params(axis="x", labelsize=8)

    stem = EXPERIMENT_DIR / "gpqa-output-tokens-by-question-and-seed"
    outputs = [stem.with_suffix(".svg"), stem.with_suffix(".png")]
    figure.savefig(outputs[0], format="svg", bbox_inches="tight")
    figure.savefig(outputs[1], format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    return outputs


def main() -> None:
    rows, record_ids = load_rows()
    validate_rows(rows, record_ids)
    outputs = plot(rows)
    print(f"GPQA: {len(rows)} paired records across {len(record_ids)} questions")
    for output in outputs:
        print(f"  {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
