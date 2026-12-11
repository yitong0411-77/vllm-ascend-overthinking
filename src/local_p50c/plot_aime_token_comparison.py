#!/usr/bin/env python3
"""Plot per-question AIME output tokens for each seed and model arm."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (7001, 7002, 7003)
COLORS = {"w4a8": "#2563EB", "alpha5": "#DC2626"}
XML_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
}
EXPECTED_MEANS = {
    2024: {"w4a8": 6258.1, "alpha5": 6847.6},
    2025: {"w4a8": 7013.5, "alpha5": 6411.6},
    2026: {"w4a8": 9578.2, "alpha5": 8470.2},
}
EXPERIMENTS = {
    2024: ROOT / "experiments/05-aime24-alpha5",
    2025: ROOT / "experiments/04-aime25-alpha-sweep",
    2026: ROOT / "experiments/06-aime26-alpha5",
}


def load_json_collection(experiment_dir: Path) -> list[dict]:
    rows = []
    for arm in ("w4a8", "alpha5"):
        collection = experiment_dir / "collections" / arm
        for path in sorted(collection.glob("question-*-seed-*.json")):
            record = json.loads(path.read_text())
            rows.append(
                {
                    "question_id": int(record["question_id"]),
                    "question_number": int(record["question_id"]),
                    "seed": int(record["seed"]),
                    "arm": arm,
                    "tokens": int(record["metrics"]["completion_tokens"]),
                }
            )
    return rows


def column_name(cell_reference: str) -> str:
    match = re.match(r"([A-Z]+)", cell_reference)
    if not match:
        raise ValueError(f"Invalid cell reference: {cell_reference}")
    return match.group(1)


def load_shared_strings(archive: ZipFile) -> list[str]:
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    tag = f"{{{XML_NS['main']}}}t"
    return ["".join(node.text or "" for node in item.iter(tag)) for item in root]


def load_aime25_workbook(experiment_dir: Path) -> list[dict]:
    workbook = experiment_dir / "alpha5-aime90-token-comparison.xlsx"
    rows = []
    with ZipFile(workbook) as archive:
        shared_strings = load_shared_strings(archive)
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        namespace = XML_NS["main"]
        xml_rows = sheet.findall(
            f".//{{{namespace}}}sheetData/{{{namespace}}}row"
        )
        for xml_row in xml_rows:
            row_number = int(xml_row.attrib["r"])
            if row_number < 5:
                continue
            values = {}
            for cell in xml_row.findall(f"{{{namespace}}}c"):
                value = cell.find(f"{{{namespace}}}v")
                if value is None:
                    continue
                text = value.text or ""
                if cell.attrib.get("t") == "s":
                    text = shared_strings[int(text)]
                values[column_name(cell.attrib["r"])] = text
            if not values:
                continue
            question_id = int(values["A"])
            seed = int(values["C"])
            for arm, column in (("w4a8", "H"), ("alpha5", "J")):
                rows.append(
                    {
                        "question_id": question_id,
                        "question_number": question_id + 1,
                        "seed": seed,
                        "arm": arm,
                        "tokens": int(float(values[column])),
                    }
                )
    return rows


def validate_rows(year: int, rows: list[dict]) -> None:
    keys = {
        (row["question_number"], row["seed"], row["arm"])
        for row in rows
    }
    expected = {
        (question, seed, arm)
        for question in range(1, 31)
        for seed in SEEDS
        for arm in ("w4a8", "alpha5")
    }
    if keys != expected or len(rows) != len(expected):
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise ValueError(
            f"AIME {year} is incomplete: {len(rows)=}, "
            f"{missing[:5]=}, {extra[:5]=}"
        )

    for arm in ("w4a8", "alpha5"):
        observed = mean(row["tokens"] for row in rows if row["arm"] == arm)
        expected_mean = EXPECTED_MEANS[year][arm]
        if round(observed, 1) != expected_mean:
            raise ValueError(
                f"AIME {year} {arm} mean mismatch: "
                f"{observed:.1f} != {expected_mean:.1f}"
            )


def write_csv(experiment_dir: Path, rows: list[dict]) -> Path:
    output = experiment_dir / "aime-token-comparison-by-seed.csv"
    indexed = {
        (row["question_number"], row["seed"], row["arm"]): row
        for row in rows
    }
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "question_number",
                "question_id",
                "seed",
                "w4a8_tokens",
                "alpha5_tokens",
                "token_delta",
            ),
        )
        writer.writeheader()
        for seed in SEEDS:
            for question_number in range(1, 31):
                baseline = indexed[(question_number, seed, "w4a8")]
                edited = indexed[(question_number, seed, "alpha5")]
                writer.writerow(
                    {
                        "question_number": question_number,
                        "question_id": baseline["question_id"],
                        "seed": seed,
                        "w4a8_tokens": baseline["tokens"],
                        "alpha5_tokens": edited["tokens"],
                        "token_delta": edited["tokens"] - baseline["tokens"],
                    }
                )
    return output


def plot_year(year: int, experiment_dir: Path, rows: list[dict]) -> list[Path]:
    indexed = {
        (row["question_number"], row["seed"], row["arm"]): row["tokens"]
        for row in rows
    }
    questions = list(range(1, 31))
    figure, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(15, 11),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#FFFFFF")
    figure.suptitle(
        f"AIME {year}: Output Tokens by Question and Seed",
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
        baseline = [indexed[(question, seed, "w4a8")] for question in questions]
        edited = [indexed[(question, seed, "alpha5")] for question in questions]
        axis.set_facecolor("#FAFAFA")
        axis.plot(
            questions,
            baseline,
            color=COLORS["w4a8"],
            linewidth=1.8,
            marker="o",
            markersize=3.8,
            label=f"Unedited W4A8 (mean {mean(baseline):,.0f})",
            zorder=3,
        )
        axis.plot(
            questions,
            edited,
            color=COLORS["alpha5"],
            linewidth=1.8,
            marker="o",
            markersize=3.8,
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
        axis.grid(axis="x", color="#E5E7EB", linewidth=0.45, alpha=0.55)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#9CA3AF")
        axis.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value / 1000:.0f}k" if value else "0")
        )
        axis.set_ylabel("Output tokens", fontsize=10)

    axes[-1].set_xlabel("Question number", fontsize=11)
    axes[-1].set_xticks(questions)
    axes[-1].tick_params(axis="x", labelsize=8)
    for axis in axes:
        axis.margins(x=0.01, y=0.08)

    stem = experiment_dir / f"aime{year}-output-tokens-by-question-and-seed"
    outputs = [stem.with_suffix(".svg"), stem.with_suffix(".png")]
    figure.savefig(outputs[0], format="svg", bbox_inches="tight")
    figure.savefig(outputs[1], format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--year",
        type=int,
        choices=sorted(EXPERIMENTS),
        action="append",
        help="Generate only the selected year; may be repeated.",
    )
    args = parser.parse_args()

    for year in args.year or sorted(EXPERIMENTS):
        experiment_dir = EXPERIMENTS[year]
        rows = (
            load_aime25_workbook(experiment_dir)
            if year == 2025
            else load_json_collection(experiment_dir)
        )
        validate_rows(year, rows)
        outputs = [write_csv(experiment_dir, rows)]
        outputs.extend(plot_year(year, experiment_dir, rows))
        print(f"AIME {year}: {len(rows)} arm records")
        for output in outputs:
            print(f"  {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
