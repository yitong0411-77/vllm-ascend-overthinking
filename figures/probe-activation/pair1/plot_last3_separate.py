#!/usr/bin/env python3

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


SOURCE_DIR = Path(
    "/data01/yt/overthinking-runs/20261209-remote-a2-ascend/formal"
)
OUTPUT_DIR = Path("/data01/yt/probe-activation-analysis/pair1")
PAIR_INDEX = 1
LAYERS = (37, 38, 39)
TOP_K = 6


def load_last_layers():
    manifest = json.loads((SOURCE_DIR / "manifest.json").read_text())
    evidence = json.loads((SOURCE_DIR / "capture-evidence.json").read_text())
    experts = int(manifest["dimensions"]["experts"])

    result = {}
    for kind, sequence_index in (
        ("valid", PAIR_INDEX * 2),
        ("repeat", PAIR_INDEX * 2 + 1),
    ):
        tokens = int(manifest["sequences"][sequence_index]["suffix_tokens"])
        counts = np.zeros((len(LAYERS), experts), dtype=np.int64)
        layer_hits = evidence["sequence_evidence"][sequence_index]["w2_hits"]["seg"]
        for row, layer in enumerate(LAYERS):
            for expert_text, hits in layer_hits[str(layer)].items():
                counts[row, int(expert_text)] = int(hits)
            if int(counts[row].sum()) != tokens * TOP_K:
                raise ValueError(f"{kind} Layer {layer} failed Top-{TOP_K} fanout check")
        result[kind] = {
            "tokens": tokens,
            "counts": counts,
            "share_pct": counts / (tokens * TOP_K) * 100,
        }
    return result


def plot_condition(kind, data, common_ymax):
    is_valid = kind == "valid"
    title_kind = "Valid" if is_valid else "Repeat"
    base_color = "#93c5bd" if is_valid else "#f5b49c"
    top_color = "#126782" if is_valid else "#c44536"
    experts = np.arange(data["share_pct"].shape[1])

    figure, axes = plt.subplots(
        len(LAYERS),
        1,
        figsize=(19, 13),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    figure.suptitle(
        f"Probe Pair 1 - {title_kind} Expert Routing in Final Three Layers\n"
        f"{data['tokens']:,} generated tokens; route share normalized within each layer",
        fontsize=18,
        fontweight="bold",
    )

    for row, (ax, layer) in enumerate(zip(axes, LAYERS)):
        values = data["share_pct"][row]
        top10 = np.argsort(values)[-10:]
        top5 = top10[np.argsort(values[top10])[-5:]]

        colors = np.full(values.shape, base_color, dtype=object)
        colors[top10] = top_color
        ax.bar(
            experts,
            values,
            width=0.92,
            color=colors,
            edgecolor="none",
            rasterized=True,
        )
        ax.set_title(f"Layer {layer}", fontsize=13, fontweight="bold", loc="left")
        ax.set_ylabel("Route share (%)")
        ax.set_xlim(-1, 384)
        ax.set_ylim(0, common_ymax)
        ax.set_xticks(np.arange(0, 384, 16))
        ax.grid(axis="y", color="#dce1e5", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)

        ordered_top5 = top5[np.argsort(values[top5])[::-1]]
        offsets = ((0, 7), (0, 19), (0, 7), (0, 19), (0, 7))
        for expert, offset in zip(ordered_top5, offsets):
            ax.annotate(
                f"E{expert}",
                xy=(expert, values[expert]),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#20262b",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#6c757d",
                    "linewidth": 0.45,
                },
            )

    axes[-1].set_xlabel("Expert ID")
    legend = [
        Patch(facecolor=base_color, edgecolor="none", label="Other experts"),
        Patch(facecolor=top_color, edgecolor="none", label="Top-10 experts"),
    ]
    axes[0].legend(handles=legend, loc="upper right", frameon=True)

    stem = f"pair1_last3_{kind}_expert_distribution"
    figure.savefig(OUTPUT_DIR / f"{stem}.png", dpi=240)
    figure.savefig(OUTPUT_DIR / f"{stem}.svg")
    plt.close(figure)


def plot_combined(result, common_ymax):
    experts = np.arange(result["valid"]["share_pct"].shape[1])
    valid_color = "#126782"
    repeat_color = "#c44536"

    figure, axes = plt.subplots(
        len(LAYERS),
        1,
        figsize=(19, 13),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    figure.suptitle(
        "Probe Pair 1 - Valid vs Repeat Expert Routing in Final Three Layers\n"
        "Route share normalized within each layer",
        fontsize=18,
        fontweight="bold",
    )

    for row, (ax, layer) in enumerate(zip(axes, LAYERS)):
        valid = result["valid"]["share_pct"][row]
        repeat = result["repeat"]["share_pct"][row]
        difference = repeat - valid
        largest_changes = np.argsort(np.abs(difference))[::-1][:5]

        ax.plot(
            experts,
            valid,
            color=valid_color,
            linewidth=1.25,
            linestyle="-",
            marker="o",
            markersize=2.8,
            markevery=8,
            alpha=0.9,
            label="Valid",
        )
        ax.plot(
            experts,
            repeat,
            color=repeat_color,
            linewidth=1.25,
            linestyle="--",
            marker="s",
            markersize=2.7,
            markevery=8,
            alpha=0.9,
            label="Repeat",
        )

        offsets = ((0, 18), (0, -25), (0, 18), (0, -25), (0, 18))
        for expert, offset in zip(largest_changes, offsets):
            higher = max(valid[expert], repeat[expert])
            ax.axvline(
                expert,
                color="#6c757d",
                linewidth=0.45,
                linestyle=":",
                alpha=0.6,
            )
            ax.annotate(
                f"E{expert}\nΔ{difference[expert]:+.2f}pp",
                xy=(expert, higher),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="bottom" if offset[1] > 0 else "top",
                fontsize=8,
                color="#20262b",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "#adb5bd",
                    "alpha": 0.82,
                },
            )

        ax.set_title(f"Layer {layer}", fontsize=13, fontweight="bold", loc="left")
        ax.set_ylabel("Route share (%)")
        ax.set_xlim(-1, 384)
        ax.set_ylim(0, common_ymax)
        ax.set_xticks(np.arange(0, 384, 16))
        ax.grid(axis="y", color="#dce1e5", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].legend(loc="upper right", frameon=True, ncol=2)
    axes[-1].set_xlabel("Expert ID")
    figure.savefig(
        OUTPUT_DIR / "pair1_last3_valid_repeat_line_comparison.png", dpi=240
    )
    figure.savefig(OUTPUT_DIR / "pair1_last3_valid_repeat_line_comparison.svg")
    plt.close(figure)


def write_csv_and_summary(result):
    csv_path = OUTPUT_DIR / "pair1_last3_expert_distribution.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "layer",
                "expert",
                "valid_hits",
                "valid_route_share_pct",
                "repeat_hits",
                "repeat_route_share_pct",
            ]
        )
        for row, layer in enumerate(LAYERS):
            for expert in range(result["valid"]["counts"].shape[1]):
                writer.writerow(
                    [
                        layer,
                        expert,
                        int(result["valid"]["counts"][row, expert]),
                        f"{result['valid']['share_pct'][row, expert]:.8f}",
                        int(result["repeat"]["counts"][row, expert]),
                        f"{result['repeat']['share_pct'][row, expert]:.8f}",
                    ]
                )

    summary = {
        "pair_index": PAIR_INDEX,
        "layers": list(LAYERS),
        "valid_generated_tokens": result["valid"]["tokens"],
        "repeat_generated_tokens": result["repeat"]["tokens"],
        "top10_by_layer": {},
    }
    for row, layer in enumerate(LAYERS):
        layer_summary = {}
        for kind in ("valid", "repeat"):
            values = result[kind]["share_pct"][row]
            ranking = np.argsort(values)[::-1][:10]
            layer_summary[kind] = [
                {
                    "expert": int(expert),
                    "route_share_pct": float(values[expert]),
                    "hits": int(result[kind]["counts"][row, expert]),
                }
                for expert in ranking
            ]
        summary["top10_by_layer"][str(layer)] = layer_summary

    (OUTPUT_DIR / "pair1_last3_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = load_last_layers()
    maximum = max(
        float(result["valid"]["share_pct"].max()),
        float(result["repeat"]["share_pct"].max()),
    )
    common_ymax = np.ceil(maximum * 1.22 * 2) / 2

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#343a40",
            "axes.linewidth": 0.8,
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
            "figure.facecolor": "#f7f8fa",
            "axes.facecolor": "#ffffff",
        }
    )
    plot_condition("valid", result["valid"], common_ymax)
    plot_condition("repeat", result["repeat"], common_ymax)
    plot_combined(result, common_ymax)
    summary = write_csv_and_summary(result)
    print(json.dumps(summary["top10_by_layer"], indent=2))


if __name__ == "__main__":
    main()
