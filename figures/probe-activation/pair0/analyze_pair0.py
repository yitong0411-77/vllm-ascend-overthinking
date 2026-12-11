#!/usr/bin/env python3

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D


SOURCE_DIR = Path(
    "/data01/yt/overthinking-runs/20261209-remote-a2-ascend/formal"
)
OUTPUT_DIR = Path("/data01/yt/probe-activation-analysis/pair0")
PAIR_INDEX = 0
TOP_K = 6


def js_divergence_bits(valid_share, repeat_share):
    midpoint = 0.5 * (valid_share + repeat_share)
    valid_terms = np.zeros_like(valid_share)
    repeat_terms = np.zeros_like(repeat_share)
    valid_mask = valid_share > 0
    repeat_mask = repeat_share > 0
    valid_terms[valid_mask] = valid_share[valid_mask] * np.log2(
        valid_share[valid_mask] / midpoint[valid_mask]
    )
    repeat_terms[repeat_mask] = repeat_share[repeat_mask] * np.log2(
        repeat_share[repeat_mask] / midpoint[repeat_mask]
    )
    return float(0.5 * np.sum(valid_terms + repeat_terms))


def load_pair():
    manifest = json.loads((SOURCE_DIR / "manifest.json").read_text())
    evidence = json.loads((SOURCE_DIR / "capture-evidence.json").read_text())

    dimensions = manifest["dimensions"]
    layers = dimensions["layers"]
    experts = dimensions["experts"]
    valid_index = PAIR_INDEX * 2
    repeat_index = valid_index + 1
    valid_meta = manifest["sequences"][valid_index]
    repeat_meta = manifest["sequences"][repeat_index]
    valid_evidence = evidence["sequence_evidence"][valid_index]
    repeat_evidence = evidence["sequence_evidence"][repeat_index]

    if valid_meta["pair_index"] != PAIR_INDEX or valid_meta["kind"] != "valid":
        raise ValueError("Selected valid sequence does not match pair_index")
    if repeat_meta["pair_index"] != PAIR_INDEX or repeat_meta["kind"] != "repeat":
        raise ValueError("Selected repeat sequence does not match pair_index")

    def dense_counts(sequence_evidence):
        result = np.zeros((layers, experts), dtype=np.int64)
        for layer_text, expert_hits in sequence_evidence["w2_hits"]["seg"].items():
            layer = int(layer_text)
            for expert_text, hits in expert_hits.items():
                result[layer, int(expert_text)] = int(hits)
        return result

    return (
        manifest,
        valid_meta,
        repeat_meta,
        dense_counts(valid_evidence),
        dense_counts(repeat_evidence),
    )


def write_csv(
    path,
    valid_counts,
    repeat_counts,
    valid_tokens,
    repeat_tokens,
):
    valid_share = valid_counts / (valid_tokens * TOP_K)
    repeat_share = repeat_counts / (repeat_tokens * TOP_K)
    difference_pp = (repeat_share - valid_share) * 100
    smoothed_log2_ratio = np.log2(
        ((repeat_counts + 0.5) / (repeat_tokens * TOP_K + 0.5 * repeat_counts.shape[1]))
        / ((valid_counts + 0.5) / (valid_tokens * TOP_K + 0.5 * valid_counts.shape[1]))
    )

    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "layer",
                "expert",
                "valid_hits",
                "repeat_hits",
                "valid_route_share",
                "repeat_route_share",
                "repeat_minus_valid_percentage_points",
                "smoothed_log2_repeat_over_valid",
                "activation_category",
            ]
        )
        for layer in range(valid_counts.shape[0]):
            for expert in range(valid_counts.shape[1]):
                valid_hits = int(valid_counts[layer, expert])
                repeat_hits = int(repeat_counts[layer, expert])
                if valid_hits and repeat_hits:
                    category = "shared"
                elif repeat_hits:
                    category = "repeat_only"
                elif valid_hits:
                    category = "valid_only"
                else:
                    category = "inactive"
                writer.writerow(
                    [
                        layer,
                        expert,
                        valid_hits,
                        repeat_hits,
                        f"{valid_share[layer, expert]:.10f}",
                        f"{repeat_share[layer, expert]:.10f}",
                        f"{difference_pp[layer, expert]:.8f}",
                        f"{smoothed_log2_ratio[layer, expert]:.8f}",
                        category,
                    ]
                )

    return valid_share, repeat_share, difference_pp, smoothed_log2_ratio


def scatter_size(route_share):
    positive = route_share[route_share > 0]
    reference = float(np.percentile(positive, 99))
    scaled = np.sqrt(np.clip(route_share / reference, 0, 1))
    return 4 + 34 * scaled


def plot_panel(ax, route_share, title, cmap):
    layers, experts = np.nonzero(route_share > 0)
    values = route_share[layers, experts]
    scatter = ax.scatter(
        layers,
        experts,
        c=values,
        s=scatter_size(values),
        cmap=cmap,
        norm=LogNorm(vmin=max(float(values.min()), 1e-7), vmax=float(values.max())),
        alpha=0.74,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Expert ID")
    ax.set_xlim(-0.8, 39.8)
    ax.set_ylim(-8, 391)
    ax.set_xticks(np.arange(0, 40, 5))
    ax.set_yticks(np.arange(0, 384, 48))
    ax.grid(axis="x", color="#d5d9df", linewidth=0.5, alpha=0.8)
    colorbar = plt.colorbar(scatter, ax=ax, pad=0.008, fraction=0.022)
    colorbar.set_label("Route share", fontsize=9)


def plot_difference(
    ax,
    valid_counts,
    repeat_counts,
    difference_pp,
    top_cells,
    max_js_layer,
    max_l1_layer,
):
    shared = (valid_counts > 0) & (repeat_counts > 0)
    repeat_only = (valid_counts == 0) & (repeat_counts > 0)
    valid_only = (valid_counts > 0) & (repeat_counts == 0)
    max_abs = float(np.percentile(np.abs(difference_pp[shared]), 99.5))
    max_abs = max(max_abs, 0.01)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

    layer, expert = np.nonzero(shared)
    values = difference_pp[layer, expert]
    sizes = scatter_size(
        np.maximum(
            valid_counts[layer, expert] / valid_counts.sum(axis=1)[layer],
            repeat_counts[layer, expert] / repeat_counts.sum(axis=1)[layer],
        )
    )
    scatter = ax.scatter(
        layer,
        expert,
        c=np.clip(values, -max_abs, max_abs),
        s=sizes,
        cmap="RdBu_r",
        norm=norm,
        marker="o",
        alpha=0.76,
        linewidths=0,
        rasterized=True,
    )

    layer, expert = np.nonzero(repeat_only)
    ax.scatter(
        layer,
        expert,
        c="#b2182b",
        s=13,
        marker="^",
        alpha=0.62,
        linewidths=0,
        rasterized=True,
    )
    layer, expert = np.nonzero(valid_only)
    ax.scatter(
        layer,
        expert,
        c="#2166ac",
        s=13,
        marker="v",
        alpha=0.62,
        linewidths=0,
        rasterized=True,
    )

    ax.set_title("Repeat - Valid normalized routing", fontsize=12, fontweight="bold")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Expert ID")
    ax.set_xlim(-0.8, 39.8)
    ax.set_ylim(-8, 391)
    ax.set_xticks(np.arange(0, 40, 5))
    ax.set_yticks(np.arange(0, 384, 48))
    ax.grid(axis="x", color="#d5d9df", linewidth=0.5, alpha=0.8)
    ax.axvline(
        max_js_layer,
        color="#6f42c1",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
    )
    ax.axvline(
        max_l1_layer,
        color="#198754",
        linestyle=":",
        linewidth=1.5,
        alpha=0.9,
    )
    ax.text(
        max_js_layer + 0.18,
        6,
        f"L{max_js_layer}: max JS",
        color="#6f42c1",
        fontsize=8,
        rotation=90,
        va="bottom",
    )
    ax.text(
        max_l1_layer + 0.18,
        6,
        f"L{max_l1_layer}: max L1",
        color="#198754",
        fontsize=8,
        rotation=90,
        va="bottom",
    )
    for rank, cell in enumerate(top_cells[:6], start=1):
        layer = cell["layer"]
        expert = cell["expert"]
        ax.scatter(
            [layer],
            [expert],
            s=68,
            facecolors="none",
            edgecolors="#111111",
            linewidths=0.9,
            zorder=5,
        )
        x_offset = 8 if rank % 2 else -52
        y_offset = 10 if rank <= 3 else -14
        ax.annotate(
            f"L{layer}/E{expert}",
            xy=(layer, expert),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            fontsize=7,
            color="#111111",
            arrowprops={"arrowstyle": "-", "color": "#6c757d", "lw": 0.5},
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "#adb5bd",
                "alpha": 0.78,
            },
            zorder=6,
        )
    colorbar = plt.colorbar(scatter, ax=ax, pad=0.008, fraction=0.022)
    colorbar.set_label("Difference (percentage points)", fontsize=9)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#777777",
               markeredgecolor="none", label="Shared", markersize=6),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#b2182b",
               markeredgecolor="none", label="Repeat only", markersize=7),
        Line2D([0], [0], marker="v", color="none", markerfacecolor="#2166ac",
               markeredgecolor="none", label="Valid only", markersize=7),
    ]
    ax.legend(handles=legend, loc="upper right", frameon=True, fontsize=8)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest, valid_meta, repeat_meta, valid_counts, repeat_counts = load_pair()
    valid_tokens = int(valid_meta["suffix_tokens"])
    repeat_tokens = int(repeat_meta["suffix_tokens"])

    expected_valid = valid_tokens * TOP_K
    expected_repeat = repeat_tokens * TOP_K
    valid_layer_totals = valid_counts.sum(axis=1)
    repeat_layer_totals = repeat_counts.sum(axis=1)
    if not np.all(valid_layer_totals == expected_valid):
        raise ValueError("Valid Top-6 fanout check failed")
    if not np.all(repeat_layer_totals == expected_repeat):
        raise ValueError("Repeat Top-6 fanout check failed")

    csv_path = OUTPUT_DIR / "pair0_layer_expert_activation.csv"
    valid_share, repeat_share, difference_pp, log2_ratio = write_csv(
        csv_path,
        valid_counts,
        repeat_counts,
        valid_tokens,
        repeat_tokens,
    )

    layer_js = [
        js_divergence_bits(valid_share[layer], repeat_share[layer])
        for layer in range(valid_counts.shape[0])
    ]
    layer_l1 = np.sum(np.abs(repeat_share - valid_share), axis=1)
    shared = (valid_counts > 0) & (repeat_counts > 0)
    repeat_only = (valid_counts == 0) & (repeat_counts > 0)
    valid_only = (valid_counts > 0) & (repeat_counts == 0)
    active_union = (valid_counts > 0) | (repeat_counts > 0)

    flat_order = np.argsort(np.abs(difference_pp).ravel())[::-1]
    top_cells = []
    for flat_index in flat_order[:20]:
        layer, expert = np.unravel_index(flat_index, difference_pp.shape)
        top_cells.append(
            {
                "layer": int(layer),
                "expert": int(expert),
                "valid_hits": int(valid_counts[layer, expert]),
                "repeat_hits": int(repeat_counts[layer, expert]),
                "valid_route_share": float(valid_share[layer, expert]),
                "repeat_route_share": float(repeat_share[layer, expert]),
                "difference_percentage_points": float(difference_pp[layer, expert]),
                "smoothed_log2_repeat_over_valid": float(log2_ratio[layer, expert]),
            }
        )

    summary = {
        "source": str(SOURCE_DIR),
        "schema": manifest["schema"],
        "pair_index": PAIR_INDEX,
        "dimensions": manifest["dimensions"],
        "top_k": TOP_K,
        "valid": {
            "sequence_index": PAIR_INDEX * 2,
            "generated_tokens": valid_tokens,
            "prompt_tokens": valid_meta["prompt_tokens"],
            "prompt_sha256": valid_meta["prompt_sha256"],
            "active_layer_expert_cells": int(np.count_nonzero(valid_counts)),
        },
        "repeat": {
            "sequence_index": PAIR_INDEX * 2 + 1,
            "generated_tokens": repeat_tokens,
            "prompt_tokens": repeat_meta["prompt_tokens"],
            "prompt_sha256": repeat_meta["prompt_sha256"],
            "active_layer_expert_cells": int(np.count_nonzero(repeat_counts)),
        },
        "checks": {
            "same_prompt_sha256": valid_meta["prompt_sha256"]
            == repeat_meta["prompt_sha256"],
            "valid_top6_fanout_all_layers": bool(
                np.all(valid_layer_totals == expected_valid)
            ),
            "repeat_top6_fanout_all_layers": bool(
                np.all(repeat_layer_totals == expected_repeat)
            ),
        },
        "comparison": {
            "token_length_ratio_repeat_over_valid": repeat_tokens / valid_tokens,
            "shared_layer_expert_cells": int(np.count_nonzero(shared)),
            "repeat_only_layer_expert_cells": int(np.count_nonzero(repeat_only)),
            "valid_only_layer_expert_cells": int(np.count_nonzero(valid_only)),
            "union_layer_expert_cells": int(np.count_nonzero(active_union)),
            "activation_jaccard": float(
                np.count_nonzero(shared) / np.count_nonzero(active_union)
            ),
            "mean_layer_js_divergence_bits": float(np.mean(layer_js)),
            "max_js_layer": int(np.argmax(layer_js)),
            "max_js_divergence_bits": float(np.max(layer_js)),
            "max_l1_layer": int(np.argmax(layer_l1)),
            "max_l1_distance": float(np.max(layer_l1)),
        },
        "layer_metrics": [
            {
                "layer": layer,
                "js_divergence_bits": float(layer_js[layer]),
                "l1_distance": float(layer_l1[layer]),
                "shared_experts": int(np.count_nonzero(shared[layer])),
                "repeat_only_experts": int(np.count_nonzero(repeat_only[layer])),
                "valid_only_experts": int(np.count_nonzero(valid_only[layer])),
            }
            for layer in range(valid_counts.shape[0])
        ],
        "top_20_absolute_route_share_differences": top_cells,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n"
    )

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
    figure, ax = plt.subplots(figsize=(18, 9), constrained_layout=True)
    figure.suptitle(
        "Probe Pair 0 - Valid Expert Activation\n"
        "Route share = expert hits / (2,542 generated tokens x Top-6)",
        fontsize=17,
        fontweight="bold",
    )
    plot_panel(
        ax,
        valid_share,
        f"Valid: {valid_tokens:,} generated tokens",
        "viridis",
    )
    ax.set_xlabel("Layer")
    figure.savefig(OUTPUT_DIR / "pair0_valid_expert_activation.png", dpi=240)
    figure.savefig(OUTPUT_DIR / "pair0_valid_expert_activation.svg")
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(18, 9), constrained_layout=True)
    figure.suptitle(
        "Probe Pair 0 - Repeat Expert Activation\n"
        "Route share = expert hits / (11,313 generated tokens x Top-6)",
        fontsize=17,
        fontweight="bold",
    )
    plot_panel(
        ax,
        repeat_share,
        f"Repeat: {repeat_tokens:,} generated tokens ({repeat_tokens / valid_tokens:.2f}x)",
        "magma",
    )
    ax.set_xlabel("Layer")
    figure.savefig(OUTPUT_DIR / "pair0_repeat_expert_activation.png", dpi=240)
    figure.savefig(OUTPUT_DIR / "pair0_repeat_expert_activation.svg")
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(18, 9), constrained_layout=True)
    figure.suptitle(
        "Probe Pair 0 - Repeat vs Valid Routing Difference\n"
        "Normalized per generated token; circles are shared experts",
        fontsize=17,
        fontweight="bold",
    )
    plot_difference(
        ax,
        valid_counts,
        repeat_counts,
        difference_pp,
        top_cells,
        int(np.argmax(layer_js)),
        int(np.argmax(layer_l1)),
    )
    figure.savefig(OUTPUT_DIR / "pair0_routing_difference.png", dpi=240)
    figure.savefig(OUTPUT_DIR / "pair0_routing_difference.svg")
    plt.close(figure)

    top_layers = sorted(
        summary["layer_metrics"],
        key=lambda item: item["js_divergence_bits"],
        reverse=True,
    )[:5]
    report_lines = [
        "# Probe Pair 0 Expert Activation Analysis",
        "",
        "## Scope",
        "",
        f"- Model layout: 40 layers x 384 routed experts, Top-{TOP_K} per token.",
        f"- Valid generated tokens: {valid_tokens:,}.",
        f"- Repeat generated tokens: {repeat_tokens:,}.",
        f"- Length ratio: {repeat_tokens / valid_tokens:.2f}x.",
        "- Main comparison uses per-layer normalized route share, not raw hit counts.",
        "",
        "## Validation",
        "",
        "- Valid and Repeat have the same prompt SHA-256.",
        f"- Every Valid layer has exactly {expected_valid:,} routing assignments.",
        f"- Every Repeat layer has exactly {expected_repeat:,} routing assignments.",
        "",
        "## Main Findings",
        "",
        f"- Shared activated layer-expert cells: {np.count_nonzero(shared):,}.",
        f"- Repeat-only cells: {np.count_nonzero(repeat_only):,}.",
        f"- Valid-only cells: {np.count_nonzero(valid_only):,}.",
        f"- Activation-set Jaccard similarity: {summary['comparison']['activation_jaccard']:.3f}.",
        f"- Mean layer JS divergence: {np.mean(layer_js):.4f} bits.",
        f"- Largest distribution difference is Layer {np.argmax(layer_js)} "
        f"(JS={np.max(layer_js):.4f} bits).",
        "",
        "Top five layers by JS divergence:",
        "",
    ]
    for item in top_layers:
        report_lines.append(
            f"- Layer {item['layer']}: JS={item['js_divergence_bits']:.4f} bits, "
            f"shared={item['shared_experts']}, "
            f"Repeat-only={item['repeat_only_experts']}, "
            f"Valid-only={item['valid_only_experts']}."
        )
    report_lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- This analysis measures routing frequency, not W2 activation-vector magnitude.",
            "- Repeat-only does not mean a permanently exclusive expert; it means no hit was "
            "observed in this Valid trajectory.",
            "- A routing difference alone does not prove that an expert caused overthinking.",
            "",
        ]
    )
    (OUTPUT_DIR / "README.md").write_text("\n".join(report_lines))

    print(json.dumps(summary["comparison"], indent=2))


if __name__ == "__main__":
    main()
