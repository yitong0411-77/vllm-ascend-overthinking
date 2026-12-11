#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D


SOURCE_DIR = Path(
    "/data01/yt/overthinking-runs/20261209-remote-a2-ascend/formal"
)
TOP_K = 6


def load_counts(pair_index):
    manifest = json.loads((SOURCE_DIR / "manifest.json").read_text())
    evidence = json.loads((SOURCE_DIR / "capture-evidence.json").read_text())
    layers = manifest["dimensions"]["layers"]
    experts = manifest["dimensions"]["experts"]

    def sequence_counts(sequence_index):
        counts = np.zeros((layers, experts), dtype=np.int64)
        hits = evidence["sequence_evidence"][sequence_index]["w2_hits"]["seg"]
        for layer_text, expert_hits in hits.items():
            for expert_text, value in expert_hits.items():
                counts[int(layer_text), int(expert_text)] = int(value)
        tokens = int(manifest["sequences"][sequence_index]["suffix_tokens"])
        if not np.all(counts.sum(axis=1) == tokens * TOP_K):
            raise ValueError(f"Top-{TOP_K} fanout check failed for sequence {sequence_index}")
        return counts, tokens

    valid_counts, valid_tokens = sequence_counts(pair_index * 2)
    repeat_counts, repeat_tokens = sequence_counts(pair_index * 2 + 1)
    return valid_counts, repeat_counts, valid_tokens, repeat_tokens


def effective_expert_count(distribution):
    entropy_terms = np.zeros_like(distribution)
    mask = distribution > 0
    entropy_terms[mask] = distribution[mask] * np.log(distribution[mask])
    entropy = -np.sum(entropy_terms, axis=1)
    return np.exp(entropy)


def experts_for_mass(distribution, target=0.9):
    sorted_share = np.sort(distribution, axis=1)[:, ::-1]
    cumulative = np.cumsum(sorted_share, axis=1)
    return np.argmax(cumulative >= target, axis=1) + 1


def top_n_share(distribution, n=10):
    return np.sum(np.sort(distribution, axis=1)[:, -n:], axis=1)


def js_divergence(valid, repeat):
    midpoint = 0.5 * (valid + repeat)
    terms = np.zeros_like(valid)
    valid_mask = valid > 0
    repeat_mask = repeat > 0
    terms[valid_mask] += 0.5 * valid[valid_mask] * np.log2(
        valid[valid_mask] / midpoint[valid_mask]
    )
    terms[repeat_mask] += 0.5 * repeat[repeat_mask] * np.log2(
        repeat[repeat_mask] / midpoint[repeat_mask]
    )
    return np.sum(terms, axis=1)


def style_axes(ax):
    ax.set_xlim(-0.5, 39.5)
    ax.set_xticks(np.arange(0, 40, 2))
    ax.grid(axis="x", color="#d7dce2", linewidth=0.55)
    ax.grid(axis="y", color="#e9ecef", linewidth=0.45)
    ax.spines[["top", "right"]].set_visible(False)


def plot_pair(ax, layers, valid, repeat, ylabel, title, percent=False):
    ax.plot(
        layers,
        valid * (100 if percent else 1),
        color="#126782",
        linewidth=1.8,
        marker="o",
        markersize=3.6,
        label="Valid",
    )
    ax.plot(
        layers,
        repeat * (100 if percent else 1),
        color="#c44536",
        linewidth=1.8,
        linestyle="--",
        marker="s",
        markersize=3.4,
        label="Repeat",
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    style_axes(ax)


def make_layer_overview(valid_share, repeat_share, pair_index, output_dir):
    layers = np.arange(valid_share.shape[0])
    valid_effective = effective_expert_count(valid_share)
    repeat_effective = effective_expert_count(repeat_share)
    valid_mass90 = experts_for_mass(valid_share)
    repeat_mass90 = experts_for_mass(repeat_share)
    valid_top10 = top_n_share(valid_share)
    repeat_top10 = top_n_share(repeat_share)
    js = js_divergence(valid_share, repeat_share)
    total_variation = 0.5 * np.sum(np.abs(repeat_share - valid_share), axis=1)

    figure, axes = plt.subplots(4, 1, figsize=(16, 14), sharex=True, constrained_layout=True)
    figure.suptitle(
        f"Probe Pair {pair_index}: Layer-wise Expert Routing Distribution",
        fontsize=18,
        fontweight="bold",
    )

    plot_pair(
        axes[0],
        layers,
        valid_effective,
        repeat_effective,
        "Effective experts",
        "Distribution breadth (exp of routing entropy)",
    )
    plot_pair(
        axes[1],
        layers,
        valid_mass90,
        repeat_mass90,
        "Expert count",
        "Experts needed to cover 90% of routing mass",
    )
    plot_pair(
        axes[2],
        layers,
        valid_top10,
        repeat_top10,
        "Top-10 share (%)",
        "Routing concentration in each layer",
        percent=True,
    )

    axes[3].plot(
        layers,
        js,
        color="#6f42c1",
        linewidth=1.9,
        marker="D",
        markersize=3.7,
        label="JS divergence (bits)",
    )
    axes[3].plot(
        layers,
        total_variation,
        color="#198754",
        linewidth=1.9,
        linestyle="--",
        marker="^",
        markersize=4.0,
        label="Total variation distance",
    )
    axes[3].set_title("Valid vs Repeat distribution distance", fontsize=12, fontweight="bold")
    axes[3].set_ylabel("Distance")
    axes[3].set_xlabel("Layer")
    style_axes(axes[3])

    top_layers = np.argsort(js)[-5:][::-1]
    for layer in top_layers:
        axes[3].annotate(
            f"L{layer}",
            xy=(layer, js[layer]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#5a189a",
        )

    valid_repeat_legend = [
        Line2D([0], [0], color="#126782", marker="o", lw=1.8, label="Valid"),
        Line2D(
            [0],
            [0],
            color="#c44536",
            marker="s",
            linestyle="--",
            lw=1.8,
            label="Repeat",
        ),
    ]
    axes[0].legend(handles=valid_repeat_legend, loc="best", frameon=True)
    axes[3].legend(loc="best", frameon=True)

    figure.savefig(
        output_dir / f"pair{pair_index}_layer_distribution_patterns.png", dpi=240
    )
    figure.savefig(output_dir / f"pair{pair_index}_layer_distribution_patterns.svg")
    plt.close(figure)

    return {
        "valid_effective_experts": valid_effective,
        "repeat_effective_experts": repeat_effective,
        "valid_experts_for_90pct": valid_mass90,
        "repeat_experts_for_90pct": repeat_mass90,
        "valid_top10_share": valid_top10,
        "repeat_top10_share": repeat_top10,
        "js_divergence_bits": js,
        "total_variation_distance": total_variation,
    }


def make_difference_heatmap(difference_pp, metrics, pair_index, output_dir):
    max_abs = max(float(np.percentile(np.abs(difference_pp), 99.7)), 0.1)
    norm = SymLogNorm(
        linthresh=0.02,
        linscale=0.8,
        vmin=-max_abs,
        vmax=max_abs,
        base=10,
    )

    figure, ax = plt.subplots(figsize=(16, 12), constrained_layout=True)
    image = ax.imshow(
        difference_pp.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=norm,
        extent=(-0.5, 39.5, -0.5, 383.5),
    )
    ax.set_title(
        f"Probe Pair {pair_index}: Repeat - Valid Routing Share Heatmap\n"
        "Red = more routing in Repeat; blue = more routing in Valid",
        fontsize=17,
        fontweight="bold",
    )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Expert ID")
    ax.set_xticks(np.arange(0, 40, 2))
    ax.set_yticks(np.arange(0, 384, 24))

    js = metrics["js_divergence_bits"]
    total_variation = metrics["total_variation_distance"]
    max_js_layer = int(np.argmax(js))
    max_tv_layer = int(np.argmax(total_variation))
    ax.axvline(max_js_layer, color="#6f42c1", linestyle="--", linewidth=1.6)
    ax.axvline(max_tv_layer, color="#198754", linestyle=":", linewidth=1.8)

    order = np.argsort(np.abs(difference_pp).ravel())[::-1][:10]
    for flat_index in order:
        layer, expert = np.unravel_index(flat_index, difference_pp.shape)
        ax.scatter(
            layer,
            expert,
            s=48,
            facecolors="none",
            edgecolors="#111111",
            linewidths=0.8,
        )
        ax.annotate(
            f"L{layer}/E{expert}",
            xy=(layer, expert),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7,
            color="#111111",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "#adb5bd",
                "alpha": 0.82,
            },
        )

    colorbar = figure.colorbar(image, ax=ax, pad=0.015, fraction=0.028)
    colorbar.set_label("Repeat - Valid route share (percentage points)")
    legend = [
        Line2D(
            [0],
            [0],
            color="#6f42c1",
            linestyle="--",
            lw=1.6,
            label=f"L{max_js_layer}: max JS",
        ),
        Line2D(
            [0],
            [0],
            color="#198754",
            linestyle=":",
            lw=1.8,
            label=f"L{max_tv_layer}: max total variation",
        ),
    ]
    ax.legend(handles=legend, loc="upper right", frameon=True)
    figure.savefig(
        output_dir / f"pair{pair_index}_routing_difference_heatmap.png", dpi=240
    )
    figure.savefig(output_dir / f"pair{pair_index}_routing_difference_heatmap.svg")
    plt.close(figure)


def write_pattern_summary(metrics, pair_index, output_dir, valid_tokens, repeat_tokens):
    js = metrics["js_divergence_bits"]
    total_variation = metrics["total_variation_distance"]
    valid_effective = metrics["valid_effective_experts"]
    repeat_effective = metrics["repeat_effective_experts"]
    valid_mass90 = metrics["valid_experts_for_90pct"]
    repeat_mass90 = metrics["repeat_experts_for_90pct"]
    valid_top10 = metrics["valid_top10_share"]
    repeat_top10 = metrics["repeat_top10_share"]

    summary = {
        "pair_index": pair_index,
        "valid_generated_tokens": valid_tokens,
        "repeat_generated_tokens": repeat_tokens,
        "repeat_over_valid_length_ratio": repeat_tokens / valid_tokens,
        "mean_effective_experts": {
            "valid": float(np.mean(valid_effective)),
            "repeat": float(np.mean(repeat_effective)),
        },
        "mean_experts_for_90pct_mass": {
            "valid": float(np.mean(valid_mass90)),
            "repeat": float(np.mean(repeat_mass90)),
        },
        "mean_top10_route_share": {
            "valid": float(np.mean(valid_top10)),
            "repeat": float(np.mean(repeat_top10)),
        },
        "largest_js_layers": [
            {
                "layer": int(layer),
                "js_divergence_bits": float(js[layer]),
                "total_variation_distance": float(total_variation[layer]),
            }
            for layer in np.argsort(js)[-10:][::-1]
        ],
        "largest_effective_expert_changes": [
            {
                "layer": int(layer),
                "valid": float(valid_effective[layer]),
                "repeat": float(repeat_effective[layer]),
                "repeat_minus_valid": float(
                    repeat_effective[layer] - valid_effective[layer]
                ),
            }
            for layer in np.argsort(np.abs(repeat_effective - valid_effective))[-10:][::-1]
        ],
    }
    (output_dir / "distribution_pattern_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-index", type=int, default=0, choices=range(4))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    pair_index = args.pair_index
    output_dir = args.output_dir or Path(
        f"/data01/yt/probe-activation-analysis/pair{pair_index}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_counts, repeat_counts, valid_tokens, repeat_tokens = load_counts(pair_index)
    valid_share = valid_counts / (valid_tokens * TOP_K)
    repeat_share = repeat_counts / (repeat_tokens * TOP_K)
    difference_pp = (repeat_share - valid_share) * 100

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
    metrics = make_layer_overview(valid_share, repeat_share, pair_index, output_dir)
    make_difference_heatmap(difference_pp, metrics, pair_index, output_dir)
    write_pattern_summary(
        metrics,
        pair_index,
        output_dir,
        valid_tokens,
        repeat_tokens,
    )


if __name__ == "__main__":
    main()
