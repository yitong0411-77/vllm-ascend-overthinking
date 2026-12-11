#!/usr/bin/env python3
"""Select W2 columns for final-residual elbow-selected experts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import torch
from safetensors import safe_open

from ascend_a2_score import (
    A2_SCHEMA,
    QuantizedW2,
    mxfp4_decode,
    paired_diff,
    paired_diff_loose,
)
from elbow_selection import select_cumulative_knee, select_elbow_cutoff

FINAL_SCHEMA = "ascend-final-resid-v1"
WINDOWS = (96, 128, 160, 192, 256)


def select_columns(scores):
    order = torch.argsort(scores, descending=True)
    ordered = scores[order]
    positive = ordered[ordered > 0]
    transformed = [math.log1p(float(value)) for value in positive]
    stable, elbow = select_elbow_cutoff(
        transformed,
        windows=WINDOWS,
        min_segment=8,
    )
    if stable is None:
        raise RuntimeError(f"no stable log1p elbow: {elbow}")
    raw, _ = select_elbow_cutoff(
        [float(value) for value in ordered]
    )
    cumulative, _ = select_cumulative_knee(
        [float(value) for value in ordered]
    )
    breakpoints = [
        fit["cutoff_rank"] for fit in elbow["fits"]
    ]
    spread = max(breakpoints) - min(breakpoints)
    if spread > 16:
        cutoff = 128
    else:
        cutoff = math.ceil((2 * stable) / 16) * 16
        cutoff = min(128, max(64, cutoff))
    columns = order[:cutoff]
    positive_total = positive.sum()
    share = float(scores[columns].sum() / positive_total)
    return columns, {
        "method": {
            "transform": "log1p(score)",
            "stable_elbow": "median breakpoint across windows",
            "windows": list(WINDOWS),
            "min_segment": 8,
            "unstable_if_spread_gt": 16,
            "buffer": "2x stable elbow",
            "rounding": "round up to 16",
            "bounds": [64, 128],
            "unstable_behavior": "use upper bound 128",
        },
        "status": "selected",
        "cutoff_rank": cutoff,
        "raw_elbow": raw,
        "cumulative_knee": cumulative,
        "log1p_elbows": breakpoints,
        "median_log1p_elbow": int(
            statistics.median_low(sorted(breakpoints))
        ),
        "breakpoint_spread": spread,
        "positive_neurons": int(positive.numel()),
        "selected_positive_share": share,
        "selected_columns": [
            int(column) for column in columns.tolist()
        ],
    }


def load_inputs(args):
    report = json.loads(args.score.read_text())
    stats = torch.load(
        args.stats,
        weights_only=False,
        map_location="cpu",
        mmap=True,
    )
    final = torch.load(
        args.final_resid,
        weights_only=False,
        map_location="cpu",
    )
    if stats.get("schema") != A2_SCHEMA:
        raise ValueError(
            f"stats schema mismatch: {stats.get('schema')}"
        )
    if final.get("schema") != FINAL_SCHEMA:
        raise ValueError(
            f"final residual schema mismatch: {final.get('schema')}"
        )
    if len(stats["n_i"]) != 8 or len(final["final_resid"]) != 8:
        raise ValueError("selection requires four valid/repeat pairs")
    if not report.get("selection"):
        raise ValueError("score report has no selected experts")
    return report, stats, final


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "layer",
                "expert",
                "q",
                "q_recomputed",
                "raw_elbow_rank",
                "cumulative_knee_rank",
                "selected_rank",
                "selected_positive_share",
            ]
        )
        for row in rows:
            selection = row["selection"]
            writer.writerow(
                [
                    row["layer"],
                    row["expert"],
                    f"{row['q']:.8f}",
                    f"{row['q_recomputed']:.8f}",
                    selection["raw_elbow"],
                    selection["cumulative_knee"],
                    selection["cutoff_rank"],
                    f"{selection['selected_positive_share']:.8f}",
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--final-resid", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--csv",
        type=Path,
        help="optional compact diagnostics CSV",
    )
    args = parser.parse_args()

    report, stats, final = load_inputs(args)
    n_layers = len(stats["ffn_in"][0])
    ffn_in = torch.stack(
        [
            torch.stack(
                [sequence[layer] for layer in range(n_layers)]
            )
            for sequence in stats["ffn_in"]
        ]
    ).float()
    delta_in = paired_diff(ffn_in)
    delta_final = paired_diff(
        torch.stack(final["final_resid"]).float()
    )
    checkpoint = QuantizedW2(args.checkpoint)
    results = []

    for target in report["selection"]:
        layer = int(target["layer"])
        expert = int(target["key"])
        vector = (
            delta_final
            if layer == n_layers - 1
            else delta_in[layer + 1]
        )
        norm = vector.norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError(f"L{layer}/E{expert}: degenerate direction")
        direction = vector / norm
        rows = [
            (sequence.get(layer, {}).get(expert) or {}).get("seg")
            for sequence in stats["w2"]
        ]
        delta_activation = paired_diff_loose(rows)
        if delta_activation is None:
            raise ValueError(
                f"L{layer}/E{expert}: no activation difference"
            )
        shard = checkpoint.shard_for_layer(layer, [expert])
        with safe_open(shard, framework="pt") as handle:
            weight = mxfp4_decode(
                handle.get_tensor(
                    checkpoint.name(layer, expert, "weight")
                ),
                handle.get_tensor(
                    checkpoint.name(layer, expert, "scale")
                ),
            ).float()
        projection = direction @ weight
        scores = delta_activation * projection
        columns, diagnostics = select_columns(scores)
        q_recomputed = float(projection @ delta_activation)
        result = {
            "layer": layer,
            "expert": expert,
            "name": target["name"],
            "q": float(target["q"]),
            "q_recomputed": q_recomputed,
            "direction": (
                "normalize(paired_diff(pre_final_norm_residual))"
                if layer == n_layers - 1
                else "normalize(paired_diff(ffn_in)[layer+1])"
            ),
            "coverage": target["coverage"],
            "total_neurons": int(scores.numel()),
            "selection": diagnostics,
            "raw_elbow_rank": diagnostics["raw_elbow"],
            "cumulative_knee_rank": diagnostics[
                "cumulative_knee"
            ],
            "selected_rank": diagnostics["cutoff_rank"],
            "selected_columns": [
                int(column) for column in columns.tolist()
            ],
        }
        results.append(result)
        print(
            f"L{layer:02d}/E{expert:03d} "
            f"q={target['q']:.3f} "
            f"stable={diagnostics['median_log1p_elbow']} "
            f"spread={diagnostics['breakpoint_spread']} "
            f"selected={diagnostics['cutoff_rank']}"
        )

    output = {
        "schema": "final-resid-neuron-selection-v2",
        "source_report": str(args.score.resolve()),
        "stats": str(args.stats.resolve()),
        "final_resid": str(args.final_resid.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "direction_rule": {
            "layers_0_to_38": (
                "normalize(paired_diff(ffn_in)[l+1])"
            ),
            "layer_39": (
                "normalize(paired_diff(pre_final_norm_residual))"
            ),
        },
        "selection_method": (
            "log1p multiscale elbow + stability gate + "
            "2x buffer + 16-column alignment"
        ),
        "experts": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.csv, results)
    print(
        f"saved {args.output}: {len(results)} experts, "
        f"{sum(row['selected_rank'] for row in results)} columns"
    )


if __name__ == "__main__":
    main()
