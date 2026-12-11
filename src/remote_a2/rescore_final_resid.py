#!/usr/bin/env python3
"""Re-score A2 experts with the pre-final-RMSNorm direction at layer 39."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from ascend_a2_score import (
    A2_SCHEMA,
    QuantizedW2,
    file_digest,
    paired_diff,
    paired_diff_loose,
    select_elbow_targets,
    write_json,
)

FINAL_SCHEMA = "ascend-final-resid-v1"


def load_final_direction(path):
    data = torch.load(path, weights_only=False, map_location="cpu")
    if data.get("schema") != FINAL_SCHEMA:
        raise ValueError(
            f"expected {FINAL_SCHEMA}, found {data.get('schema')}"
        )
    if len(data["final_resid"]) != 8:
        raise ValueError("final residual capture must hold 8 sequences")
    return paired_diff(torch.stack(data["final_resid"]).float()), data


def coverage_for(rows):
    return {
        "valid_sequences": sum(
            row is not None for row in rows[0::2]
        ),
        "repeat_sequences": sum(
            row is not None for row in rows[1::2]
        ),
        "complete_pairs": sum(
            left is not None and right is not None
            for left, right in zip(rows[0::2], rows[1::2])
        ),
    }


def layer_histogram(targets):
    return dict(
        sorted(Counter(row["layer"] for row in targets).items())
    )


def baseline_comparison(baseline, scored, selection):
    base_selection = {
        (row["layer"], row["key"]): row
        for row in baseline["selection"]
    }
    new_selection = {
        (row["layer"], row["key"]): row for row in selection
    }
    scored_map = {
        (row["layer"], row["key"]): row for row in scored
    }
    tracked = []
    for key, old in base_selection.items():
        new = scored_map.get(key)
        new_q = None if new is None else new["q"]
        tracked.append(
            {
                "layer": key[0],
                "expert": key[1],
                "q_baseline": old["q"],
                "q_rescored": new_q,
                "sign_flipped": (
                    new_q is not None and new_q < 0 < old["q"]
                ),
                "still_in_elbow": key in new_selection,
                "coverage": old["coverage"],
            }
        )
    top_n = max(len(base_selection), len(new_selection))
    return {
        "counts": {
            "scored_experts": len(scored),
            "baseline_elbow": len(base_selection),
            "rescored_elbow": len(new_selection),
        },
        "layer_distribution": {
            "baseline_elbow": layer_histogram(
                baseline["selection"]
            ),
            "rescored_elbow": layer_histogram(selection),
            f"baseline_top{top_n}": layer_histogram(
                baseline.get("targets", [])[:top_n]
            ),
            f"rescored_top{top_n}": layer_histogram(
                scored[:top_n]
            ),
        },
        "overlap": {
            "elbow_intersection": len(
                base_selection.keys() & new_selection.keys()
            ),
            "elbow_baseline_only": sorted(
                [
                    list(key)
                    for key in base_selection.keys()
                    - new_selection.keys()
                ]
            ),
            "elbow_rescored_only": sorted(
                [
                    list(key)
                    for key in new_selection.keys()
                    - base_selection.keys()
                ]
            ),
        },
        "baseline_targets_sign_flips": sum(
            row["sign_flipped"] for row in tracked
        ),
        "tracked_baseline_targets": tracked,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--final-resid", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="optional original score-elbow.json for ranking comparison",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer-limit", type=int)
    args = parser.parse_args()

    stats = torch.load(
        args.stats,
        weights_only=False,
        map_location="cpu",
        mmap=True,
    )
    if stats.get("schema") != A2_SCHEMA:
        raise ValueError(
            f"stats schema mismatch: {stats.get('schema')}"
        )
    if len(stats["n_i"]) != 8:
        raise ValueError("rescoring requires four valid/repeat pairs")
    delta_final, final_meta = load_final_direction(args.final_resid)
    n_layers = len(stats["ffn_in"][0])
    limit = (
        n_layers
        if args.layer_limit is None
        else min(args.layer_limit, n_layers)
    )
    ffn_in = torch.stack(
        [
            torch.stack(
                [sequence[layer] for layer in range(n_layers)]
            )
            for sequence in stats["ffn_in"]
        ]
    ).float()
    delta_in = paired_diff(ffn_in)

    def direction(layer):
        vector = (
            delta_final
            if layer == n_layers - 1
            else delta_in[layer + 1]
        )
        norm = vector.norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError(f"layer {layer}: degenerate direction")
        return vector / norm

    checkpoint = QuantizedW2(args.checkpoint)
    scored = []
    for layer in range(limit):
        layer_stats = [
            sequence.get(layer, {}) for sequence in stats["w2"]
        ]
        experts = sorted(
            {
                expert
                for sequence in layer_stats
                for expert in sequence
                if expert != "shared"
            }
        )
        activations = {}
        coverage = {}
        for expert in experts:
            rows = [
                (sequence.get(expert) or {}).get("seg")
                for sequence in layer_stats
            ]
            delta_activation = paired_diff_loose(rows)
            if delta_activation is None:
                continue
            activations[expert] = delta_activation
            coverage[expert] = coverage_for(rows)
        rows = checkpoint.score_layer(
            layer, direction(layer), activations
        )
        for row in rows:
            row["coverage"] = coverage[row["key"]]
        scored.extend(rows)

    scored.sort(key=lambda row: row["q"], reverse=True)
    selection, elbow = select_elbow_targets(scored)
    report = {
        "identity": {
            "stats_sha256": file_digest(args.stats),
            "final_resid_sha256": file_digest(args.final_resid),
            "checkpoint_index_sha256": file_digest(
                args.checkpoint / "model.safetensors.index.json"
            ),
            "final_resid_manifest_sha256": final_meta[
                "manifest_sha256"
            ],
        },
        "direction_rule": {
            "layers_0_to_38": (
                "normalize(paired_diff(ffn_in)[l+1])"
            ),
            "layer_39": (
                "normalize(paired_diff(pre_final_norm_residual))"
            ),
        },
        "elbow": elbow,
        "selection": selection,
        "top_ranked": scored[:64],
    }
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        report.update(
            baseline_comparison(baseline, scored, selection)
        )
    else:
        report["counts"] = {
            "scored_experts": len(scored),
            "rescored_elbow": len(selection),
        }
        report["layer_distribution"] = {
            "rescored_elbow": layer_histogram(selection)
        }
    write_json(args.output, report)
    print(
        f"saved {args.output}: {len(scored)} experts, "
        f"selected {len(selection)}"
    )
    for row in selection:
        print(
            f"  L{row['layer']:02d}/E{row['key']:03d} "
            f"q={row['q']:.3f} "
            f"pairs={row['coverage']['complete_pairs']}"
        )


if __name__ == "__main__":
    main()
