#!/usr/bin/env python3
"""Re-score A2 experts using the post-residual direction for layer 39.

Directions
----------
* layers 0..38: unchanged from the shipped A2 rule
  ``u_l = normalize(paired_diff(ffn_in)[l+1])``.
* layer 39: ``u_39 = normalize(paired_diff(final_resid))`` where
  ``final_resid`` is the terminal-36 mean of the hidden state entering the
  final RMSNorm (output of block 39 after the hc_post residual merge).

Expert activation differences (``paired_diff_loose`` of segment means) and the
quantized W2 matrices are reused unchanged, so any ranking movement is
attributable solely to the layer-39 direction definition.

Outputs a full ranking, an elbow selection, and a distribution diff against
the shipped ``score-elbow.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

from ascend_a2_score import (
    A2_SCHEMA,
    QuantizedW2,
    file_digest,
    mxfp4_decode,
    paired_diff,
    paired_diff_loose,
    select_elbow_targets,
    write_json,
)

FINAL_SCHEMA = "ascend-final-resid-v2"


def load_final_directions(final_path: Path):
    data = torch.load(final_path, weights_only=False, map_location="cpu")
    if data.get("schema") != FINAL_SCHEMA:
        raise ValueError(
            f"expected {FINAL_SCHEMA}, found {data.get('schema')}")
    if len(data["final_resid"]) != 8:
        raise ValueError("final residual capture must hold 8 sequences")
    stacked = torch.stack(data["final_resid"]).float()
    return paired_diff(stacked), data


def coverage_for(rows):
    return {
        "valid_sequences": sum(row is not None for row in rows[0::2]),
        "repeat_sequences": sum(row is not None for row in rows[1::2]),
        "complete_pairs": sum(
            left is not None and right is not None
            for left, right in zip(rows[0::2], rows[1::2])
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, required=True,
                        help="shipped probe_stats.pt (seg w2 + ffn_in)")
    parser.add_argument("--final-resid", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="original quantized HF checkpoint")
    parser.add_argument("--baseline", type=Path, required=True,
                        help="shipped score-elbow.json for distribution diff")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer-limit", type=int)
    args = parser.parse_args()

    stats = torch.load(args.stats, weights_only=False, map_location="cpu",
                       mmap=True)
    if stats.get("schema") != A2_SCHEMA:
        raise ValueError(f"stats schema mismatch: {stats.get('schema')}")
    delta_final, final_meta = load_final_directions(args.final_resid)

    n_layers = len(stats["ffn_in"][0])
    limit = n_layers if args.layer_limit is None else min(
        args.layer_limit, n_layers)
    ffn_in = torch.stack([
        torch.stack([seq[layer] for layer in range(n_layers)])
        for seq in stats["ffn_in"]
    ]).float()
    delta_in = paired_diff(ffn_in)

    def direction(layer):
        if layer == n_layers - 1:
            vec = delta_final
        else:
            vec = delta_in[layer + 1]
        norm = vec.norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError(f"layer {layer}: degenerate direction")
        return vec / norm

    checkpoint = QuantizedW2(args.checkpoint)
    scored = []
    for layer in range(limit):
        u = direction(layer)
        layer_stats = [seq.get(layer, {}) for seq in stats["w2"]]
        experts = sorted({
            key for seq in layer_stats for key in seq if key != "shared"
        })
        if not experts:
            continue
        activations, covers = {}, {}
        for expert in experts:
            rows = [(seq.get(expert) or {}).get("seg")
                    for seq in layer_stats]
            da = paired_diff_loose(rows)
            if da is None:
                continue
            activations[expert] = da
            covers[expert] = coverage_for(rows)
        with safe_open(
            checkpoint.shard_for_layer(layer, sorted(activations)),
            framework="pt",
        ) as handle:
            for expert in sorted(activations):
                weight_name = QuantizedW2.name(layer, expert, "weight")
                scale_name = QuantizedW2.name(layer, expert, "scale")
                weight = mxfp4_decode(
                    handle.get_tensor(weight_name),
                    handle.get_tensor(scale_name),
                )
                da = activations[expert]
                if weight.shape != (u.numel(), da.numel()):
                    raise ValueError(
                        f"L{layer} E{expert}: W2 {tuple(weight.shape)} "
                        f"!= ({u.numel()}, {da.numel()})")
                q = float((u @ weight) @ da)
                if not math.isfinite(q):
                    raise ValueError(f"L{layer} E{expert}: non-finite q={q}")
                scored.append({
                    "layer": layer, "key": expert,
                    "name": weight_name, "q": q,
                    "m": weight.shape[1], "coverage": covers[expert],
                })
    scored.sort(key=lambda row: row["q"], reverse=True)
    selection, elbow_diag = select_elbow_targets(scored)

    baseline = json.loads(args.baseline.read_text())
    base_sel = {(t["layer"], t["key"]): t for t in baseline["selection"]}
    new_sel = {(t["layer"], t["key"]): t for t in selection}
    base_q = {
        (t["layer"], t["key"]): t["q"]
        for t in baseline.get("targets", [])
    }

    def layer_histogram(targets):
        return dict(sorted(Counter(t["layer"] for t in targets).items()))

    # Re-evaluate the shipped 18 targets under the new L39 direction.
    tracked = []
    for key, old in base_sel.items():
        new = next((row for row in scored
                    if (row["layer"], row["key"]) == key), None)
        new_q = None if new is None else new["q"]
        tracked.append({
            "layer": key[0], "expert": key[1],
            "q_baseline": old["q"],
            "q_rescored": new_q,
            "sign_flipped": (new_q is not None and new_q < 0 < old["q"]),
            "still_in_elbow": key in new_sel,
            "coverage": old["coverage"],
        })
    sign_flips = sum(t["sign_flipped"] for t in tracked)

    top_n = max(len(baseline["selection"]), len(selection))
    report = {
        "identity": {
            "stats_sha256": file_digest(args.stats),
            "final_resid_sha256": file_digest(args.final_resid),
            "checkpoint_index_sha256": file_digest(
                args.checkpoint / "model.safetensors.index.json"),
            "final_resid_manifest_sha256": final_meta["manifest_sha256"],
        },
        "direction_rule": {
            "layers_0_to_38": "normalize(paired_diff(ffn_in)[l+1])",
            "layer_39": "normalize(paired_diff(final_rmsnorm_output))",
        },
        "elbow": elbow_diag,
        "counts": {
            "scored_experts": len(scored),
            "baseline_elbow": len(baseline["selection"]),
            "rescored_elbow": len(selection),
        },
        "layer_distribution": {
            "baseline_elbow": layer_histogram(baseline["selection"]),
            "rescored_elbow": layer_histogram(selection),
            f"baseline_top{top_n}": layer_histogram(
                baseline.get("targets", [])[:top_n]),
            f"rescored_top{top_n}": layer_histogram(scored[:top_n]),
        },
        "overlap": {
            "elbow_intersection": len(base_sel.keys() & new_sel.keys()),
            "elbow_baseline_only": sorted(
                [list(k) for k in base_sel.keys() - new_sel.keys()]),
            "elbow_rescored_only": sorted(
                [list(k) for k in new_sel.keys() - base_sel.keys()]),
        },
        "baseline_targets_sign_flips": sign_flips,
        "tracked_baseline_targets": tracked,
        "selection": selection,
        "top_ranked": scored[:64],
    }
    write_json(args.output, report)

    print("=== 层级分布(拐点选择) ===")
    print("baseline :", report["layer_distribution"]["baseline_elbow"])
    print("rescored :", report["layer_distribution"]["rescored_elbow"])
    print(f"=== 拐点目标 {len(baseline['selection'])} -> {len(selection)}, "
          f"交集 {report['overlap']['elbow_intersection']} ===")
    print(f"=== 原 18 目标中 q 翻负的数量: {sign_flips} ===")
    print("=== rescored 拐点目标 ===")
    for t in selection:
        print(f"  L{t['layer']:02d}/E{t['key']:03d} q={t['q']:9.3f} "
              f"pairs={t['coverage']['complete_pairs']}")
    print("报告 ->", args.output)


if __name__ == "__main__":
    main()
