#!/usr/bin/env python3
"""Score Ascend A2 captures against an HF MXFP4 quantized checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from safetensors import safe_open

from elbow_selection import select_elbow_cutoff


A2_SCHEMA = "ascend-a2-expert-seg-v1"
FP4_BLOCK = 32
FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def file_digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def paired_diff(x: torch.Tensor) -> torch.Tensor:
    return (x[1::2] - x[0::2]).mean(0)


def paired_diff_loose(rows):
    """Upstream A2 missing-side substitution, kept byte-for-byte in behavior."""
    n_pairs = len(rows) // 2
    valids = [rows[2 * i] for i in range(n_pairs) if rows[2 * i] is not None]
    repeats = [
        rows[2 * i + 1]
        for i in range(n_pairs)
        if rows[2 * i + 1] is not None
    ]
    if not valids or not repeats:
        return None
    valid_mean = torch.stack(valids).mean(0)
    repeat_mean = torch.stack(repeats).mean(0)
    differences = []
    for i in range(n_pairs):
        valid = rows[2 * i] if rows[2 * i] is not None else valid_mean
        repeat = rows[2 * i + 1] if rows[2 * i + 1] is not None else repeat_mean
        differences.append(repeat - valid)
    return torch.stack(differences).mean(0)


def select_elbow_targets(
    scored: list[dict],
) -> tuple[list[dict], dict]:
    """Select the high-q prefix ending at a stable multiscale elbow."""
    positive = [
        row
        for row in scored
        if math.isfinite(float(row["q"])) and float(row["q"]) > 0
    ]
    cutoff, diagnostics = select_elbow_cutoff(
        [float(row["q"]) for row in positive]
    )
    if cutoff is None:
        return [], diagnostics
    diagnostics["cutoff_q"] = diagnostics.pop("cutoff_score")
    diagnostics["next_q"] = diagnostics.pop("next_score")
    return positive[:cutoff], diagnostics


def select_targets(
    scored: list[dict],
    method: str,
    top: int,
) -> tuple[list[dict], dict]:
    if method == "top":
        return scored[:top], {
            "method": "fixed_top",
            "status": "selected",
            "cutoff_rank": min(top, len(scored)),
        }
    return select_elbow_targets(scored)


def mxfp4_decode(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode the verified DSV4.1 routed-expert MXFP4 storage format."""
    if codes.dtype not in (torch.int8, torch.uint8):
        raise TypeError(f"unsupported MXFP4 storage dtype: {codes.dtype}")
    packed = codes.view(torch.uint8)
    n_out = packed.shape[0]
    n_in = packed.shape[1] * 2
    byte = packed.long()
    indices = torch.stack((byte & 0xF, byte >> 4), dim=-1).reshape(
        n_out, n_in
    )
    exponent = scale.view(torch.uint8).long() - 127
    block_scale = torch.exp2(exponent.float()).repeat_interleave(
        FP4_BLOCK, dim=1
    )[:, :n_in]
    grid = torch.tensor(FP4_GRID)
    sign = torch.where((indices >> 3) == 1, -1.0, 1.0)
    return sign * grid[indices & 7] * block_scale


class QuantizedW2:
    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint
        self.index_path = checkpoint / "model.safetensors.index.json"
        self.weight_map = json.loads(
            self.index_path.read_text(encoding="utf-8")
        )["weight_map"]

    @staticmethod
    def name(layer: int, expert: int, field: str) -> str:
        return f"layers.{layer}.ffn.experts.{expert}.w2.{field}"

    def shard_for_layer(self, layer: int, experts: list[int]) -> Path:
        shards = {
            self.weight_map[self.name(layer, expert, "weight")]
            for expert in experts
        }
        shards.update(
            self.weight_map[self.name(layer, expert, "scale")]
            for expert in experts
        )
        if len(shards) != 1:
            raise ValueError(
                f"layer {layer}: routed W2 spans unexpected shards {shards}"
            )
        return self.checkpoint / shards.pop()

    def score_layer(
        self,
        layer: int,
        u: torch.Tensor,
        activations: dict[int, torch.Tensor],
    ) -> list[dict]:
        experts = sorted(activations)
        if not experts:
            return []
        rows = []
        with safe_open(
            self.shard_for_layer(layer, experts), framework="pt"
        ) as handle:
            for index, expert in enumerate(experts, 1):
                weight_name = self.name(layer, expert, "weight")
                scale_name = self.name(layer, expert, "scale")
                weight = mxfp4_decode(
                    handle.get_tensor(weight_name),
                    handle.get_tensor(scale_name),
                )
                da = activations[expert]
                if weight.shape != (u.numel(), da.numel()):
                    raise ValueError(
                        f"layer {layer} expert {expert}: W2 {tuple(weight.shape)} "
                        f"!= ({u.numel()}, {da.numel()})"
                    )
                q = float((u @ weight) @ da)
                if not math.isfinite(q):
                    raise ValueError(
                        f"layer {layer} expert {expert}: non-finite q={q}"
                    )
                rows.append(
                    {
                        "layer": layer,
                        "key": expert,
                        "name": weight_name,
                        "q": q,
                        "m": weight.shape[1],
                    }
                )
                del weight
                if index % 32 == 0 or index == len(experts):
                    print(
                        f"layer {layer}: scored {index}/{len(experts)} experts",
                        flush=True,
                    )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--selection",
        choices=("elbow", "top"),
        default="elbow",
        help="select a multiscale q-curve elbow, or retain fixed --top",
    )
    parser.add_argument("--top", type=int, default=2)
    parser.add_argument("--layer-limit", type=int)
    args = parser.parse_args()

    stats = torch.load(
        args.stats, weights_only=False, mmap=True, map_location="cpu"
    )
    if stats.get("schema") != A2_SCHEMA:
        raise ValueError(
            f"expected stats schema {A2_SCHEMA}, found {stats.get('schema')}"
        )
    if len(stats["n_i"]) != 8:
        raise ValueError("formal A2 scoring requires four valid/repeat pairs")

    n_layers = len(stats["ffn_in"][0])
    limit = n_layers if args.layer_limit is None else min(
        args.layer_limit, n_layers
    )
    ffn_in = torch.stack(
        [
            torch.stack([sequence[layer] for layer in range(n_layers)])
            for sequence in stats["ffn_in"]
        ]
    )
    ffn_out = torch.stack(
        [
            torch.stack([sequence[layer] for layer in range(n_layers)])
            for sequence in stats["ffn_out"]
        ]
    )
    delta_in = paired_diff(ffn_in)
    delta_out = paired_diff(ffn_out)
    checkpoint = QuantizedW2(args.checkpoint)

    identity = {
        "schema": A2_SCHEMA,
        "stats_sha256": file_digest(args.stats),
        "checkpoint_index_sha256": file_digest(checkpoint.index_path),
        "checkpoint": str(args.checkpoint.resolve()),
        "layers": limit,
        "selection_method": args.selection,
        "top": args.top if args.selection == "top" else None,
        "pairing": "paired_diff_loose",
        "granularity": "expert_seg_mean",
        "shared_expert": "excluded",
    }
    partial_path = args.output.with_suffix(args.output.suffix + ".partial")
    if partial_path.exists():
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        if partial.get("identity") != identity:
            raise ValueError("partial score identity differs; choose a new output")
        scored = partial["targets"]
        completed = set(partial["completed_layers"])
    else:
        scored, completed = [], set()

    for layer in range(limit):
        if layer in completed:
            continue
        direction = delta_out[layer] if layer + 1 >= n_layers else delta_in[
            layer + 1
        ]
        norm = direction.norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError(f"layer {layer}: degenerate residual direction")
        u = direction / norm
        layer_stats = [sequence.get(layer, {}) for sequence in stats["w2"]]
        keys = sorted(
            {
                key
                for sequence in layer_stats
                for key in sequence
                if key != "shared"
            }
        )
        activations = {}
        coverage = {}
        for expert in keys:
            rows = [
                (sequence.get(expert) or {}).get("seg")
                for sequence in layer_stats
            ]
            da = paired_diff_loose(rows)
            if da is None:
                continue
            activations[expert] = da
            coverage[expert] = {
                "valid_sequences": sum(row is not None for row in rows[0::2]),
                "repeat_sequences": sum(row is not None for row in rows[1::2]),
                "complete_pairs": sum(
                    left is not None and right is not None
                    for left, right in zip(rows[0::2], rows[1::2])
                ),
            }
        layer_rows = checkpoint.score_layer(layer, u, activations)
        for row in layer_rows:
            row["coverage"] = coverage[row["key"]]
        scored.extend(layer_rows)
        completed.add(layer)
        write_json(
            partial_path,
            {
                "identity": identity,
                "completed_layers": sorted(completed),
                "targets": scored,
            },
        )

    scored.sort(key=lambda row: row["q"], reverse=True)
    selection, selection_diagnostics = select_targets(
        scored, args.selection, args.top
    )
    output = {
        **identity,
        "n_seq": len(stats["n_i"]),
        "selection_diagnostics": selection_diagnostics,
        "selection": selection,
        "targets": scored,
    }
    write_json(args.output, output)
    partial_path.unlink(missing_ok=True)
    print(
        f"saved {args.output}: {len(scored)} targets, "
        f"selected {len(output['selection'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
