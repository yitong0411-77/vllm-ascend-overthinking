#!/usr/bin/env python3
"""Extract only the statistics consumed by the validated alpha=5 edit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch


SCHEMA = "ascend-a2-expert-seg-v1"


def atomic_save(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--integrity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    stats = torch.load(
        args.stats, weights_only=False, mmap=True, map_location="cpu"
    )
    integrity = json.loads(args.integrity.read_text(encoding="utf-8"))
    if stats.get("schema") != SCHEMA:
        raise SystemExit(f"unexpected stats schema: {stats.get('schema')}")
    if integrity.get("method") != (
        "final_resid_bounded_log1p_frozen_columns_rank1"
    ):
        raise SystemExit("integrity manifest is not the validated final-resid edit")

    targets = {
        (int(row["layer"]), int(row["expert"]))
        for row in integrity["targets"]
    }
    n_layers = len(stats["ffn_in"][0])
    final_layer = n_layers - 1
    direction_layers = {
        layer + 1 for layer, _ in targets if layer != final_layer
    }
    if any(not 0 <= layer < n_layers for layer in direction_layers):
        raise SystemExit("direction layer is outside the model")

    zero = torch.zeros_like(stats["ffn_in"][0][0])
    ffn_in = []
    for sequence in stats["ffn_in"]:
        ffn_in.append([
            sequence[layer].clone() if layer in direction_layers else zero
            for layer in range(n_layers)
        ])

    w2 = []
    for sequence in stats["w2"]:
        compact_sequence = {}
        for layer, expert in sorted(targets):
            value = (sequence.get(layer, {}).get(expert) or {}).get("seg")
            if value is not None:
                compact_sequence.setdefault(layer, {})[expert] = {
                    "seg": value.clone()
                }
        w2.append(compact_sequence)

    compact = {
        "schema": stats["schema"],
        "n_i": stats["n_i"],
        "ffn_in": ffn_in,
        "w2": w2,
        "compact": {
            "schema": "alpha5-compact-stats-v1",
            "source": str(args.stats.resolve()),
            "integrity": str(args.integrity.resolve()),
            "n_layers": n_layers,
            "direction_layers": sorted(direction_layers),
            "targets": [
                {"layer": layer, "expert": expert}
                for layer, expert in sorted(targets)
            ],
        },
    }
    atomic_save(compact, args.output)
    print(
        f"saved {args.output}: {len(targets)} targets, "
        f"direction layers {sorted(direction_layers)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
