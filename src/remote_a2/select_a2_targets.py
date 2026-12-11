#!/usr/bin/env python3
"""Re-select A2 targets from an existing score file without rescoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ascend_a2_score import select_targets, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--selection",
        choices=("elbow", "top"),
        default="elbow",
    )
    parser.add_argument("--top", type=int, default=2)
    args = parser.parse_args()

    score = json.loads(args.input.read_text(encoding="utf-8"))
    targets = sorted(
        score["targets"],
        key=lambda row: float(row["q"]),
        reverse=True,
    )
    selection, diagnostics = select_targets(
        targets, args.selection, args.top
    )
    score["selection_method"] = args.selection
    score["top"] = args.top if args.selection == "top" else None
    score["selection_source"] = str(args.input.resolve())
    score["selection_diagnostics"] = diagnostics
    score["selection"] = selection
    score["targets"] = targets
    write_json(args.output, score)
    print(
        f"saved {args.output}: selected {len(selection)}/{len(targets)} targets",
        flush=True,
    )


if __name__ == "__main__":
    main()
