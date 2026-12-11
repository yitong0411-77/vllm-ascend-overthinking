#!/usr/bin/env python3
"""Convert post-norm neuron comparison output to the editor input schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.comparison.read_text(encoding="utf-8"))
    experts = []
    for row in source["experts"]:
        post = row["post"]
        columns = [int(value) for value in post["selected_columns"]]
        if len(columns) != len(set(columns)) or not columns:
            raise SystemExit(
                f"invalid selected columns for L{row['layer']}/E{row['expert']}"
            )
        experts.append({
            "layer": int(row["layer"]),
            "expert": int(row["expert"]),
            "q": float(post["q"]),
            "coverage": row["coverage"],
            "selection": {
                "method": source["v2_rule"],
                "status": "selected",
                "cutoff_rank": len(columns),
                "selected_columns": columns,
                "selected_positive_share": float(
                    post["positive_share_at_proposal"]
                ),
            },
        })

    value = {
        "schema": "postnorm-neuron-selection-editor-v1",
        "source_comparison": str(args.comparison.resolve()),
        "direction_rule": source["direction_rule"],
        "experts": experts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved {args.output}: {len(experts)} experts", flush=True)


if __name__ == "__main__":
    main()
