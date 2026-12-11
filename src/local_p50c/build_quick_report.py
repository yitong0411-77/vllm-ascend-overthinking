#!/usr/bin/env python3
"""Assemble the quick window/hyperparameter experiment report JSON."""

import argparse
import json
from pathlib import Path


def load(path, required=True):
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return None
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()

    anchors = load(root / "anchors/anchors.json")
    capture = load(root / "capture/formal/capture-evidence.json")
    offline = load(root / "offline-grid/summary.json")
    stability = load(root / "offline-grid/stability.json")
    pareto = load(root / "offline-grid/pareto-top10.json")
    split = load(root / "eval-quick/split-manifest.json")
    alpha6 = load(root / "eval-quick/alpha6-vs-baseline.json")

    candidates = {}
    for name in ("conservative", "strong"):
        manifest = load(
            root / f"offline-grid/candidate-{name}.json",
            required=False,
        )
        evaluation = load(
            root / f"eval-quick/{name}-vs-baseline.json",
            required=False,
        )
        if manifest is not None and evaluation is None:
            raise ValueError(f"{name} has a manifest but no online evaluation")
        candidates[name] = {
            "manifest": manifest,
            "evaluation": evaluation,
            "checkpoint": (
                str(root / f"candidate-{name}")
                if manifest is not None
                else None
            ),
        }

    passed = [
        name
        for name, value in candidates.items()
        if value["evaluation"] is not None
        and value["evaluation"]["gates"]["passed"]
    ]
    if not passed:
        decision = {
            "result": "no-edit",
            "selected_candidate": None,
            "reason": "No new candidate passed every locked 12-sample quick gate.",
        }
    elif len(passed) == 1:
        decision = {
            "result": "retain-candidate",
            "selected_candidate": passed[0],
            "reason": "Only one candidate passed every locked quick gate.",
        }
    else:
        selected = min(
            passed,
            key=lambda name: candidates[name]["manifest"]["valid_drift"],
        )
        decision = {
            "result": "retain-candidate",
            "selected_candidate": selected,
            "reason": "Both passed; selected the candidate with lower predicted valid drift.",
        }

    window_stability = []
    for window, value in stability.items():
        targets = value["targets"]
        window_stability.append({
            "window": window,
            "family": window.rsplit("-", 1)[0],
            "width": int(window.rsplit("-", 1)[1]),
            "official_targets": len(targets),
            "top10_jaccard": value["jaccard"],
            "max_bootstrap_top1_frequency": max(
                (
                    target["bootstrap_top1_frequency"]
                    for target in targets.values()
                ),
                default=0,
            ),
            "max_bootstrap_top2_frequency": max(
                (
                    target["bootstrap_top2_frequency"]
                    for target in targets.values()
                ),
                default=0,
            ),
        })
    window_stability.sort(key=lambda row: (row["family"], row["width"]))

    report = {
        "schema_version": 1,
        "scope": {
            "positioning": "rapid feasibility validation",
            "not_a_full_generalization_test": True,
            "new_npu_captures": 1,
            "new_checkpoints_limit": 2,
            "online_questions_per_candidate": 12,
        },
        "decision": decision,
        "anchors": {
            "pairs": len(anchors["pairs"]),
            "sequences": sum(
                len(pair["sequences"]) for pair in anchors["pairs"]
            ),
            "families": anchors["families"],
            "widths": anchors["widths"],
            "approved": anchors["approved"],
            "path": str(root / "anchors/anchors.json"),
        },
        "capture": {
            "sequences": len(capture["sequence_evidence"]),
            "all_layers": all(
                len(sequence["w2_hits"]["terminal-036"]) == 40
                for sequence in capture["sequence_evidence"]
            ),
            "dispatch_paths": sorted({
                path
                for sequence in capture["sequence_evidence"]
                for path in sequence["dispatch"]
            }),
            "legacy_terminal_compatibility": capture[
                "legacy_terminal_compatibility"
            ],
            "expert_candidates_by_minimum_pair_count": capture[
                "expert_candidates_by_minimum_pair_count"
            ],
            "stats_path": str(root / "capture/formal/probe_stats.pt"),
        },
        "offline": {
            "summary": offline,
            "window_stability": window_stability,
            "pareto_top10": pareto,
            "grid_path": str(root / "offline-grid/grid.jsonl"),
            "stability_path": str(root / "offline-grid/stability.json"),
        },
        "split": split,
        "evaluations": {
            "alpha6": alpha6,
            **candidates,
        },
        "artifacts": {
            "root": str(root),
            "raw_grid": str(root / "offline-grid/grid.jsonl"),
            "report_json": str(args.output.resolve()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temp.replace(args.output)
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
