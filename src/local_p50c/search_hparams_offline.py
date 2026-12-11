#!/usr/bin/env python3
"""Search multi-window overthinking edits without materializing checkpoints."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

import p50c_apply as p50c


WIDTHS = (16, 24, 36, 48, 64, 96, 128)
TS_WIDTHS = (16, 24, 36, 48, 64)
FAMILIES = ("terminal", "event", "matched_position")
MIN_PAIRS = (2, 3, 4)
TOPS = (1, 2, 4)
COLS = (16, 32, 64, 128)
ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def window_id(family, width):
    return f"{family}-{width:03d}"


def pair_rows(stats, window, layer, expert):
    rows = []
    for pair in range(4):
        valid = stats["w2"][2 * pair][window].get(layer, {}).get(expert)
        repeat = stats["w2"][2 * pair + 1][window].get(layer, {}).get(expert)
        rows.append((valid, repeat))
    return rows


def pair_differences(rows):
    return [
        None if valid is None or repeat is None else repeat - valid
        for valid, repeat in rows
    ]


def mean_present(rows):
    present = [row for row in rows if row is not None]
    return torch.stack(present).mean(0) if present else None


def residual_differences(stats, window, layer, layers):
    source = "ffn_out" if layer + 1 == layers else "ffn_in"
    source_layer = layer if source == "ffn_out" else layer + 1
    values = stats[source]
    return torch.stack(
        [
            values[2 * pair + 1][window][source_layer]
            - values[2 * pair][window][source_layer]
            for pair in range(4)
        ]
    ).float()


def normalized_projection(pair_residuals, pair_projections, counts=None):
    if counts is None:
        counts = torch.ones(4)
    total = counts.sum()
    direction = counts.float() @ pair_residuals / total
    norm = direction.norm()
    if not torch.isfinite(norm) or norm <= 0:
        return None, None
    projection = counts.float() @ pair_projections / total / norm
    return projection, float(norm)


def closed_form_q(cross, residuals, counts):
    counts = counts.float()
    total = counts.sum(dim=-1)
    direction = counts @ residuals / total.unsqueeze(-1)
    norm = direction.norm(dim=-1)
    numerator = torch.einsum("...i,ij,...j->...", counts, cross, counts)
    q = numerator / total.square() / norm
    q[~torch.isfinite(q)] = float("-inf")
    return q


def median(values):
    values = sorted(values)
    if not values:
        return 0.0
    middle = len(values) // 2
    if len(values) % 2:
        return float(values[middle])
    return float((values[middle - 1] + values[middle]) / 2)


def jaccard(left, right):
    union = set(left) | set(right)
    return len(set(left) & set(right)) / len(union) if union else 1.0


def pareto_front(rows):
    """Return non-dominated rows for reduction/stability vs drift/change."""
    result = []
    for row in rows:
        dominated = False
        for other in rows:
            if other is row:
                continue
            no_worse = (
                other["repeat_reduction_fraction"]
                >= row["repeat_reduction_fraction"]
                and other["valid_drift"] <= row["valid_drift"]
                and other["relative_weight_change"]
                <= row["relative_weight_change"]
                and other["stability_jaccard"]
                >= row["stability_jaccard"]
            )
            strictly_better = (
                other["repeat_reduction_fraction"]
                > row["repeat_reduction_fraction"]
                or other["valid_drift"] < row["valid_drift"]
                or other["relative_weight_change"]
                < row["relative_weight_change"]
                or other["stability_jaccard"]
                > row["stability_jaccard"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            result.append(row)
    return result


def weight_name(layer, expert):
    return f"layers.{layer}.ffn.experts.{expert}.w2.weight"


def target_id(layer, expert):
    return f"L{layer:02d}-E{expert:03d}"


def load_weight(src, weight_map, layer, expert):
    name = weight_name(layer, expert)
    shard = weight_map.get(name)
    if shard is None:
        return None
    with safe_open(str(src / shard), framework="pt") as handle:
        return handle.get_tensor(name).float()


def target_universe(stats):
    windows = [window_id(family, width) for family in FAMILIES for width in WIDTHS]
    universe = set()
    for window in windows:
        for sequence in stats["w2"]:
            for layer, experts in sequence[window].items():
                universe.update((layer, expert) for expert in experts)
    useful = set()
    for layer, expert in universe:
        if any(
            sum(row is not None for row in pair_differences(
                pair_rows(stats, window, layer, expert)
            )) >= 2
            for window in windows
        ):
            useful.add((layer, expert))
    return sorted(useful)


def build_features(stats, src, work, threads):
    torch.set_num_threads(threads)
    layers = len(stats["ffn_in"][0]["terminal-016"])
    windows = [window_id(family, width) for family in FAMILIES for width in WIDTHS]
    residuals = {
        (window, layer): residual_differences(stats, window, layer, layers)
        for window in windows
        for layer in range(layers)
    }
    weight_map = json.loads(
        (src / "model.safetensors.index.json").read_text()
    )["weight_map"]
    features = {window: {} for window in windows}
    universe = target_universe(stats)
    by_shard = defaultdict(list)
    for layer, expert in universe:
        shard = weight_map.get(weight_name(layer, expert))
        if shard is not None:
            by_shard[shard].append((layer, expert))
    total = sum(len(values) for values in by_shard.values())
    progress = []
    index = 0
    for shard, targets in sorted(by_shard.items()):
        with safe_open(str(src / shard), framework="pt") as handle:
            for layer, expert in targets:
                index += 1
                weight = handle.get_tensor(weight_name(layer, expert)).float()
                active_windows = []
                matrices = []
                activations = {}
                for window in windows:
                    rows = pair_rows(stats, window, layer, expert)
                    diffs = pair_differences(rows)
                    coverage = sum(row is not None for row in diffs)
                    if coverage < 2:
                        continue
                    active_windows.append(window)
                    matrices.append(residuals[window, layer])
                    activations[window] = (rows, diffs, coverage)
                if not active_windows:
                    continue
                stacked = torch.cat(matrices)
                projected = stacked @ weight
                weight_norm = float(weight.norm())
                for offset, window in enumerate(active_windows):
                    pair_projection = projected[offset * 4:(offset + 1) * 4]
                    pair_residual = residuals[window, layer]
                    rows, diffs, coverage = activations[window]
                    projection, direction_norm = normalized_projection(
                        pair_residual, pair_projection
                    )
                    da = mean_present(diffs)
                    if projection is None or da is None:
                        continue
                    q = float(projection @ da)
                    valid_mean = mean_present(
                        [valid for valid, repeat in rows
                         if valid is not None and repeat is not None]
                    )
                    record = {
                        "layer": layer,
                        "expert": expert,
                        "id": target_id(layer, expert),
                        "name": weight_name(layer, expert),
                        "coverage": coverage,
                        "q": q,
                        "p": projection,
                        "da": da.float(),
                        "valid": valid_mean.float(),
                        "weight_norm": weight_norm,
                        "direction_norm": direction_norm,
                    }
                    if coverage == 4:
                        activation_pairs = torch.stack(diffs).float()
                        record["cross"] = pair_projection @ activation_pairs.T
                        record["residuals"] = pair_residual
                    features[window][(layer, expert)] = record
                del weight, projected, stacked
                if index % 50 == 0 or index == total:
                    progress.append({"done": index, "total": total})
                    print(f"features {index}/{total}", flush=True)
    (work / "feature-progress.json").write_text(
        json.dumps(progress, indent=2) + "\n"
    )
    return features


def stability_by_window(features):
    generator = torch.Generator().manual_seed(20261208)
    draws = torch.multinomial(
        torch.ones(4), 4 * 1000, replacement=True, generator=generator
    ).view(1000, 4)
    bootstrap_counts = torch.stack(
        [(draws == pair).sum(1) for pair in range(4)], dim=1
    ).float()
    loo_counts = torch.ones(4, 4) - torch.eye(4)
    stability = {}
    for window, mapping in features.items():
        official = [record for record in mapping.values() if record["coverage"] == 4]
        if not official:
            stability[window] = {"targets": {}, "jaccard": 0.0}
            continue
        loo_scores = torch.stack(
            [
                closed_form_q(record["cross"], record["residuals"], loo_counts)
                for record in official
            ]
        )
        boot_scores = torch.stack(
            [
                closed_form_q(
                    record["cross"], record["residuals"], bootstrap_counts
                )
                for record in official
            ]
        )
        loo_top = []
        for fold in range(4):
            order = torch.topk(
                loo_scores[:, fold], min(10, len(official))
            ).indices.tolist()
            loo_top.append({official[i]["id"] for i in order})
        pairwise = [
            jaccard(loo_top[left], loo_top[right])
            for left, right in itertools.combinations(range(4), 2)
        ]
        top1 = boot_scores.argmax(0)
        top2 = torch.topk(boot_scores, min(2, len(official)), dim=0).indices
        target_stats = {}
        for index, record in enumerate(official):
            target_stats[record["id"]] = {
                "loo_q": [float(value) for value in loo_scores[index]],
                "loo_positive_all": bool((loo_scores[index] > 0).all()),
                "loo_top10_count": sum(
                    record["id"] in top for top in loo_top
                ),
                "bootstrap_q_positive_fraction": float(
                    (boot_scores[index] > 0).float().mean()
                ),
                "bootstrap_top1_frequency": float((top1 == index).float().mean()),
                "bootstrap_top2_frequency": float(
                    (top2 == index).any(0).float().mean()
                ),
            }
        stability[window] = {
            "targets": target_stats,
            "jaccard": median(pairwise),
            "loo_top10": [sorted(values) for values in loo_top],
        }
        print(f"stability {window}: {len(official)} official targets", flush=True)
    return stability


def config_metrics(
    family,
    tu,
    ts,
    min_pairs,
    top,
    cols,
    alpha,
    features,
    stability,
):
    tu_window = window_id(family, tu)
    ts_window = window_id(family, ts)
    candidates = []
    for key, feature in features[tu_window].items():
        ts_feature = features[ts_window].get(key)
        if (
            feature["coverage"] >= min_pairs
            and ts_feature is not None
            and ts_feature["coverage"] >= min_pairs
        ):
            candidates.append(feature)
    candidates.sort(key=lambda row: row["q"], reverse=True)
    selected = candidates[:top]
    if len(selected) < top:
        return None
    base_q = sum(record["q"] for record in selected)
    if not math.isfinite(base_q) or base_q <= 0:
        return None
    reduction = 0.0
    valid_drift = 0.0
    edit_norm_sq = 0.0
    weight_norm_sq = 0.0
    target_rows = []
    stable = min_pairs == 4
    for record in selected:
        ts_record = features[ts_window][(record["layer"], record["expert"])]
        score = ts_record["da"] * record["p"]
        indices = torch.topk(score, min(cols, score.numel())).indices
        contribution = float(record["p"][indices] @ record["da"][indices])
        target_reduction = alpha * contribution
        target_valid_drift = abs(
            alpha * float(record["p"][indices] @ record["valid"][indices])
        )
        target_edit_norm = alpha * float(record["p"][indices].norm())
        reduction += target_reduction
        valid_drift += target_valid_drift
        edit_norm_sq += target_edit_norm**2
        weight_norm_sq += record["weight_norm"]**2
        stable_row = stability[tu_window]["targets"].get(record["id"], {})
        target_stable = (
            min_pairs == 4
            and stable_row.get("loo_positive_all", False)
            and stable_row.get("loo_top10_count", 0) >= 3
        )
        stable &= target_stable
        target_rows.append(
            {
                "layer": record["layer"],
                "expert": record["expert"],
                "name": record["name"],
                "q": record["q"],
                "tu_pairs": record["coverage"],
                "ts_pairs": ts_record["coverage"],
                "columns": indices.tolist(),
                "target_reduction": target_reduction,
                "valid_drift": target_valid_drift,
                "relative_weight_change": (
                    target_edit_norm / record["weight_norm"]
                ),
                "stability": stable_row,
            }
        )
    event_window = window_id("event", tu)
    event_signal = sum(
        features[event_window].get(
            (record["layer"], record["expert"]), {"q": 0.0}
        )["q"]
        for record in selected
    )
    return {
        "window_family": family,
        "tu": tu,
        "ts": ts,
        "min_pairs": min_pairs,
        "top": top,
        "cols": cols,
        "alpha": alpha,
        "targets": target_rows,
        "q_before": base_q,
        "q_after": base_q - reduction,
        "repeat_reduction": reduction,
        "repeat_reduction_fraction": reduction / base_q,
        "valid_drift": valid_drift,
        "relative_weight_change": (
            math.sqrt(edit_norm_sq) / math.sqrt(weight_norm_sq)
        ),
        "stable": stable,
        "stability_jaccard": stability[tu_window]["jaccard"],
        "event_signal": event_signal,
        "event_signal_positive": event_signal > 0,
    }


def quant_weight(ckpt, weight_map, layer, expert):
    base = p50c.target_base(layer, expert)
    name = f"{base}.weight"
    shard = weight_map[name]
    with safe_open(str(ckpt / shard), framework="pt") as handle:
        tensors = {name: handle.get_tensor(name)}
        scale_name = f"{base}.scale"
        if scale_name in weight_map:
            if weight_map[scale_name] != shard:
                raise ValueError(f"{base}: weight and scale use different shards")
            tensors[scale_name] = handle.get_tensor(scale_name)
    return tensors, base


def simulate_quantized(row, stats, features, ckpt, weight_map):
    total_before = 0.0
    total_after = 0.0
    quant_error_sq = 0.0
    changed_blocks = 0
    changed_elements = 0
    family, tu, ts = row["window_family"], row["tu"], row["ts"]
    tu_window, ts_window = window_id(family, tu), window_id(family, ts)
    details = []
    for target in row["targets"]:
        key = (target["layer"], target["expert"])
        feature = features[tu_window][key]
        ts_feature = features[ts_window][key]
        tensors, base = quant_weight(ckpt, weight_map, *key)
        weight, kind = p50c.read_w2(tensors, base)
        projection = (
            residual_differences(
                stats, tu_window, target["layer"], len(stats["ffn_in"][0][tu_window])
            ).mean(0)
        )
        projection = projection / projection.norm()
        before = float((projection @ weight) @ feature["da"])
        edited, columns = p50c.compute_edit(
            weight,
            projection,
            ts_feature["da"],
            row["cols"],
            row["alpha"],
        )
        mask = torch.zeros(weight.shape[1], dtype=torch.bool)
        mask[columns] = True
        p50c.write_w2(tensors, base, kind, edited, mask)
        decoded, _ = p50c.read_w2(tensors, base)
        after = float((projection @ decoded) @ feature["da"])
        total_before += before
        total_after += after
        quant_error_sq += float((decoded - edited).square().sum())
        block_mask = mask.view(-1, p50c.FP4_BLOCK).any(-1)
        changed_blocks += int(block_mask.sum()) * weight.shape[0]
        changed_elements += int(mask.sum()) * weight.shape[0]
        details.append(
            {
                "id": target_id(*key),
                "kind": kind,
                "q_before": before,
                "q_after": after,
                "columns": columns.tolist(),
            }
        )
        del weight, edited, decoded, tensors
    return {
        "q_before": total_before,
        "q_after": total_after,
        "repeat_reduction": total_before - total_after,
        "repeat_reduction_fraction": (
            (total_before - total_after) / total_before
            if total_before
            else None
        ),
        "quantization_error_l2": math.sqrt(quant_error_sq),
        "changed_blocks": changed_blocks,
        "changed_elements": changed_elements,
        "targets": details,
    }


def compact(row):
    return {
        key: value
        for key, value in row.items()
        if key not in {"_feature_cache"}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    stats = torch.load(args.stats, weights_only=True, map_location="cpu", mmap=True)
    if stats.get("schema_version") != 2 or len(stats["n_i"]) != 8:
        raise ValueError("offline search requires a complete schema-v2 8-sequence capture")
    input_hashes = {
        "stats_sha256": p50c.file_digest(args.stats),
        "checkpoint_index_sha256": p50c.file_digest(
            args.ckpt / "model.safetensors.index.json"
        ),
        "source_index_sha256": p50c.file_digest(
            args.src / "model.safetensors.index.json"
        ),
    }

    features = build_features(stats, args.src, args.work, args.threads)
    stability = stability_by_window(features)
    serializable_stability = {
        window: value for window, value in stability.items()
    }
    (args.work / "stability.json").write_text(
        json.dumps(serializable_stability, indent=2) + "\n"
    )

    rows = []
    grid_path = args.work / "grid.jsonl"
    with grid_path.open("w") as output:
        for family in FAMILIES:
            for tu in WIDTHS:
                for ts in TS_WIDTHS:
                    if ts > tu:
                        continue
                    for min_pairs, top, cols, alpha in itertools.product(
                        MIN_PAIRS, TOPS, COLS, ALPHAS
                    ):
                        row = config_metrics(
                            family,
                            tu,
                            ts,
                            min_pairs,
                            top,
                            cols,
                            alpha,
                            features,
                            stability,
                        )
                        if row is None:
                            continue
                        rows.append(row)
                        output.write(json.dumps(compact(row)) + "\n")
    eligible = [
        row
        for row in rows
        if row["min_pairs"] == 4
        and row["stable"]
        and row["stability_jaccard"] >= 0.5
        and (row["window_family"] != "terminal" or row["event_signal_positive"])
    ]
    front = pareto_front(eligible)
    front.sort(
        key=lambda row: (
            -row["repeat_reduction_fraction"],
            row["valid_drift"],
            row["relative_weight_change"],
            -row["stability_jaccard"],
        )
    )
    simulation_rows = front[:10]
    weight_map = json.loads(
        (args.ckpt / "model.safetensors.index.json").read_text()
    )["weight_map"]
    for row in simulation_rows:
        row["input_hashes"] = input_hashes
        row["quantized_simulation"] = simulate_quantized(
            row, stats, features, args.ckpt, weight_map
        )

    conservative_pool = [
        row
        for row in front
        if row["alpha"] <= 1.0 and row["repeat_reduction_fraction"] >= 0.5
    ]
    conservative = min(
        conservative_pool,
        key=lambda row: (
            row["valid_drift"],
            row["relative_weight_change"],
            -row["stability_jaccard"],
        ),
        default=None,
    )
    strong_pool = (
        [
            row
            for row in front
            if row["alpha"] <= 2.0
            and conservative is not None
            and row is not conservative
            and row["valid_drift"] <= 2 * conservative["valid_drift"]
        ]
        if conservative is not None
        else []
    )
    strong = max(
        strong_pool,
        key=lambda row: (
            row["repeat_reduction_fraction"],
            -row["valid_drift"],
            -row["relative_weight_change"],
        ),
        default=None,
    )
    for name, row in (("conservative", conservative), ("strong", strong)):
        if row is not None:
            row["input_hashes"] = input_hashes
        if row is not None and "quantized_simulation" not in row:
            row["quantized_simulation"] = simulate_quantized(
                row, stats, features, args.ckpt, weight_map
            )
        (args.work / f"candidate-{name}.json").write_text(
            json.dumps(compact(row), indent=2) + "\n"
            if row is not None
            else "null\n"
        )
    summary = {
        "grid_rows": len(rows),
        "eligible_rows": len(eligible),
        "pareto_rows": len(front),
        "quantized_simulations": len(simulation_rows),
        "candidate_conservative": None if conservative is None else compact(conservative),
        "candidate_strong": None if strong is None else compact(strong),
    }
    (args.work / "pareto-top10.json").write_text(
        json.dumps([compact(row) for row in simulation_rows], indent=2) + "\n"
    )
    (args.work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
