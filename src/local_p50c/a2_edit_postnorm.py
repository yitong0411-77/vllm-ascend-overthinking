#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-final-RMSNorm alpha sweep and byte-preserving weight editor.

输入(均来自 20261209-remote-a2-ascend/formal):
  * probe_stats.pt              schema=ascend-a2-expert-seg-v1 的 8 序列采集;
  * score-elbow.json            拐点选出的 (layer, expert) 目标与 q/coverage;
  * neuron-elbow-diagnostics.json  每目标冻结的神经元列(双口径选出)。

与 ascend_a2_score.py 的公式严格对齐:
  delta_in  = mean_pairs(repeat - valid) of ffn_in  (terminal-36 残差均值)
  delta_out = 同理于 ffn_out
  u_L       = normalize(delta_out[L] if 末层 else delta_in[L+1])
  da_e      = paired_diff_loose(seg 均值)
  q         = (u @ W2) @ da_e
  s_j       = da_j * (u @ W2)_j
  编辑       W <- W - alpha * u c^T, c 仅在冻结列上取 (u@W) 的投影

写回复用 p50c_apply 的 MXFP4/FP8 编解码:未命中编辑列的量化块逐字节保留,
命中块尺度取 max(原尺度, 新 amax 所需尺度)。

子命令:
  sweep  不落地 checkpoint,对 alpha 网格做离线量化仿真并给拐点推荐;
  edit   按指定 alpha 产出可直接起服的 HF 布局新权重目录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p50c_apply as p50c  # noqa: E402

A2_SCHEMA = "ascend-a2-expert-seg-v1"


# =========================================================================
# 配对数学(与 ascend_a2_score.py 行为逐字节一致)
# =========================================================================
def paired_diff(x: torch.Tensor) -> torch.Tensor:
    return (x[1::2] - x[0::2]).mean(0)


def paired_diff_loose(rows):
    """远端 A2 缺失侧补齐口径,保持原行为。"""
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


def side_mean(rows, offset):
    present = [rows[i] for i in range(offset, len(rows), 2)
               if rows[i] is not None]
    return torch.stack(present).mean(0) if present else None


def file_digest(path):
    handle = open(path, "rb")
    value = hashlib.sha256()
    with handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


# =========================================================================
# 输入装载与校验
# =========================================================================
def load_inputs(stats_path: Path, score_path: Path, neuron_path: Path,
                final_path: Path, min_pairs: int):
    stats = torch.load(stats_path, weights_only=False, mmap=True,
                       map_location="cpu")
    if stats.get("schema") != A2_SCHEMA:
        raise SystemExit(f"stats schema 不是 {A2_SCHEMA}: {stats.get('schema')}")
    if len(stats["n_i"]) != 8:
        raise SystemExit("A2 编辑需要 8 条序列(4 对 valid/repeat)")
    score = json.loads(score_path.read_text(encoding="utf-8"))
    diagnostics = json.loads(neuron_path.read_text(encoding="utf-8"))
    diag_map = {
        (row["layer"], row["expert"]): row for row in diagnostics["experts"]
    }
    targets = []
    for row in score["selection"]:
        layer, expert = row["layer"], row["key"]
        complete = row["coverage"]["complete_pairs"]
        if complete < min_pairs:
            continue
        diag = diag_map.get((layer, expert))
        if diag is None:
            raise SystemExit(f"L{layer}/E{expert} 缺少 neuron 诊断")
        columns = sorted(int(c) for c in diag["selection"]["selected_columns"])
        targets.append({
            "layer": layer,
            "expert": expert,
            "name": row["name"],
            "q_score": float(row["q"]),
            "coverage": row["coverage"],
            "columns": columns,
            "columns_sha256": hashlib.sha256(
                torch.tensor(columns, dtype=torch.int32).numpy().tobytes()
            ).hexdigest(),
        })
    if not targets:
        raise SystemExit("门禁后无可用目标")
    identity = {
        "schema": A2_SCHEMA,
        "stats_sha256": file_digest(stats_path),
        "score_sha256": file_digest(score_path),
        "neuron_sha256": file_digest(neuron_path),
        "final_resid_sha256": file_digest(final_path),
        "min_pairs": min_pairs,
        "n_targets": len(targets),
        "n_columns": sum(len(t["columns"]) for t in targets),
    }
    return stats, targets, identity


def residual_deltas(stats, final_path: Path):
    n_layers = len(stats["ffn_in"][0])
    ffn_in = torch.stack([
        torch.stack([seq[layer] for layer in range(n_layers)])
        for seq in stats["ffn_in"]
    ]).float()
    final = torch.load(final_path, weights_only=False, map_location="cpu")
    if (
        final.get("schema") != "ascend-final-resid-v2"
        or final.get("capture_position") != "after_final_rmsnorm"
        or final.get("normalization") != "final_rmsnorm_output"
    ):
        raise SystemExit(
            "需要 after_final_rmsnorm 的 ascend-final-resid-v2 输入"
        )
    delta_final = paired_diff(torch.stack(final["final_resid"]).float())
    return n_layers, paired_diff(ffn_in), delta_final


def direction_u(n_layers, delta_in, delta_final, layer):
    vec = delta_final if layer == n_layers - 1 else delta_in[layer + 1]
    norm = vec.norm()
    if not torch.isfinite(norm) or norm == 0:
        raise SystemExit(f"L{layer} 方向向量退化 norm={norm}")
    return (vec / norm).float()


def seg_rows(stats, layer, expert):
    return [
        (seq.get(layer, {}).get(expert) or {}).get("seg")
        for seq in stats["w2"]
    ]


def load_w2(ckpt: Path, weight_map, layer, expert):
    base = p50c.target_base(layer, expert)
    shard = weight_map[f"{base}.weight"]
    if weight_map.get(f"{base}.scale") not in (None, shard):
        raise SystemExit(f"{base} weight/scale 跨 shard,未预期的布局")
    with safe_open(str(ckpt / shard), framework="pt") as handle:
        tensors = {
            f"{base}.weight": handle.get_tensor(f"{base}.weight"),
        }
        if f"{base}.scale" in weight_map:
            tensors[f"{base}.scale"] = handle.get_tensor(f"{base}.scale")
    w, kind = p50c.read_w2(tensors, base)
    return w, kind, shard


# =========================================================================
# sweep:全 alpha 网格的离线量化仿真
# =========================================================================
def cmd_sweep(args):
    stats, targets, identity = load_inputs(
        args.stats, args.score, args.neurons, args.final_resid,
        args.min_pairs)
    n_layers, delta_in, delta_final = residual_deltas(
        stats, args.final_resid)
    ckpt = args.ckpt
    weight_map = json.loads(
        (ckpt / "model.safetensors.index.json").read_text()
    )["weight_map"]
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    per_target = []
    # 缓存每个目标的解码权重与公共向量,alpha 只影响秩一剂量
    for target in targets:
        layer, expert = target["layer"], target["expert"]
        w, kind, shard = load_w2(ckpt, weight_map, layer, expert)
        u = direction_u(n_layers, delta_in, delta_final, layer)
        rows = seg_rows(stats, layer, expert)
        da = paired_diff_loose(rows)
        a_valid = side_mean(rows, 0)
        if da is None or da.numel() != w.shape[1]:
            raise SystemExit(f"L{layer}/E{expert} da 维度异常")
        if u.numel() != w.shape[0]:
            raise SystemExit(f"L{layer}/E{expert} u 维 {u.numel()} != {w.shape[0]}")
        cols = torch.tensor(target["columns"], dtype=torch.long)
        proj = u @ w
        s_j = da * proj
        nonpositive = int((s_j[cols] <= 0).sum())
        q_before = float(proj @ da)
        c_vec = torch.zeros_like(proj)
        c_vec[cols] = proj[cols]
        dense_contribution = float(c_vec @ da)
        valid_drift_per_alpha = float(c_vec @ a_valid) if a_valid is not None else None
        weight_norm = float(w.norm())
        edit_norm = float(c_vec.norm())  # ||u c^T||_F = ||c|| (u 为单位向量)
        block_cols = torch.unique(cols // p50c.FP4_BLOCK).numel()
        row = {
            "target": f"L{layer:02d}/E{expert:03d}",
            "layer": layer, "expert": expert, "kind": kind, "shard": shard,
            "q_score_frozen": target["q_score"],
            "coverage": target["coverage"],
            "n_columns": int(cols.numel()),
            "n_column_blocks": int(block_cols),
            "selected_nonpositive_sj": nonpositive,
            "q_before_quantized": q_before,
            "dense_contribution": dense_contribution,
            "valid_projection_per_alpha": valid_drift_per_alpha,
            "weight_norm": weight_norm,
            "unit_edit_norm": edit_norm,
            "relative_unit_edit_norm": edit_norm / weight_norm,
            "alphas": {},
        }
        # 原始量化字节,用于块级字节对比
        base = p50c.target_base(layer, expert)
        ref_tensors = {}
        with safe_open(str(ckpt / shard), framework="pt") as handle:
            ref_tensors[f"{base}.weight"] = handle.get_tensor(f"{base}.weight")
            if f"{base}.scale" in weight_map:
                ref_tensors[f"{base}.scale"] = handle.get_tensor(f"{base}.scale")
        for alpha in alphas:
            w_edit = w - alpha * torch.outer(u, c_vec)
            col_mask = torch.zeros(w.shape[1], dtype=torch.bool)
            col_mask[cols] = True
            work_tensors = {k: v.clone() for k, v in ref_tensors.items()}
            p50c.write_w2(work_tensors, base, kind, w_edit, col_mask)
            w_q, _ = p50c.read_w2(work_tensors, base)
            q_after = float((u @ w_q) @ da)
            drift_valid = (
                abs(alpha * float(c_vec @ a_valid))
                if a_valid is not None else None
            )
            if kind == "w4a4_fp4":
                block = p50c.FP4_BLOCK
                changed_weight = int((
                    work_tensors[f"{base}.weight"].view(torch.uint8)
                    != ref_tensors[f"{base}.weight"].view(torch.uint8)
                ).any(-1).sum())
                changed_scale = int((
                    work_tensors[f"{base}.scale"].view(torch.uint8)
                    != ref_tensors[f"{base}.scale"].view(torch.uint8)
                ).sum())
                total_blocks = w.shape[0] * (w.shape[1] // block)
            else:
                changed_weight = changed_scale = None
                total_blocks = None
            row["alphas"][f"{alpha:g}"] = {
                "alpha": alpha,
                "q_after_quantized": q_after,
                "q_reduction": q_before - q_after,
                "q_reduction_fraction": (
                    (q_before - q_after) / q_before if q_before else None
                ),
                "dense_q_after": q_before - alpha * dense_contribution,
                "valid_drift_abs": drift_valid,
                "relative_weight_change": alpha * edit_norm / weight_norm,
                "quantization_error_l2": float((w_q - w_edit).norm()),
                "changed_weight_blocks": changed_weight,
                "changed_scale_blocks": changed_scale,
                "total_fp4_blocks": total_blocks,
            }
            del w_edit, work_tensors, w_q
        per_target.append(row)
        del w
        print(f"sweep {row['target']} q={q_before:.3f} cols={cols.numel()}",
              flush=True)

    # 汇总
    summary = []
    max_reduction = max(
        sum(r["alphas"][f"{a:g}"]["q_reduction"] for r in per_target)
        for a in alphas
    )
    for alpha in alphas:
        key = f"{alpha:g}"
        qb = sum(r["q_before_quantized"] for r in per_target)
        qa = sum(r["alphas"][key]["q_after_quantized"] for r in per_target)
        drift = sum(
            r["alphas"][key]["valid_drift_abs"] or 0.0 for r in per_target
        )
        edit_sq = sum(
            (alpha * r["unit_edit_norm"]) ** 2 for r in per_target
        )
        weight_sq = sum(r["weight_norm"] ** 2 for r in per_target)
        changed_blocks = sum(
            r["alphas"][key]["changed_weight_blocks"] or 0 for r in per_target
        )
        total_blocks = sum(
            r["alphas"][key]["total_fp4_blocks"] or 0 for r in per_target
        )
        quant_err = math.sqrt(sum(
            r["alphas"][key]["quantization_error_l2"] ** 2 for r in per_target
        ))
        reduction = qb - qa
        summary.append({
            "alpha": alpha,
            "q_before_total": qb,
            "q_after_total": qa,
            "q_reduction_total": reduction,
            "q_reduction_fraction": reduction / qb if qb else None,
            "fraction_of_max_reduction": (
                reduction / max_reduction if max_reduction else None
            ),
            "valid_drift_total_abs": drift,
            "reduction_over_drift": (
                reduction / drift if drift else None
            ),
            "relative_weight_change_rms": math.sqrt(edit_sq / weight_sq),
            "changed_fp4_blocks": changed_blocks,
            "total_fp4_blocks": total_blocks,
            "changed_block_fraction": (
                changed_blocks / total_blocks if total_blocks else None
            ),
            "quantization_error_l2_sum": quant_err,
        })
    # 拐点推荐:达到最大量化降幅 90% 的最小 alpha
    knee = next(
        (row["alpha"] for row in summary
         if row["fraction_of_max_reduction"] >= 0.9),
        summary[-1]["alpha"],
    )
    recommendation = {
        "rule": "smallest alpha achieving >=90% of max quantized q reduction",
        "alpha": knee,
        "note": "同时参考 valid_drift 与 relative_weight_change;线上以 A/B 实测为准",
    }
    report = {
        "identity": identity,
        "checkpoint": str(ckpt.resolve()),
        "checkpoint_index_sha256": file_digest(
            ckpt / "model.safetensors.index.json"),
        "alphas": alphas,
        "summary": summary,
        "recommendation": recommendation,
        "targets": per_target,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print("\nalpha | q降幅% | 占最大降幅 | valid漂移 | 权重变化% | 改动块%")
    for row in summary:
        print("%5g | %6.2f | %9.2f | %9.1f | %8.3f | %7.3f" % (
            row["alpha"],
            100 * (row["q_reduction_fraction"] or 0),
            100 * (row["fraction_of_max_reduction"] or 0),
            row["valid_drift_total_abs"],
            100 * row["relative_weight_change_rms"],
            100 * (row["changed_block_fraction"] or 0),
        ))
    print("推荐 alpha =", knee)


# =========================================================================
# edit:落地 HF 布局新权重目录(未改动 shard 软链,命中 shard 字节保持重写)
# =========================================================================
def cmd_edit(args):
    stats, targets, identity = load_inputs(
        args.stats, args.score, args.neurons, args.final_resid,
        args.min_pairs)
    n_layers, delta_in, delta_final = residual_deltas(
        stats, args.final_resid)
    ckpt = args.ckpt
    index_path = ckpt / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    if args.output.exists():
        raise SystemExit(f"{args.output} 已存在;请用全新目录")
    args.output.mkdir(parents=True)

    by_shard = {}
    for target in targets:
        base = p50c.target_base(target["layer"], target["expert"])
        shard = weight_map[f"{base}.weight"]
        by_shard.setdefault(shard, []).append(target)
    affected = set(by_shard)

    for name in sorted(os.listdir(ckpt)):
        src = ckpt / name
        if src.is_file() and name in affected:
            continue
        os.symlink(src.resolve(), args.output / name)

    integrity = {
        "schema_version": 2,
        "method": "post_final_rmsnorm_bounded_log1p_frozen_columns_rank1",
        "identity": identity,
        "checkpoint": str(ckpt.resolve()),
        "input_hashes": {
            "stats_sha256": identity["stats_sha256"],
            "checkpoint_index_sha256": file_digest(index_path),
        },
        "alpha": args.alpha,
        "min_pairs": args.min_pairs,
        "affected_shards": sorted(affected),
        "targets": [],
    }
    for shard, shard_targets in sorted(by_shard.items()):
        print(f"重写 {shard}:{len(shard_targets)} 个目标", flush=True)
        tensors = load_file(str(ckpt / shard))
        for target in shard_targets:
            layer, expert = target["layer"], target["expert"]
            base = p50c.target_base(layer, expert)
            w, kind = p50c.read_w2(tensors, base)
            original_weight = tensors[f"{base}.weight"].clone()
            original_scale = (
                tensors[f"{base}.scale"].clone()
                if f"{base}.scale" in tensors else None
            )
            u = direction_u(n_layers, delta_in, delta_final, layer)
            rows = seg_rows(stats, layer, expert)
            da = paired_diff_loose(rows)
            cols = torch.tensor(target["columns"], dtype=torch.long)
            proj = u @ w
            s_j = da * proj
            if int((s_j[cols] <= 0).sum()):
                raise SystemExit(
                    f"L{layer}/E{expert} 冻结列存在非正贡献,与诊断契约冲突")
            c_vec = torch.zeros_like(proj)
            c_vec[cols] = proj[cols]
            w_edit = w - args.alpha * torch.outer(u, c_vec)
            col_mask = torch.zeros(w.shape[1], dtype=torch.bool)
            col_mask[cols] = True
            q_before = float(proj @ da)
            p50c.write_w2(tensors, base, kind, w_edit, col_mask)
            w_q, _ = p50c.read_w2(tensors, base)
            q_after = float((u @ w_q) @ da)
            # 未命中块字节保持校验
            if kind == "native":
                if not torch.equal(
                    tensors[f"{base}.weight"][:, ~col_mask],
                    original_weight[:, ~col_mask],
                ):
                    raise SystemExit(f"{base}: 未命中列发生变化")
                unchanged_units = int((~col_mask).sum()) * w.shape[0]
            else:
                block = p50c.FP4_BLOCK
                if kind == "w4a4_fp4":
                    keep = (~col_mask.view(-1, block).any(-1))
                    before_blocks = original_weight.reshape(
                        w.shape[0], -1, block // 2)
                    after_blocks = tensors[f"{base}.weight"].reshape(
                        w.shape[0], -1, block // 2)
                    keep = keep.unsqueeze(0).expand(w.shape[0], -1)
                    if not torch.equal(after_blocks[keep],
                                       before_blocks[keep]):
                        raise SystemExit(f"{base}: 未命中 FP4 权重块变化")
                    if not torch.equal(
                        tensors[f"{base}.scale"].view(torch.uint8)[keep],
                        original_scale.view(torch.uint8)[keep],
                    ):
                        raise SystemExit(f"{base}: 未命中 FP4 尺度块变化")
                    unchanged_units = int(keep.sum())
                else:
                    keep = (~col_mask.view(-1, block).any(-1))
                    before_w = original_weight.view(
                        w.shape[0] // block, block, -1, block
                    ).permute(0, 2, 1, 3)
                    after_w = tensors[f"{base}.weight"].view(
                        w.shape[0] // block, block, -1, block
                    ).permute(0, 2, 1, 3)
                    keep = keep.unsqueeze(0).expand(
                        w.shape[0] // block, -1)
                    if not torch.equal(after_w[keep], before_w[keep]):
                        raise SystemExit(f"{base}: 未命中 FP8 权重块变化")
                    if not torch.equal(
                        tensors[f"{base}.scale"].view(torch.uint8)[keep],
                        original_scale.view(torch.uint8)[keep],
                    ):
                        raise SystemExit(f"{base}: 未命中 FP8 尺度块变化")
                    unchanged_units = int(keep.sum())
            integrity["targets"].append({
                "layer": layer,
                "expert": expert,
                "name": f"layers.{layer}.ffn.experts.{expert}.w2.weight",
                "coverage": target["coverage"],
                "q_before_quantized": q_before,
                "q_after_quantized": q_after,
                "q_reduction_quantized": q_before - q_after,
                "columns": target["columns"],
                "columns_sha256": target["columns_sha256"],
                "n_columns": int(cols.numel()),
                "unchanged_units_verified": unchanged_units,
                "quantization_error_l2": float((w_q - w_edit).norm()),
                "kind": kind,
            })
            print("  L%d E%d: q %.3f -> %.3f, %d 列, 字节保持校验通过"
                  % (layer, expert, q_before, q_after, cols.numel()), flush=True)
            del w, w_edit, w_q, original_weight, original_scale
        save_file(tensors, str(args.output / shard))
        del tensors
    integrity["output_affected_shard_sha256"] = {
        shard: file_digest(args.output / shard)
        for shard in sorted(affected)
    }
    (args.output / "edit_integrity.json").write_text(
        json.dumps(integrity, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print("完成 ->", args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sweep = sub.add_parser("sweep")
    sweep.add_argument("--stats", type=Path, required=True)
    sweep.add_argument("--score", type=Path, required=True)
    sweep.add_argument("--neurons", type=Path, required=True)
    sweep.add_argument("--final-resid", type=Path, required=True)
    sweep.add_argument("--ckpt", type=Path, required=True)
    sweep.add_argument("--min-pairs", type=int, default=3)
    sweep.add_argument("--alphas", default="2,3,4,5,6,7")
    sweep.add_argument("--output", type=Path, required=True)
    sweep.set_defaults(func=cmd_sweep)

    edit = sub.add_parser("edit")
    edit.add_argument("--stats", type=Path, required=True)
    edit.add_argument("--score", type=Path, required=True)
    edit.add_argument("--neurons", type=Path, required=True)
    edit.add_argument("--final-resid", type=Path, required=True)
    edit.add_argument("--ckpt", type=Path, required=True)
    edit.add_argument("--min-pairs", type=int, default=3)
    edit.add_argument("--alpha", type=float, required=True)
    edit.add_argument("--output", type=Path, required=True)
    edit.set_defaults(func=cmd_edit)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
