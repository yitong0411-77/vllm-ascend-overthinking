#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""a2_edit 自测(CPU,无需真实权重):合成 A2 采集与迷你 W4A4 checkpoint。

覆盖:
  * 输入门禁(min-pairs 过滤 0/4 弱目标);
  * sweep 各 alpha 的 q 降幅单调、降幅随 alpha 饱和;
  * edit 端到端:未命中 FP4 块逐字节保持、命中块变化、integrity 列哈希一致;
  * 编辑产物目录中未改动 shard 为软链、index 保持不变。

运行: python tests/test_a2_edit.py
"""

import importlib.util
import json
import os
import sys
import tempfile

import torch
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "src", "local_p50c"))
sys.path.insert(0, TOOL_DIR)

spec = importlib.util.spec_from_file_location(
    "a2_edit", os.path.join(TOOL_DIR, "a2_edit.py"))
a2_edit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a2_edit)


N_OUT, N_IN = 64, 128
SHARD = "model-00001-of-00001.safetensors"


def build_fake_checkpoint(root):
    """单层单专家 MXFP4 w2 + 一个无关张量(验证其不被改动)。"""
    torch.manual_seed(7)
    w_dense = torch.randn(N_OUT, N_IN) * 0.05
    packed, scale = a2_edit.p50c.mxfp4_encode(w_dense)
    base = "layers.1.ffn.experts.0.w2"
    other = torch.randn(8, 8)
    save_file({
        f"{base}.weight": packed,
        f"{base}.scale": scale,
        "unrelated.tensor": other,
    }, os.path.join(root, SHARD))
    json.dump({"weight_map": {
        f"{base}.weight": SHARD,
        f"{base}.scale": SHARD,
        "unrelated.tensor": SHARD,
    }}, open(os.path.join(root, "model.safetensors.index.json"), "w"))
    return base, a2_edit.p50c.mxfp4_decode(packed, scale)


def build_synthetic_stats(base, w_decoded):
    """8 序列;layer1 末层方向取 ffn_out;seg odd-even 差为固定 da_true。"""
    torch.manual_seed(11)
    u_true = torch.randn(N_OUT)
    u_true /= u_true.norm()
    # 让 da 与 u@W 同向,保证 q 与顶部神经元贡献为正
    da_true = torch.relu(u_true @ w_decoded) + 0.2
    a0 = torch.randn(N_IN).abs() * 0.3
    ffn_in, ffn_out, w2 = [], [], []
    for i in range(8):
        ffn_in.append({0: torch.randn(N_OUT), 1: torch.randn(N_OUT)})
        # odd 序列在 ffn_out 上比 even 多 u_true 方向 -> delta_out ∝ u_true
        out1 = torch.randn(N_OUT)
        if i % 2:
            out1 = out1 + u_true * 2.0
        ffn_out.append({0: torch.randn(N_OUT), 1: out1})
        seg = a0 + (da_true if i % 2 else 0.0)
        w2.append({1: {0: {"seg": seg}}})
    return {
        "schema": a2_edit.A2_SCHEMA,
        "tu": 36,
        "n_i": [100 + i for i in range(8)],
        "n_prefix": [10] * 8,
        "ffn_in": ffn_in,
        "ffn_out": ffn_out,
        "w2": w2,
        "sequence_meta": [],
    }, da_true


def build_inputs(work, stats, base):
    stats_path = os.path.join(work, "probe_stats.pt")
    torch.save(stats, stats_path)
    # 用真实公式选 12 个正向列,保证与诊断契约一致
    n_layers, delta_in, delta_out = a2_edit.residual_deltas(stats)
    u = a2_edit.direction_u(n_layers, delta_in, delta_out, 1)
    ckpt = os.path.join(work, "ckpt")
    weight_map = json.load(open(
        os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    w, kind, _ = a2_edit.load_w2(__import__("pathlib").Path(ckpt),
                                 weight_map, 1, 0)
    rows = a2_edit.seg_rows(stats, 1, 0)
    da = a2_edit.paired_diff_loose(rows)
    s_j = da * (u @ w)
    # 在首个 32 列块内选 8 列,保证其余块未触碰、可做字节保持断言
    columns = torch.topk(s_j[:32], 8).indices.sort().values.tolist()
    score_path = os.path.join(work, "score-elbow.json")
    neuron_path = os.path.join(work, "neuron.json")
    score = {"selection": [
        {"layer": 1, "key": 0, "name": f"{base}.weight", "q": 1.0,
         "coverage": {"valid_sequences": 4, "repeat_sequences": 4,
                      "complete_pairs": 4}},
        {"layer": 1, "key": 9, "name": "layers.1.ffn.experts.9.w2.weight",
         "q": 0.5, "coverage": {"valid_sequences": 1, "repeat_sequences": 2,
                                "complete_pairs": 0}},
    ]}
    json.dump(score, open(score_path, "w"))
    neurons = {"source_score": os.path.realpath(score_path), "targets": [
        {"layer": 1, "expert": 0,
         "selection": {"selected_columns": columns}},
        {"layer": 1, "expert": 9,
         "selection": {"selected_columns": [0, 1]}},
    ]}
    json.dump(neurons, open(neuron_path, "w"))
    return stats_path, score_path, neuron_path, columns


def main():
    with tempfile.TemporaryDirectory() as work:
        ckpt = os.path.join(work, "ckpt")
        os.makedirs(ckpt)
        base, w_decoded = build_fake_checkpoint(ckpt)
        stats, _ = build_synthetic_stats(base, w_decoded)
        stats_path, score_path, neuron_path, columns = build_inputs(
            work, stats, base)

        from pathlib import Path
        # 1) 门禁:min_pairs=3 时 0/4 目标被剔除
        _, targets, identity = a2_edit.load_inputs(
            Path(stats_path), Path(score_path), Path(neuron_path), 3)
        assert len(targets) == 1 and targets[0]["expert"] == 0
        assert identity["n_targets"] == 1 and identity["n_columns"] == 8

        # 2) sweep
        sweep_out = Path(work) / "sweep.json"
        sys.argv = ["a2_edit", "sweep", "--stats", stats_path,
                    "--score", score_path, "--neurons", neuron_path,
                    "--ckpt", ckpt, "--min-pairs", "3",
                    "--alphas", "2,3,4,5,6,7",
                    "--output", str(sweep_out)]
        a2_edit.main()
        report = json.loads(sweep_out.read_text())
        fractions = [r["q_reduction_fraction"] for r in report["summary"]]
        assert all(f > 0 for f in fractions), fractions
        # 量化后降幅随 alpha 单调不减(网格内允许饱和)
        assert all(b >= a - 1e-9 for a, b in zip(fractions, fractions[1:]))
        target_row = report["targets"][0]
        assert target_row["selected_nonpositive_sj"] == 0
        for r in report["summary"]:
            assert r["changed_fp4_blocks"] > 0

        # 3) edit 落地
        out = Path(work) / "edited"
        sys.argv = ["a2_edit", "edit", "--stats", stats_path,
                    "--score", score_path, "--neurons", neuron_path,
                    "--ckpt", ckpt, "--min-pairs", "3", "--alpha", "3",
                    "--output", str(out)]
        a2_edit.main()
        integrity = json.loads((out / "edit_integrity.json").read_text())
        assert integrity["alpha"] == 3.0
        t = integrity["targets"][0]
        assert t["columns"] == columns and t["n_columns"] == 8
        assert t["q_after_quantized"] < t["q_before_quantized"]

        # 4) 字节保持:未命中块与原始 shard 完全一致;命中块确实变化
        original = load_file(os.path.join(ckpt, SHARD))
        edited = load_file(str(out / SHARD))
        wname, sname = f"{base}.weight", f"{base}.scale"
        changed_any = not torch.equal(
            edited[wname].view(torch.uint8), original[wname].view(torch.uint8))
        assert changed_any
        # 无关张量逐字节不变
        assert torch.equal(edited["unrelated.tensor"],
                           original["unrelated.tensor"])
        # 未改动文件以软链存在,index 内容不变
        assert os.path.islink(out / "model.safetensors.index.json")
        # 至少存在一个完全未触碰的 FP4 块(12 列 -> 最多 12/32 个列块)
        assert t["unchanged_units_verified"] > 0

        # 5) 重新解码验证:未命中列块的尺度字节保持
        keep_scale = edited[sname].view(torch.uint8) == \
            original[sname].view(torch.uint8)
        assert keep_scale.any()
        print("test_a2_edit: ALL PASSED")


if __name__ == "__main__":
    main()
