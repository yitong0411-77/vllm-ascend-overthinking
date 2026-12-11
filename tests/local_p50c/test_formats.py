#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p50c 工具自测(CPU,无需模型/权重)。

覆盖:
  * MXFP4 编解码(原生 1017 约定:低 nibble 先行、E8M0、ceil(amax/6));
  * FP8 E4M3 + 32×32 E8M0 块编解码;
  * 秩一编辑数学;
  * native / w4a4 两种假 checkpoint 的 edit 端到端(含未改动张量字节保持)。

运行: python tests/test_formats.py
"""

import importlib.util
import json
import os
import sys
import tempfile
import types

import torch
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.abspath(
    os.path.join(HERE, "..", "..", "src", "local_p50c", "p50c_apply.py")
)

spec = importlib.util.spec_from_file_location("p50c", TOOL)
p50c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p50c)


def test_fp4_nibble_order():
    packed = torch.tensor([[0x21]], dtype=torch.int8)  # low=1(0.5), high=2(1.0)
    scale = torch.tensor([[127]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w = p50c.mxfp4_decode(packed, scale)
    assert w.shape == (1, 2)
    assert w[0, 0].item() == 0.5 and w[0, 1].item() == 1.0


def test_fp4_scale_convention():
    w = torch.tensor([[6.0] + [0.0] * 31 + [12.0] + [0.0] * 31])
    _, scale = p50c.mxfp4_encode(w)
    raw = scale.view(torch.uint8).tolist()[0]
    assert raw == [127, 128], raw


def test_fp4_roundtrip():
    torch.manual_seed(0)
    n, k = 64, 128
    codes = torch.randint(0, 16, (n, k // 2), dtype=torch.int64)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).to(torch.int8)
    # 任取 E8M0 尺度:解码后的值仍应被重新编码精确表达
    scale_bytes = torch.randint(110, 131, (n, k // 32), dtype=torch.int64)
    scale = scale_bytes.to(torch.uint8).view(torch.float8_e8m0fnu)
    w = p50c.mxfp4_decode(packed, scale)

    p2, s2 = p50c.mxfp4_encode(w)
    w2 = p50c.mxfp4_decode(p2, s2)
    assert torch.equal(w, w2)

    # 重新编码是幂等的(尺度已是最小幂次)
    p3, s3 = p50c.mxfp4_encode(w2)
    assert torch.equal(p2, p3)
    assert torch.equal(s2.view(torch.uint8), s3.view(torch.uint8))


def test_fp8_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(64, 64) * 0.02
    w8, s8 = p50c.fp8_block_encode(w)
    assert w8.dtype == torch.float8_e4m3fn
    assert s8.dtype == torch.float8_e8m0fnu
    assert w8.shape == w.shape and s8.shape == (2, 2)

    w2 = p50c.fp8_block_decode(w8, s8)
    # 32×32 块内 amax 映射到 448,单元素误差不超过一个 E4M3 量化步长量级
    assert (w2 - w).abs().max() < 0.05

    # 已知块尺度:块内 amax=448 时 exp=0
    with torch.no_grad():
        w8b, s8b = p50c.fp8_block_encode(torch.full((32, 32), 448.0))
    assert s8b.view(torch.uint8).item() == 127


def test_edit_math():
    torch.manual_seed(0)
    w = torch.randn(32, 64)
    u = torch.nn.functional.normalize(torch.randn(32), dim=0)
    da = torch.randn(64)
    w2, cols = p50c.compute_edit(w, u, da, cols=4, alpha=6.0)

    diff = w2 - w
    changed = (diff.abs().sum(0) > 0).nonzero().flatten().tolist()
    assert set(changed) <= set(cols.tolist())
    assert len(changed) == len(cols)

    # 每一列的改动都平行于 u
    for c in cols.tolist():
        v = diff[:, c]
        assert torch.allclose(v, v[0] / u[0] * u, atol=1e-6)


def _fake_ckpt(root, fmt):
    """构造只含一个专家 w2 的最小 HF checkpoint。"""
    n_out, n_in = 64, 128
    torch.manual_seed(42)
    w = torch.randn(n_out, n_in) * 0.02
    tensors = {"model.embed.weight": torch.randn(8, 8).bfloat16()}
    if fmt == "native":
        tensors["layers.0.ffn.experts.0.w2.weight"] = w.bfloat16()
    else:
        packed, scale = p50c.mxfp4_encode(w)
        tensors["layers.0.ffn.experts.0.w2.weight"] = packed
        tensors["layers.0.ffn.experts.0.w2.scale"] = scale

    ckpt = os.path.join(root, "ckpt")
    os.makedirs(ckpt)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(ckpt, shard))
    weight_map = {k: shard for k in tensors}
    json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map},
              open(os.path.join(ckpt, "model.safetensors.index.json"), "w"))
    json.dump({"model_type": "deepseek_v41"}, open(
        os.path.join(ckpt, "config.json"), "w"))
    return ckpt, w


def _fake_work(root, n_out, n_in):
    """两条序列(一对探针)的最小统计量。"""
    torch.manual_seed(7)
    vec_a = torch.randn(n_out)
    vec_b = torch.randn(n_out)
    in_a = torch.randn(n_in)
    in_b = torch.randn(n_in)
    stats = {
        "n_i": [40, 40],
        "ffn_in": [{0: vec_a}, {0: vec_b}],
        "ffn_out": [{0: vec_a}, {0: vec_b}],
        "w2": [{0: {0: {"tu": in_a, "ts": in_a}}},
               {0: {0: {"tu": in_b, "ts": in_b}}}],
    }
    work = os.path.join(root, "work")
    os.makedirs(work)
    torch.save(stats, os.path.join(work, "probe_stats.pt"))
    score = {"selection": [{
        "layer": 0, "key": 0,
        "name": "layers.0.ffn.experts.0.w2.weight",
        "q": 1.0, "m": n_in}], "targets": []}
    json.dump(score, open(os.path.join(work, "score.json"), "w"))
    return work, stats


def _expected_edit(w, stats):
    u = torch.nn.functional.normalize(p50c.paired_diff(
        torch.stack([stats["ffn_out"][0][0],
                     stats["ffn_out"][1][0]])), dim=0)
    da = p50c.paired_diff(torch.stack([stats["w2"][0][0][0]["ts"],
                                       stats["w2"][1][0][0]["ts"]]))
    w_edit, _ = p50c.compute_edit(w.float(), u, da, cols=8, alpha=6.0)
    return w_edit


def _run_edit(root, fmt):
    ckpt, w = _fake_ckpt(root, fmt)
    work, stats = _fake_work(root, w.shape[0], w.shape[1])
    out = os.path.join(root, "out")
    args = types.SimpleNamespace(
        ckpt=ckpt, work=work, output=out, format="auto", link_mode="copy",
        cols=8, alpha=6.0, src=ckpt)
    p50c.phase_edit(args)

    assert os.path.exists(os.path.join(out, "config.json"))
    assert os.path.exists(os.path.join(out, "model.safetensors.index.json"))
    tensors = load_file(os.path.join(out, "model-00001-of-00001.safetensors"))
    assert torch.equal(tensors["model.embed.weight"],
                       load_file(os.path.join(
                           ckpt, "model-00001-of-00001.safetensors")
                       )["model.embed.weight"])

    new_w, kind = p50c.read_w2(tensors, "layers.0.ffn.experts.0.w2")
    base_w = w.bfloat16().float() if fmt == "native" else w.float()
    expect = _expected_edit(base_w, stats)
    if fmt == "native":
        assert kind == "native"
        assert torch.equal(new_w, expect.bfloat16().float())
    else:
        assert kind == "w4a4_fp4"
        assert (new_w - expect).abs().max() < 0.1
        assert not torch.equal(new_w, w.float())

        # 未命中编辑列的 32 元素块必须逐字节保持原样
        orig = load_file(os.path.join(
            ckpt, "model-00001-of-00001.safetensors"))
        mask = torch.zeros(w.shape[1], dtype=torch.bool)
        _, cols = p50c.compute_edit(base_w, torch.nn.functional.normalize(
            p50c.paired_diff(torch.stack([stats["ffn_out"][0][0],
                                          stats["ffn_out"][1][0]])), dim=0),
            p50c.paired_diff(torch.stack([stats["w2"][0][0][0]["ts"],
                                          stats["w2"][1][0][0]["ts"]])),
            8, 6.0)
        mask[cols] = True
        kb = w.shape[1] // 32
        keep = ~mask.view(kb, 32).any(-1).unsqueeze(0).expand(w.shape[0], kb)
        po = orig["layers.0.ffn.experts.0.w2.weight"].reshape(-1, kb, 16)
        pn = tensors["layers.0.ffn.experts.0.w2.weight"].reshape(-1, kb, 16)
        so = orig["layers.0.ffn.experts.0.w2.scale"].view(torch.uint8)
        sn = tensors["layers.0.ffn.experts.0.w2.scale"].view(torch.uint8)
        assert torch.equal(pn[keep], po[keep])
        assert torch.equal(sn[keep], so[keep])


def test_native_end_to_end():
    with tempfile.TemporaryDirectory() as root:
        _run_edit(root, "native")


def test_w4a4_end_to_end():
    with tempfile.TemporaryDirectory() as root:
        _run_edit(root, "w4a4")


def test_schema_v2_candidate_edit():
    with tempfile.TemporaryDirectory() as root:
        ckpt, w = _fake_ckpt(root, "w4a4")
        work, legacy = _fake_work(root, w.shape[0], w.shape[1])
        stats = {
            "schema_version": 2,
            "n_i": legacy["n_i"],
            "ffn_in": [
                {"event-036": row} for row in legacy["ffn_in"]
            ],
            "ffn_out": [
                {"event-036": row} for row in legacy["ffn_out"]
            ],
            "w2": [
                {
                    "event-036": {
                        layer: {
                            expert: values["tu"]
                            for expert, values in experts.items()
                        }
                        for layer, experts in sequence.items()
                    },
                    "event-024": {
                        layer: {
                            expert: values["ts"]
                            for expert, values in experts.items()
                        }
                        for layer, experts in sequence.items()
                    },
                }
                for sequence in legacy["w2"]
            ],
        }
        stats_file = os.path.join(work, "probe_stats-v2.pt")
        torch.save(stats, stats_file)
        candidate = {
            "window_family": "event",
            "tu": 36,
            "ts": 24,
            "cols": 8,
            "alpha": 1.0,
            "targets": [{
                "layer": 0,
                "expert": 0,
                "name": "layers.0.ffn.experts.0.w2.weight",
                "q": 1.0,
            }],
            "input_hashes": {
                "stats_sha256": p50c.file_digest(stats_file),
                "checkpoint_index_sha256": p50c.file_digest(os.path.join(
                    ckpt, "model.safetensors.index.json"
                )),
                "source_index_sha256": p50c.file_digest(os.path.join(
                    ckpt, "model.safetensors.index.json"
                )),
            },
        }
        candidate_file = os.path.join(work, "candidate.json")
        json.dump(candidate, open(candidate_file, "w"))
        output = os.path.join(root, "candidate-out")
        args = types.SimpleNamespace(
            ckpt=ckpt,
            work=work,
            stats=stats_file,
            candidate=candidate_file,
            output=output,
            format="auto",
            link_mode="copy",
            cols=64,
            alpha=6.0,
            src=ckpt,
        )
        p50c.phase_edit(args)
        integrity = json.load(open(os.path.join(output, "edit_integrity.json")))
        assert integrity["window_tu"] == "event-036"
        assert integrity["window_ts"] == "event-024"
        assert integrity["alpha"] == 1.0
        assert integrity["targets"][0]["unchanged_units_verified"] >= 0
        assert len(integrity["targets"][0]["columns"]) == 8


if __name__ == "__main__":
    failed = []
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[PASS] {name}")
            except Exception as err:  # noqa: BLE001
                failed.append((name, err))
                print(f"[FAIL] {name}: {err!r}")
    if failed:
        sys.exit(1)
    print("all tests passed")
