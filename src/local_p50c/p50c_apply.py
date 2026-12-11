#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p50c OverThinking 抑制 —— DeepSeek-V4.1 原生 BF16 / W4A4 真实权重挂载工具。

算法(《OverThinking抑制算法.md》):4 对「有效/重复」前缀对齐探针做一次
teacher-forced 前向,估出残差流的重复方向 u;对打分选中的 (层,专家) w2
做超量秩一消去 W ← W − α·u·cᵀ(α=6,投影 × −5)。

写回格式(本工具只保留 DSV4.1 的两种部署权重,不含 W2A8/VQ2/v3 极低比特路径):
  * native:HF 原生 BF16 权重,w2 为 BF16 稠密张量;
  * w4a4:HF W4A4 权重,routed experts w2 为 MXFP4
    (I8 每字节两个 E2M1,低 nibble 为 K 方向偶数下标;E8M0 每 32 个
    输入元素一个尺度),shared_experts w2 为 FP8 E4M3
    (E8M0 32×32 块尺度)。

坐标系:原生/W4A4 权重不做吸收(absorbed)换基,残差流保持原始域,
因此 measure 用同一份原生 BF16(反量化)副本即可,u 可直接用于 w2 编辑。

用法:
  python tools/overthinking/p50c_apply.py measure \
      --src <原生 BF16 目录> --probes probes.json --work ./ot_work
  python tools/overthinking/p50c_apply.py score \
      --src <原生 BF16 目录> --work <已有 probe_stats.pt 的目录>
  python tools/overthinking/p50c_apply.py edit \
      --src <原生 BF16 目录> --ckpt <原生 BF16 或 W4A4 目录> --work ./ot_work \
      --output <新权重目录> [--format auto|native|w4a4]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("overthinking.p50c")

# MXFP4:每 32 个输入元素一个 E8M0 尺度,码表为 E2M1 非负半轴
FP4_BLOCK = 32
FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MAX = 6.0
# FP8:32×32 权重块共享一个 E8M0 尺度
FP8_BLOCK = 32
FP8_MAX = 448.0

DEFAULT_LOADER = "vptq.tools.deepseek_v4.loader"


# =========================================================================
# MXFP4 编解码(原生 W4A4 routed experts)
# =========================================================================
def mxfp4_decode(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MXFP4 字段 → 稠密 fp32。

    codes: I8 (N, K/2),每字节低 nibble = K 方向偶数下标;
    scale: F8_E8M0 (N, K/32),原始字节 = 指数 + 127。
    """
    if codes.dtype in (torch.int8, torch.uint8):
        u = codes.view(torch.uint8)
    else:
        raise TypeError(f"不支持的 MXFP4 存储 dtype: {codes.dtype}")
    n_out = u.shape[0]
    n_in = u.shape[1] * 2
    b = u.long()
    idx = torch.stack([b & 0xF, b >> 4], dim=-1).reshape(n_out, n_in)
    exp = scale.view(torch.uint8).long() - 127
    s = torch.exp2(exp.float()).repeat_interleave(FP4_BLOCK, dim=1)[:, :n_in]
    grid = torch.tensor(FP4_GRID)
    return torch.where((idx >> 3) == 1, -1.0, 1.0) * grid[idx & 7] * s


def mxfp4_encode(w: torch.Tensor, ref_packed: torch.Tensor | None = None,
                 ref_scale: torch.Tensor | None = None,
                 col_mask: torch.Tensor | None = None):
    """稠密 fp32 → MXFP4 字段,与 1017 原生权重编码约定一致。

    尺度:exp = ceil(log2(amax / 6)),E8M0 存 exp + 127;
    码字:最近 E2M1 网格点,负零保留为 code 8。

    ref_* / col_mask:编辑场景下按 32 元素块保留原始编码 —— 未命中
    col_mask 的块逐字节沿用原 packed/scale;命中块尺度取
    max(原尺度, 新 amax 所需尺度),避免整块无谓漂移。
    """
    x = w.detach().float().contiguous()
    n, k = x.shape
    if k % FP4_BLOCK:
        raise ValueError(f"K={k} 不是 {FP4_BLOCK} 的倍数")
    kb = k // FP4_BLOCK
    xb = x.view(n, kb, FP4_BLOCK)
    amax = xb.abs().amax(dim=-1)
    exp = torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP4_MAX))
    exp = exp.clamp(-126, 127)
    if ref_scale is not None:
        ref_exp = ref_scale.view(torch.uint8).long() - 127
        exp = torch.maximum(exp, ref_exp)
    q = xb / torch.exp2(exp).unsqueeze(-1)
    grid = torch.tensor(FP4_GRID)
    bounds = (grid[:-1] + grid[1:]) / 2
    mag = q.abs().contiguous()
    code = (torch.signbit(q).to(torch.uint8) << 3) | \
        torch.bucketize(mag, bounds).to(torch.uint8)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).reshape(n, kb, 16)
    scale_bytes = (exp + 127).to(torch.uint8)
    if ref_packed is not None and ref_scale is not None and col_mask is not None:
        keep = ~col_mask.view(kb, FP4_BLOCK).any(-1).unsqueeze(0).expand(n, kb)
        packed = torch.where(keep.unsqueeze(-1),
                             ref_packed.reshape(n, kb, 16), packed)
        scale_bytes = torch.where(keep, ref_scale.view(torch.uint8),
                                  scale_bytes)
    packed = packed.reshape(n, -1).contiguous().to(torch.int8)
    scale = scale_bytes.view(torch.float8_e8m0fnu)
    return packed, scale


# =========================================================================
# FP8 块量化编解码(shared_experts / 稠密部分)
# =========================================================================
def fp8_block_decode(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP8 E4M3 + 32×32 E8M0 块尺度 → 稠密 fp32。"""
    n, k = weight.shape
    if n % FP8_BLOCK or k % FP8_BLOCK:
        raise ValueError(f"({n}, {k}) 不是 {FP8_BLOCK} 的倍数")
    nb, kb = n // FP8_BLOCK, k // FP8_BLOCK
    x = weight.float().view(nb, FP8_BLOCK, kb, FP8_BLOCK).permute(0, 2, 1, 3)
    exp = scale.view(torch.uint8).long() - 127
    x = x * torch.exp2(exp.float()).unsqueeze(-1).unsqueeze(-1)
    return x.permute(0, 2, 1, 3).reshape(n, k)


def fp8_block_encode(w: torch.Tensor, ref_weight: torch.Tensor | None = None,
                     ref_scale: torch.Tensor | None = None,
                     col_mask: torch.Tensor | None = None):
    """稠密 fp32 → FP8 E4M3 + 32×32 E8M0 块尺度。

    ref_* / col_mask:未命中列的 32×32 块逐字节沿用原 weight/scale;
    命中块尺度取 max(原尺度, 新 amax 所需尺度)。
    """
    x = w.detach().float().contiguous()
    n, k = x.shape
    if n % FP8_BLOCK or k % FP8_BLOCK:
        raise ValueError(f"({n}, {k}) 不是 {FP8_BLOCK} 的倍数")
    nb, kb = n // FP8_BLOCK, k // FP8_BLOCK
    xb = x.view(nb, FP8_BLOCK, kb, FP8_BLOCK).permute(0, 2, 1, 3)
    amax = xb.abs().amax(dim=(2, 3), keepdim=True)
    exp = torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP8_MAX))
    exp = exp.clamp(-126, 127)
    if ref_scale is not None:
        ref_exp = (ref_scale.view(torch.uint8).long() - 127)
        exp = torch.maximum(exp, ref_exp.unsqueeze(-1).unsqueeze(-1))
    q = (xb / torch.exp2(exp)).to(torch.float8_e4m3fn)
    weight = q.permute(0, 2, 1, 3).reshape(n, k)
    scale_bytes = (exp.squeeze(-1).squeeze(-1) + 127).to(torch.uint8)
    if ref_weight is not None and ref_scale is not None and col_mask is not None:
        keep = ~col_mask.view(kb, FP8_BLOCK).any(-1).unsqueeze(0).expand(nb, kb)
        wq = weight.view(nb, FP8_BLOCK, kb, FP8_BLOCK).permute(0, 2, 1, 3)
        rq = ref_weight.view(nb, FP8_BLOCK, kb, FP8_BLOCK).permute(0, 2, 1, 3)
        wq = torch.where(keep.unsqueeze(-1).unsqueeze(-1), rq, wq)
        weight = wq.permute(0, 2, 1, 3).reshape(n, k)
        scale_bytes = torch.where(keep, ref_scale.view(torch.uint8),
                                  scale_bytes)
    return weight, scale_bytes.view(torch.float8_e8m0fnu)


def read_w2(tensors: dict, base: str):
    """按存储格式读出一个 w2 的稠密值与回写类型。"""
    wname = f"{base}.weight"
    if wname not in tensors:
        raise KeyError(f"{wname} 不存在")
    w = tensors[wname]
    if w.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return w.float(), "native"
    sname = f"{base}.scale"
    if sname not in tensors:
        raise KeyError(f"{sname} 不存在")
    if w.dtype == torch.int8:
        return mxfp4_decode(w, tensors[sname]), "w4a4_fp4"
    if w.dtype == torch.float8_e4m3fn:
        return fp8_block_decode(w, tensors[sname]), "w4a4_fp8"
    raise TypeError(f"{wname} 的 dtype {w.dtype} 不在支持范围(原生BF16/W4A4)")


def write_w2(tensors: dict, base: str, kind: str, w: torch.Tensor,
             col_mask: torch.Tensor | None = None):
    """把编辑后的稠密 w2 按原格式写回张量字典。

    col_mask 标记被编辑的输入列;量化后端对未命中的块保留原始字节。
    """
    if kind == "native":
        tensors[f"{base}.weight"] = w.to(torch.bfloat16)
    elif kind == "w4a4_fp4":
        packed, scale = mxfp4_encode(
            w, tensors.get(f"{base}.weight"),
            tensors.get(f"{base}.scale"), col_mask)
        tensors[f"{base}.weight"] = packed
        tensors[f"{base}.scale"] = scale
    elif kind == "w4a4_fp8":
        weight, scale = fp8_block_encode(
            w, tensors.get(f"{base}.weight"),
            tensors.get(f"{base}.scale"), col_mask)
        tensors[f"{base}.weight"] = weight
        tensors[f"{base}.scale"] = scale
    else:
        raise ValueError(kind)


# =========================================================================
# 编辑数学(闭式秩一消去)
# =========================================================================
def compute_edit(w: torch.Tensor, u: torch.Tensor, da_ts: torch.Tensor,
                 cols: int, alpha: float):
    """W ← W − α·u·cᵀ,u 为残差方向,c 只在神经元打分 top-k 列非零。"""
    proj = u @ w
    s_j = da_ts * proj
    col_idx = torch.topk(s_j, min(cols, s_j.numel())).indices
    c_vec = torch.zeros_like(proj)
    c_vec[col_idx] = proj[col_idx]
    return w - alpha * torch.outer(u, c_vec), col_idx


# =========================================================================
# 配对数学
# =========================================================================
def paired_diff(x, pm=None):
    d = x[1::2] - x[0::2]
    if pm is not None:
        d = d[pm]
        if d.shape[0] == 0:
            return None
    return d.mean(0)


def file_digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def stats_path(args):
    return getattr(args, "stats", None) or os.path.join(args.work, "probe_stats.pt")


def stats_ffn(stats, sequence, kind, window, layer):
    if stats.get("schema_version") == 2:
        if window is None:
            raise ValueError("schema-v2 statistics require an explicit window")
        return stats[kind][sequence][window][layer]
    return stats[kind][sequence][layer]


def stats_w2(stats, sequence, window, layer, key, legacy_name):
    if stats.get("schema_version") == 2:
        if window is None:
            raise ValueError("schema-v2 statistics require an explicit window")
        return stats["w2"][sequence][window].get(layer, {}).get(key)
    return stats["w2"][sequence].get(layer, {}).get(key, {}).get(legacy_name)


def residual_deltas(stats, window):
    n_layers = len(
        stats["ffn_in"][0][window]
        if stats.get("schema_version") == 2
        else stats["ffn_in"][0]
    )
    delta_in = torch.stack(
        [
            torch.stack(
                [
                    stats_ffn(stats, sequence, "ffn_in", window, layer)
                    for layer in range(n_layers)
                ]
            )
            for sequence in range(len(stats["n_i"]))
        ]
    )
    delta_out = torch.stack(
        [
            torch.stack(
                [
                    stats_ffn(stats, sequence, "ffn_out", window, layer)
                    for layer in range(n_layers)
                ]
            )
            for sequence in range(len(stats["n_i"]))
        ]
    )
    return n_layers, paired_diff(delta_in), paired_diff(delta_out)


def gather(rows):
    if all(r is not None for r in rows):
        return torch.stack(rows), None
    valid = torch.tensor([r is not None for r in rows])
    if len(rows) % 2:
        rows = rows[:-1]
        valid = valid[: len(rows)]
    pm = valid[0::2] & valid[1::2]
    if not pm.any():
        return None, None
    ref = next(r for r in rows if r is not None)
    x = torch.full((len(rows), ref.numel()), float("nan"))
    for i, r in enumerate(rows):
        if r is not None:
            x[i] = r
    return x, pm


# =========================================================================
# 稠密源读取
# =========================================================================
_SRC_IDX_CACHE = {}


def src_weight_map(src_dir):
    if src_dir not in _SRC_IDX_CACHE:
        _SRC_IDX_CACHE[src_dir] = json.load(open(
            os.path.join(src_dir, "model.safetensors.index.json")
        ))["weight_map"]
    return _SRC_IDX_CACHE[src_dir]


def load_dense_weight(src_dir, name):
    with safe_open(os.path.join(src_dir, src_weight_map(src_dir)[name]),
                   framework="pt") as f:
        return f.get_tensor(name).float()


# =========================================================================
# measure:teacher-forced 回放 + 尾窗统计
# =========================================================================
class ProbeCollector:
    """单序列前向:残差边界 + 每专家 w2 输入的尾窗均值。"""

    def __init__(self, model, tu, ts, n_i):
        self.tu, self.ts, self.n_i = tu, ts, n_i
        self.handles = []
        self.gate_idx = {}
        self.ffn_in, self.ffn_out, self.w2 = {}, {}, {}
        self._attach(model)

    def _attach(self, model):
        for li, layer in enumerate(model.layers):
            ffn = layer.ffn
            self.handles.append(ffn.register_forward_pre_hook(
                self._mk_in(li)))
            self.handles.append(ffn.register_forward_hook(
                self._mk_out(li)))
            self.handles.append(ffn.gate.register_forward_hook(
                self._mk_gate(li)))
            self.handles.append(ffn.shared_experts.w2
                                .register_forward_pre_hook(
                                    self._mk_w2(li, "shared")))
            for ei, ex in enumerate(ffn.experts):
                if ex is not None:
                    self.handles.append(ex.w2.register_forward_pre_hook(
                        self._mk_w2(li, ei)))

    def _tail(self, x, win):
        w = min(win, self.n_i)
        return x[self.n_i - w:].float().mean(0).cpu()

    def _mk_in(self, li):
        def hook(_m, args):
            self.ffn_in[li] = self._tail(args[0][0], self.tu)
        return hook

    def _mk_out(self, li):
        def hook(_m, _a, out):
            self.ffn_out[li] = self._tail(out[0], self.tu)
        return hook

    def _mk_gate(self, li):
        def hook(_m, _a, output):
            _w, idx = output
            self.gate_idx[li] = idx.detach()
        return hook

    def _mk_w2(self, li, key):
        def hook(_m, args):
            x = args[0]
            if key == "shared":
                pos = torch.arange(x.shape[0], device=x.device)
            else:
                idx = self.gate_idx.get(li)
                if idx is None:
                    return
                pos = (idx == key).nonzero().flatten()
                if x.shape[0] != pos.numel():
                    return
            rec = self.w2.setdefault(li, {}).setdefault(key, {})
            for nm, win in (("tu", self.tu), ("ts", self.ts)):
                m = pos >= (self.n_i - min(win, self.n_i))
                if m.any():
                    rec[nm] = x[m].float().mean(0).cpu()
        return hook


def phase_measure(args):
    if args.vptq_repo:
        sys.path.insert(0, args.vptq_repo)
    elif os.environ.get("VPTQ_REPO"):
        sys.path.insert(0, os.environ["VPTQ_REPO"])
    try:
        loader = importlib.import_module(args.loader_module)
    except ImportError as err:
        raise SystemExit(
            "无法导入流式模型 loader "
            f"'{args.loader_module}'({err})。measure 需要一个能在 CPU/NPU "
            "上按层流式前向的稠密 BF16 模型实现;请设置 --vptq-repo 或 "
            "VPTQ_REPO 指向提供该模块的仓库,或用 --loader-module 指定等价实现。"
        )

    pairs = json.load(open(args.probes, encoding="utf-8"))["pairs"]
    seqs = []
    for p in pairs:
        seqs.append(p["prefix"] + p["valid"])
        seqs.append(p["prefix"] + p["repeat"])
    os.makedirs(args.work, exist_ok=True)
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        tok = AutoTokenizer.from_pretrained(args.src)
    except Exception:
        tok = PreTrainedTokenizerFast(
            tokenizer_file=os.path.join(args.src, "tokenizer.json"))

    loader.prefetch_weights(args.src)
    model = loader.build_model(args.src, max_seq_len=args.max_seq_len,
                               device="cpu", skip_mtp=True)
    stats = {"n_i": [], "ffn_in": [], "ffn_out": [], "w2": []}
    for i, text in enumerate(seqs):
        ids = tok(text, return_tensors=None).input_ids
        n_i = len(ids)
        if n_i < max(args.tu, args.ts):
            raise SystemExit(f"探针 {i} 长度 {n_i} < 窗口")
        col = ProbeCollector(model, args.tu, args.ts, n_i)
        loader.streamed_forward(
            model, torch.tensor([ids], dtype=torch.long),
            torch.device(args.device), residency="stream", batch_size=1,
        )
        for h in col.handles:
            h.remove()
        stats["n_i"].append(n_i)
        stats["ffn_in"].append(dict(col.ffn_in))
        stats["ffn_out"].append(dict(col.ffn_out))
        stats["w2"].append(col.w2)
        del col
        logger.info("探针 %d/%d 完成(n_i=%d)", i + 1, len(seqs), n_i)
    torch.save(stats, f"{args.work}/probe_stats.pt")

    phase_score(args)


def phase_score(args):
    """Score an existing probe_stats.pt, including Ascend runtime captures."""
    stats_file = stats_path(args)
    stats = torch.load(stats_file,
                       weights_only=False, mmap=True)
    window_tu = getattr(args, "window_tu", None)
    window_ts = getattr(args, "window_ts", None)
    if stats.get("schema_version") == 2 and not (window_tu and window_ts):
        raise SystemExit("schema-v2 score 需要 --window-tu 与 --window-ts")
    n_layers, delta_in, delta_out = residual_deltas(stats, window_tu)
    wm = src_weight_map(args.src)

    scored = []
    for li in range(n_layers):
        vec = delta_out[li] if li + 1 >= n_layers else delta_in[li + 1]
        norm = vec.norm()
        if not torch.isfinite(norm) or norm == 0:
            logger.warning("L%d 方向退化(norm=%s),跳过该层", li, norm)
            continue
        u = vec / norm
        if stats.get("schema_version") == 2:
            layer_w2 = [s[window_tu].get(li, {}) for s in stats["w2"]]
        else:
            layer_w2 = [s.get(li, {}) for s in stats["w2"]]
        keys = sorted({k for d in layer_w2 for k in d},
                      key=lambda k: (isinstance(k, int), k))
        for key in keys:
            rows_tu = [
                stats_w2(stats, sequence, window_tu, li, key, "tu")
                for sequence in range(len(stats["n_i"]))
            ]
            x, pm = gather(rows_tu)
            if x is None:
                continue
            da = paired_diff(x, pm)
            if da is None:
                continue
            tu_pairs = sum(
                left is not None and right is not None
                for left, right in zip(rows_tu[::2], rows_tu[1::2])
            )
            rows_ts = [
                stats_w2(stats, sequence, window_ts, li, key, "ts")
                for sequence in range(len(stats["n_i"]))
            ]
            x_ts, pm_ts = gather(rows_ts)
            da_ts = paired_diff(x_ts, pm_ts) if x_ts is not None else None
            if da_ts is None:
                continue
            ts_pairs = sum(
                left is not None and right is not None
                for left, right in zip(rows_ts[::2], rows_ts[1::2])
            )
            if min(tu_pairs, ts_pairs) < args.min_pairs:
                continue
            wname = (f"layers.{li}.ffn.experts.{key}.w2.weight"
                     if key != "shared" else
                     f"layers.{li}.ffn.shared_experts.w2.weight")
            if wname not in wm:
                continue
            W2 = load_dense_weight(args.src, wname)
            q = float((u @ W2) @ da)
            scored.append({
                "layer": li,
                "key": key,
                "name": wname,
                "q": q,
                "m": W2.shape[1],
                "tu_pairs": tu_pairs,
                "ts_pairs": ts_pairs,
            })
            del W2
    scored.sort(key=lambda t: t["q"], reverse=True)
    sel = scored[: args.top]
    json.dump({"tu": args.tu, "ts": args.ts,
               "window_tu": window_tu, "window_ts": window_ts,
               "stats_sha256": file_digest(stats_file),
               "source_index_sha256": file_digest(os.path.join(
                   args.src, "model.safetensors.index.json")),
               "n_seq": len(stats["n_i"]),
               "min_pairs": args.min_pairs,
               "selection": sel, "targets": scored[:64]},
              open(f"{args.work}/score.json", "w"),
              ensure_ascii=False, indent=1)
    logger.info("打分:%d 个目标,保留 %d", len(scored), len(sel))
    for t in scored[:10]:
        logger.info("  q=%9.4f  L%-3d %s", t["q"], t["layer"], t["name"])


# =========================================================================
# edit:按原格式写回(native BF16 / W4A4)
# =========================================================================
def target_base(layer: int, key) -> str:
    if key == "shared":
        return f"layers.{layer}.ffn.shared_experts.w2"
    return f"layers.{layer}.ffn.experts.{key}.w2"


def detect_format(ckpt, weight_map, targets) -> str:
    """auto:看选中 w2 的存储 dtype 判断 native / w4a4。"""
    for t in targets:
        name = t["name"]
        if name not in weight_map:
            continue
        with safe_open(os.path.join(ckpt, weight_map[name]),
                       framework="pt") as f:
            dt = f.get_slice(name).get_dtype()
        if dt in ("BF16", "F16", "F32"):
            return "native"
        if dt in ("I8", "F8_E4M3"):
            return "w4a4"
    raise SystemExit("无法从选中目标判断权重格式,请显式指定 --format")


def link_or_copy(src: str, dst: str, mode: str):
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        if os.path.isdir(src):
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)
    else:
        raise ValueError(mode)


def phase_edit(args):
    candidate_path = getattr(args, "candidate", None)
    candidate = (
        json.load(open(candidate_path, encoding="utf-8"))
        if candidate_path
        else None
    )
    score = candidate or json.load(
        open(f"{args.work}/score.json", encoding="utf-8")
    )
    stats_file = stats_path(args)
    stats = torch.load(stats_file,
                       weights_only=False, mmap=True)
    sel = score["targets"] if candidate else score["selection"]
    sel = [
        {
            **target,
            "key": target.get("key", target.get("expert")),
        }
        for target in sel
    ]
    if not sel:
        raise SystemExit("score.json 无选中目标")
    if candidate:
        window_tu = f"{candidate['window_family']}-{candidate['tu']:03d}"
        window_ts = f"{candidate['window_family']}-{candidate['ts']:03d}"
        cols = candidate["cols"]
        alpha = candidate["alpha"]
    else:
        window_tu = score.get("window_tu")
        window_ts = score.get("window_ts")
        cols = args.cols
        alpha = args.alpha
    if stats.get("schema_version") == 2 and not (window_tu and window_ts):
        raise SystemExit("schema-v2 edit 缺少明确的 window ID")
    n_layers, delta_in, delta_out = residual_deltas(stats, window_tu)

    stats_sha256 = file_digest(stats_file)
    checkpoint_index = os.path.join(args.ckpt, "model.safetensors.index.json")
    checkpoint_index_sha256 = file_digest(checkpoint_index)
    if candidate:
        expected = candidate.get("input_hashes", {})
        checks = {
            "stats_sha256": stats_sha256,
            "checkpoint_index_sha256": checkpoint_index_sha256,
            "source_index_sha256": file_digest(os.path.join(
                args.src, "model.safetensors.index.json"
            )),
        }
        mismatches = {
            key: (expected.get(key), value)
            for key, value in checks.items()
            if expected.get(key) != value
        }
        if mismatches:
            raise SystemExit(f"candidate 输入 hash 不一致: {mismatches}")

    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} 已存在;请用全新目录")
    os.makedirs(args.output)

    wm = json.load(open(checkpoint_index))["weight_map"]
    fmt = args.format
    if fmt == "auto":
        fmt = detect_format(args.ckpt, wm, sel)
    logger.info("权重格式:%s", fmt)

    edit_layers = {}
    for t in sel:
        if t["name"] not in wm:
            logger.warning("跳过 %s(ckpt 中不存在)", t["name"])
            continue
        edit_layers.setdefault(t["layer"], []).append(t)
    if not edit_layers:
        raise SystemExit("选中目标均不在 ckpt 中")

    # 找出需要重写的 shard(权重与尺度字段可能在同一个文件)
    shard_targets = {}
    for li, ts in edit_layers.items():
        for t in ts:
            base = target_base(li, t["key"])
            files = {wm[f"{base}.{field}"] for field in ("weight", "scale")
                     if f"{base}.{field}" in wm}
            for f_ in files:
                shard_targets.setdefault(f_, []).append(t)

    # 未改动的 shard / sidecar 直接链接或拷贝
    affected = set(shard_targets)
    for f_ in sorted(os.listdir(args.ckpt)):
        src = os.path.join(args.ckpt, f_)
        dst = os.path.join(args.output, f_)
        if os.path.isfile(src) and f_ in affected:
            continue
        link_or_copy(src, dst, args.link_mode)

    integrity = {
        "schema_version": 2,
        "candidate": os.path.abspath(candidate_path) if candidate_path else None,
        "input_hashes": {
            "stats_sha256": stats_sha256,
            "checkpoint_index_sha256": checkpoint_index_sha256,
            "source_index_sha256": file_digest(os.path.join(
                args.src, "model.safetensors.index.json"
            )),
        },
        "window_tu": window_tu,
        "window_ts": window_ts,
        "cols": cols,
        "alpha": alpha,
        "format": fmt,
        "targets": [],
        "affected_shards": sorted(affected),
        "untouched_shards": sorted(set(wm.values()) - affected),
    }
    for f_, targets in sorted(shard_targets.items()):
        src = os.path.join(args.ckpt, f_)
        logger.info("重写 shard %s(%d 个目标)", f_, len(targets))
        tensors = load_file(src)
        for t in targets:
            li, key = t["layer"], t["key"]
            base = target_base(li, key)
            W, kind = read_w2(tensors, base)
            vec = (delta_out[li] if li + 1 >= n_layers
                   else delta_in[li + 1])
            norm = vec.norm()
            if not torch.isfinite(norm) or norm == 0:
                raise SystemExit(
                    f"L{li} {base}: 方向向量退化(norm={norm});探针对无效")
            u = (vec / norm).float()
            if u.numel() != W.shape[0]:
                raise SystemExit(
                    f"L{li} {base}: 方向维 {u.numel()} != w2 输出维 {W.shape[0]}")
            rows_tu = [
                stats_w2(stats, sequence, window_tu, li, key, "tu")
                for sequence in range(len(stats["n_i"]))
            ]
            x_tu, pm_tu = gather(rows_tu)
            da_tu = paired_diff(x_tu, pm_tu) if x_tu is not None else None
            rows_ts = [
                stats_w2(stats, sequence, window_ts, li, key, "ts")
                for sequence in range(len(stats["n_i"]))
            ]
            x, pm = gather(rows_ts)
            da_ts = paired_diff(x, pm) if x is not None else None
            if (da_tu is None or da_ts is None
                    or da_tu.numel() != W.shape[1]
                    or da_ts.numel() != W.shape[1]):
                raise SystemExit(
                    f"L{li} {base}: 缺命名窗口成对统计,不能选择编辑列")
            W_edit, selected_cols = compute_edit(W, u, da_ts, cols, alpha)
            col_mask = torch.zeros(W.shape[1], dtype=torch.bool)
            col_mask[selected_cols] = True
            original_weight = tensors[f"{base}.weight"].clone()
            original_scale = (
                tensors[f"{base}.scale"].clone()
                if f"{base}.scale" in tensors
                else None
            )
            q_before = float((u @ W) @ da_tu)
            write_w2(tensors, base, kind, W_edit, col_mask)
            W_quantized, _ = read_w2(tensors, base)
            q_after = float((u @ W_quantized) @ da_tu)
            if kind == "native":
                if not torch.equal(
                    tensors[f"{base}.weight"][:, ~col_mask],
                    original_weight[:, ~col_mask],
                ):
                    raise SystemExit(f"{base}: 未命中列发生变化")
                unchanged_units = int((~col_mask).sum()) * W.shape[0]
            else:
                block = FP4_BLOCK if kind == "w4a4_fp4" else FP8_BLOCK
                keep = ~col_mask.view(-1, block).any(-1)
                if kind == "w4a4_fp4":
                    before_blocks = original_weight.reshape(
                        W.shape[0], -1, block // 2
                    )
                    after_blocks = tensors[f"{base}.weight"].reshape(
                        W.shape[0], -1, block // 2
                    )
                    keep = keep.unsqueeze(0).expand(W.shape[0], -1)
                else:
                    before_blocks = original_weight.view(
                        W.shape[0] // block, block, -1, block
                    ).permute(0, 2, 1, 3)
                    after_blocks = tensors[f"{base}.weight"].view(
                        W.shape[0] // block, block, -1, block
                    ).permute(0, 2, 1, 3)
                    keep = keep.unsqueeze(0).expand(W.shape[0] // block, -1)
                if (not torch.equal(after_blocks[keep], before_blocks[keep])
                        or not torch.equal(
                            tensors[f"{base}.scale"].view(torch.uint8)[keep],
                            original_scale.view(torch.uint8)[keep],
                        )):
                    raise SystemExit(f"{base}: 未命中量化块未逐字节保持")
                unchanged_units = int(keep.sum())
            integrity["targets"].append({
                "layer": li,
                "key": key,
                "name": t["name"],
                "q_score": t["q"],
                "q_before_quantized": q_before,
                "q_after_quantized": q_after,
                "q_reduction_quantized": q_before - q_after,
                "columns": selected_cols.tolist(),
                "columns_sha256": hashlib.sha256(
                    selected_cols.numpy().tobytes()
                ).hexdigest(),
                "unchanged_units_verified": unchanged_units,
                "quantization_error_l2": float((W_quantized - W_edit).norm()),
                "kind": kind,
            })
            logger.info("  edit L%d %s:q=%.4f,%d 列,α=%g(%s)",
                        li, key, t["q"], len(selected_cols), alpha, kind)
            del W, W_edit, W_quantized, original_weight, original_scale
        save_file(tensors, os.path.join(args.output, f_))
        del tensors

    integrity["output_affected_shard_sha256"] = {
        shard: file_digest(os.path.join(args.output, shard))
        for shard in sorted(affected)
    }
    quantized_expected = score.get("quantized_simulation")
    if quantized_expected:
        actual_before = sum(t["q_before_quantized"] for t in integrity["targets"])
        actual_after = sum(t["q_after_quantized"] for t in integrity["targets"])
        if not (
            math.isclose(
                actual_before,
                quantized_expected["q_before"],
                rel_tol=1e-5,
                abs_tol=1e-5,
            )
            and math.isclose(
                actual_after,
                quantized_expected["q_after"],
                rel_tol=1e-5,
                abs_tol=1e-5,
            )
        ):
            raise SystemExit(
                "checkpoint 写回与离线量化仿真不一致: "
                f"{actual_before}/{actual_after} != "
                f"{quantized_expected['q_before']}/{quantized_expected['q_after']}"
            )
        integrity["offline_quantized_simulation_matches"] = True
    with open(os.path.join(args.output, "edit_integrity.json"), "w") as handle:
        json.dump(integrity, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    logger.info("完成 → %s(格式 %s;serve 用该目录重启 vLLM 即生效)",
                args.output, fmt)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("phase", choices=["measure", "score", "edit"])
    p.add_argument("--src", required=True,
                   help="原生 BF16 稠密源目录(measure 测量/打分用)")
    p.add_argument("--ckpt", help="待编辑权重目录(原生 BF16 或 W4A4)")
    p.add_argument("--probes", help="4 对探针 JSON(measure 用)")
    p.add_argument("--work", default="./ot_work")
    p.add_argument("--stats", help="显式 probe_stats.pt 路径(默认 work/probe_stats.pt)")
    p.add_argument("--candidate", help="离线搜索输出的候选 manifest(edit 用)")
    p.add_argument("--output", help="编辑后的新权重目录")
    p.add_argument("--format", choices=["auto", "native", "w4a4"],
                   default="auto")
    p.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"],
                   default="symlink",
                   help="未改动 shard/sidecar 的落盘方式(默认 symlink)")
    p.add_argument("--device", default="npu")
    p.add_argument("--vptq-repo", default=os.environ.get("VPTQ_REPO", ""),
                   help="提供流式 loader 的仓库路径(加入 sys.path)")
    p.add_argument("--loader-module", default=DEFAULT_LOADER)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--tu", type=int, default=36)
    p.add_argument("--ts", type=int, default=24)
    p.add_argument("--window-tu", help="schema-v2 残差/目标打分窗口 ID")
    p.add_argument("--window-ts", help="schema-v2 编辑列选择窗口 ID")
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--alpha", type=float, default=6.0)
    p.add_argument("--min-pairs", type=int, default=1,
                   help="score 时目标必须覆盖的有效探针对数")
    a = p.parse_args()
    if a.phase == "measure":
        if not a.probes:
            p.error("measure 需要 --probes")
        phase_measure(a)
    elif a.phase == "score":
        phase_score(a)
    else:
        if not (a.ckpt and a.output):
            p.error("edit 需要 --ckpt 与 --output")
        phase_edit(a)


if __name__ == "__main__":
    main()
