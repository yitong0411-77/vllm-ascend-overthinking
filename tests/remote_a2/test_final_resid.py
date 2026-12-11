#!/usr/bin/env python3
"""CPU contract tests for the final-residual direction re-scoring.

No NPU / vLLM needed: the worker engine is replaced by synthetic tensors and
a tiny MXFP4 checkpoint. We verify (1) terminal residual aggregation,
(2) layer-39 uses the final-residual direction, (3) ranking/sign-flip and
overlap accounting behave under a controlled direction flip.
"""

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

TOOLS = Path(__file__).resolve().parents[2] / "src" / "remote_a2"
sys.path.insert(0, str(TOOLS))

from ascend_a2_score import paired_diff, paired_diff_loose  # noqa: E402
from measure_final_resid import owner_terminal_mean  # noqa: E402
from p50c_apply import mxfp4_encode  # noqa: E402

WIDTH, INTER, N_LAYERS, N_SEQ = 16, 8, 2, 8


def make_w2(tensor):
    packed, scale = mxfp4_encode(tensor)
    return packed, scale


def build_checkpoint(root, layer, experts, weights):
    weight_map = {}
    tensors = {}
    shard = f"layer-{layer}.safetensors"
    for expert, w in weights.items():
        packed, scale = make_w2(w)
        wname = f"layers.{layer}.ffn.experts.{expert}.w2.weight"
        sname = f"layers.{layer}.ffn.experts.{expert}.w2.scale"
        tensors[wname], tensors[sname] = (
            packed.contiguous(), scale.contiguous())
        weight_map[wname] = shard
        weight_map[sname] = shard
    save_file(tensors, root / shard)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}))


def test_owner_terminal_mean():
    width, n_layers, terminal = 16, 2, 36
    rows = torch.randn(terminal, width)
    total = rows.sum(0)
    owner = {
        "rank": 0, "request": "r", "n_layers": n_layers,
        "chunks": [(0, 20), (20, terminal)],
        "stats": {("final_resid", n_layers - 1): (total, terminal)},
        "errors": [],
    }
    mean, rank = owner_terminal_mean([owner], terminal, width)
    assert rank == 0 and torch.allclose(mean, rows.mean(0), atol=1e-6)
    # count mismatch must raise
    bad = dict(owner, stats={("final_resid", n_layers - 1): (total, 30)})
    try:
        owner_terminal_mean([bad], terminal, width)
    except ValueError:
        pass
    else:
        raise AssertionError("expected count mismatch error")
    # two owners must raise
    try:
        owner_terminal_mean([owner, dict(owner, rank=1, chunks=[(0, 1)])],
                            terminal, width)
    except ValueError:
        pass
    else:
        raise AssertionError("expected multi-owner error")


def _synthetic_stats_and_final():
    torch.manual_seed(0)
    # last-layer residual direction: repeats (odd) carry a fixed +u signal.
    u_true = torch.randn(WIDTH)
    u_true /= u_true.norm()
    ffn_in = []
    final_resid = []
    w2 = [{0: {}, 1: {}} for _ in range(N_SEQ)]
    da_last = torch.randn(INTER).abs() + 0.1
    for i in range(N_SEQ):
        ffn_in.append({li: torch.randn(WIDTH) for li in range(N_LAYERS)})
        r = torch.randn(WIDTH)
        if i % 2:
            r = r + u_true * 30.0
        final_resid.append(r)
        # last layer expert 0/1 segment means, odd-even diff = da_last
        a0 = torch.randn(INTER).abs() * 0.2
        for expert in (0, 1):
            w2[i][N_LAYERS - 1][expert] = {
                "seg": a0 + (da_last if i % 2 else 0.0)}
    stats = {
        "schema": "ascend-a2-expert-seg-v1",
        "tu": 36,
        "n_i": [100 + i for i in range(N_SEQ)],
        "ffn_in": ffn_in,
        "ffn_out": [{li: torch.randn(WIDTH) for li in range(N_LAYERS)}
                    for _ in range(N_SEQ)],
        "w2": w2,
        "sequence_meta": [],
    }
    final = {
        "schema": "ascend-final-resid-v2",
        "capture_position": "after_final_rmsnorm",
        "normalization": "final_rmsnorm_output",
        "terminal_width": 36, "width": WIDTH, "n_layers": N_LAYERS,
        "final_resid": final_resid,
        "manifest_sha256": "x", "sequence_meta": [],
    }
    return stats, final, u_true, da_last


def test_rescore_uses_final_direction_and_tracks_flip():
    import rescore_final_resid as rfr

    stats, final, u_true, da_last = _synthetic_stats_and_final()
    last = N_LAYERS - 1
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        # W2 for last-layer experts: expert0 aligned with u_true (positive q),
        # expert1 anti-aligned (negative q).
        w0 = torch.outer(u_true, torch.ones(INTER)) * 0.1
        w1 = -w0
        build_checkpoint(work, last, [0, 1], {0: w0, 1: w1})
        stats_path = work / "probe_stats.pt"
        final_path = work / "final_resid.pt"
        torch.save(stats, stats_path)
        torch.save(final, final_path)
        # baseline score file claiming both experts were selected with
        # opposite-sign old q, to exercise sign-flip accounting.
        baseline = {
            "selection": [
                {"layer": last, "key": 0, "q": 5.0,
                 "coverage": {"complete_pairs": 4},
                 "name": f"layers.{last}.ffn.experts.0.w2.weight"},
                {"layer": last, "key": 1, "q": 2.0,
                 "coverage": {"complete_pairs": 4},
                 "name": f"layers.{last}.ffn.experts.1.w2.weight"},
            ],
            "targets": [],
        }
        baseline_path = work / "score-elbow.json"
        baseline_path.write_text(json.dumps(baseline))
        out = work / "rescored.json"
        sys.argv = [
            "rescore_final_resid.py", "--stats", str(stats_path),
            "--final-resid", str(final_path), "--checkpoint", str(work),
            "--baseline", str(baseline_path), "--output", str(out),
        ]
        rfr.main()
        report = json.loads(out.read_text())

    # direction sanity: paired_diff(final) must point along u_true.
    delta = paired_diff(torch.stack(final["final_resid"]))
    cos = torch.nn.functional.cosine_similarity(
        delta.unsqueeze(0), u_true.unsqueeze(0)).item()
    assert cos > 0.99, cos

    ranked = {(r["layer"], r["key"]): r["q"] for r in report["top_ranked"]}
    q0, q1 = ranked[(last, 0)], ranked[(last, 1)]
    assert q0 > 0 and q1 < 0, (q0, q1)
    # expert1 baseline q positive but rescored negative -> sign flip recorded
    flips = { (t["layer"], t["expert"]): t["sign_flipped"]
              for t in report["tracked_baseline_targets"] }
    assert flips[(last, 1)] is True and flips[(last, 0)] is False
    print("test_final_resid: ALL PASSED")


if __name__ == "__main__":
    test_owner_terminal_mean()
    test_rescore_uses_final_direction_and_tracks_flip()
