#!/usr/bin/env python3
"""CPU contract tests for the Ascend adapter to the upstream A2 scheme."""

import sys
import json
import inspect
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file


TOOLS = Path(__file__).resolve().parents[2] / "src" / "remote_a2"
sys.path.insert(0, str(TOOLS))

from ascend_a2_measure import A2_SCHEMA, build_a2_stats, summarize  # noqa: E402
from ascend_a2_score import (  # noqa: E402
    QuantizedW2,
    mxfp4_decode,
    paired_diff_loose,
    select_elbow_targets,
)
from ascend_final_resid_worker import FinalResidualCapture  # noqa: E402
from measure_final_resid import SCHEMA as FINAL_RESID_SCHEMA  # noqa: E402
from p50c_apply import select_neuron_columns  # noqa: E402
from select_final12_neurons import select_columns  # noqa: E402


def test_paired_diff_loose_matches_upstream_substitution():
    rows = [
        torch.tensor([1.0, 2.0]),
        torch.tensor([4.0, 8.0]),
        None,
        torch.tensor([10.0, 14.0]),
    ]
    # Missing valid side is replaced with the valid-side global mean [1, 2].
    expected = torch.tensor([6.0, 9.0])
    assert torch.equal(paired_diff_loose(rows), expected)


def test_mxfp4_decode_low_nibble_first_and_e8m0_scale():
    # Low nibble code 2 -> +1.0; high nibble code 11 -> -1.5.
    codes = torch.tensor([[0xB2]], dtype=torch.uint8)
    scale = torch.full((1, 1), 127, dtype=torch.uint8)
    actual = mxfp4_decode(codes, scale)
    assert torch.equal(actual, torch.tensor([[1.0, -1.5]]))


def test_quantized_checkpoint_score_path():
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory)
        weight_name = "layers.0.ffn.experts.1.w2.weight"
        scale_name = "layers.0.ffn.experts.1.w2.scale"
        tensors = {
            weight_name: torch.tensor([[0x22, 0x22], [0x44, 0x44]], dtype=torch.uint8),
            scale_name: torch.full((2, 1), 127, dtype=torch.uint8),
        }
        save_file(tensors, checkpoint / "layer.safetensors")
        (checkpoint / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        weight_name: "layer.safetensors",
                        scale_name: "layer.safetensors",
                    }
                }
            )
        )
        loader = QuantizedW2(checkpoint)
        rows = loader.score_layer(
            0,
            torch.tensor([0.25, 0.75]),
            {1: torch.tensor([1.0, 2.0, 3.0, 4.0])},
        )
        # First row is all 1.0 and second row all 2.0.
        assert rows[0]["q"] == 17.5


def _score_rows(values):
    return [
        {"q": value, "layer": 0, "key": index}
        for index, value in enumerate(values)
    ]


def test_elbow_selection_is_multiscale_and_ignores_negative_tail():
    head = [125.0 - 5.0 * index for index in range(18)]
    tail = [15.0 * (0.985**index) for index in range(1100)]
    rows = _score_rows(head + tail + [-float(index) for index in range(1, 50)])
    selected, diagnostics = select_elbow_targets(rows)
    assert 16 <= len(selected) <= 20
    assert diagnostics["status"] == "selected"
    assert diagnostics["positive_targets"] == len(head) + len(tail)
    assert diagnostics["contributing_windows"] == [128, 256, 512, 1024]


def test_elbow_selection_is_scale_invariant():
    values = [100.0 - 4.0 * index for index in range(18)]
    values += [14.0 * (0.99**index) for index in range(1100)]
    selected, diagnostics = select_elbow_targets(_score_rows(values))
    scaled, scaled_diagnostics = select_elbow_targets(
        _score_rows([value * 37.0 for value in values])
    )
    assert len(selected) == len(scaled)
    assert diagnostics["cutoff_rank"] == scaled_diagnostics["cutoff_rank"]


def test_elbow_selection_rejects_straight_line():
    selected, diagnostics = select_elbow_targets(
        _score_rows([200.0 - index for index in range(150)])
    )
    assert selected == []
    assert diagnostics["status"] == "no_significant_elbow"


def test_neuron_columns_use_elbow_and_keep_original_indices():
    values = [125.0 - 5.0 * index for index in range(18)]
    values += [15.0 * (0.985**index) for index in range(1100)]
    scores = torch.tensor(values)
    permutation = torch.randperm(len(scores), generator=torch.Generator().manual_seed(7))
    shuffled = scores[permutation]
    columns, diagnostics = select_neuron_columns(shuffled)
    assert len(columns) > 20
    assert set(columns.tolist()) == set(
        torch.topk(shuffled, len(columns)).indices.tolist()
    )
    assert diagnostics["status"] == "selected"
    assert diagnostics["method"] == "raw_elbow_gate_plus_cumulative_knee"
    assert diagnostics["selected_positive_share"] > 0.8


def test_neuron_columns_fixed_top_compatibility():
    scores = torch.tensor([1.0, 4.0, 2.0, 3.0])
    columns, diagnostics = select_neuron_columns(
        scores, method="top", fixed_cols=2
    )
    assert columns.tolist() == [1, 3]
    assert diagnostics["method"] == "fixed_top"


def test_neuron_columns_reject_curve_without_elbow():
    scores = torch.arange(200.0, 50.0, -1.0)
    try:
        select_neuron_columns(scores)
    except ValueError as error:
        assert "no significant positive elbow" in str(error)
    else:
        raise AssertionError("straight neuron curve should not select columns")


def test_v2_neuron_columns_align_and_bound_cutoff():
    values = [125.0 - 5.0 * index for index in range(18)]
    values += [15.0 * (0.985**index) for index in range(1100)]
    scores = torch.tensor(values)
    permutation = torch.randperm(
        len(scores), generator=torch.Generator().manual_seed(7)
    )
    shuffled = scores[permutation]
    columns, diagnostics = select_columns(shuffled)
    assert 64 <= len(columns) <= 128
    assert len(columns) % 16 == 0
    assert set(columns.tolist()) == set(
        torch.topk(shuffled, len(columns)).indices.tolist()
    )
    assert diagnostics["method"]["transform"] == "log1p(score)"
    assert diagnostics["method"]["min_segment"] == 8


def test_final_residual_contract_is_pre_norm_v1():
    source = inspect.getsource(FinalResidualCapture.install)
    assert "register_forward_pre_hook" in source
    assert "register_forward_hook" not in source
    assert FINAL_RESID_SCHEMA == "ascend-final-resid-v1"


def test_summary_and_a2_schema_conversion():
    dims = {"layers": 1, "width": 2, "intermediate": 3, "experts": 2}
    spans = {"terminal": [4, 8], "seg": [2, 8]}
    stats = {}
    for name, (start, end) in spans.items():
        count = end - start
        stats[("ffn_in", name, 0)] = (torch.ones(2) * count, count)
        stats[("ffn_out", name, 0)] = (torch.ones(2) * 2 * count, count)
        stats[("w2", 0, 1, name)] = (torch.ones(3) * 3 * count, count)
    routes = {(0, position): [1] for position in range(2, 8)}
    hits = {(0, position, 1): 1 for position in range(2, 8)}
    report = {
        "rank": 0,
        "ep_rank": 0,
        "request": "unit",
        "layers": 1,
        "errors": [],
        "chunks": [(0, 4), (4, 8)],
        "paths": ["TokenDispatcherWithAll2AllV"],
        "schemes": ["AscendW4A8MXFPDynamicFusedMoEMethod"],
        "routes": routes,
        "hits": hits,
        "spans": spans,
        "mc2_source_ranks": [],
        "stats": stats,
    }
    result = summarize([report], 8, dims, False, spans)
    seqs = [
        (
            list(range(8)),
            spans,
            {"prompt_tokens": 2, "pair_index": 0, "kind": "valid"},
        )
    ]
    converted = build_a2_stats([result], seqs, {"unit": True})
    assert converted["schema"] == A2_SCHEMA
    assert torch.equal(converted["ffn_in"][0][0], torch.ones(2))
    assert torch.equal(
        converted["w2"][0][0][1]["seg"], torch.full((3,), 3.0)
    )
    assert converted["n_prefix"] == [2]


if __name__ == "__main__":
    failed = []
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
                print(f"[PASS] {name}")
            except Exception as error:  # noqa: BLE001
                failed.append((name, error))
                print(f"[FAIL] {name}: {error!r}")
    if failed:
        raise SystemExit(1)
    print("all tests passed")
