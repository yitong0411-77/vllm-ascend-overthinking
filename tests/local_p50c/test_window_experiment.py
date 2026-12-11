#!/usr/bin/env python3
"""CPU tests for reviewed anchors and named-window aggregation."""

import os
import sys

import torch


HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, "..", "..", "src", "local_p50c"))
sys.path.insert(0, TOOLS)

from build_window_anchors import (  # noqa: E402
    char_to_token,
    locate,
    make_spans,
    merge_spans,
    validate_spans,
)
from ascend_measure import summarize  # noqa: E402
from ascend_probe_worker import output_to_input_rows  # noqa: E402
from search_hparams_offline import closed_form_q, pareto_front  # noqa: E402


def test_anchor_lookup_and_token_mapping():
    text = "alpha beta alpha"
    offsets = [(0, 5), (5, 10), (10, 16)]
    assert locate(text, "alpha", 0) == 0
    assert locate(text, "alpha", -1) == 11
    assert char_to_token(offsets, 0, len(text)) == 0
    assert char_to_token(offsets, 7, len(text)) == 1
    assert char_to_token(offsets, len(text), len(text)) == 3


def test_window_families_and_matched_position():
    valid = make_spans(
        "valid",
        prompt_tokens=10,
        suffix_tokens=200,
        anchor_tokens={
            "solution_commit": 150,
            "final_answer_start": 180,
            "sequence_end": 200,
        },
        valid_suffix_tokens=200,
        widths=(16, 24),
    )
    repeat = make_spans(
        "repeat",
        prompt_tokens=10,
        suffix_tokens=400,
        anchor_tokens={
            "solution_commit": 160,
            "reopen_start": 170,
            "final_answer_start": 390,
            "sequence_end": 400,
        },
        valid_suffix_tokens=200,
        widths=(16, 24),
    )
    assert valid["terminal-016"] == [194, 210]
    assert valid["event-024"] == [166, 190]
    assert repeat["event-016"] == [180, 196]
    assert repeat["matched_position-024"] == [186, 210]


def test_span_validation_union_and_overlap():
    spans = validate_spans({"a": [2, 6], "b": [5, 8], "c": [10, 12]}, 12)
    assert spans == {"a": (2, 6), "b": (5, 8), "c": (10, 12)}
    assert merge_spans(spans.values()) == [(2, 8), (10, 12)]


def test_alltoall_inverse_mapping():
    input_to_output = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    assert output_to_input_rows(input_to_output, 4).tolist() == [1, 3, 0, 2]


def test_offline_closed_form_and_pareto():
    residuals = torch.eye(4)
    projections = torch.eye(4)
    activations = torch.eye(4)
    cross = projections @ activations.T
    counts = torch.ones(1, 4)
    expected = (
        (residuals.mean(0) / residuals.mean(0).norm())
        @ projections.T
        @ activations.mean(0)
    )
    assert torch.allclose(closed_form_q(cross, residuals, counts)[0], expected)
    rows = [
        {
            "repeat_reduction_fraction": 0.5,
            "valid_drift": 1.0,
            "relative_weight_change": 1.0,
            "stability_jaccard": 0.5,
        },
        {
            "repeat_reduction_fraction": 0.6,
            "valid_drift": 0.9,
            "relative_weight_change": 0.9,
            "stability_jaccard": 0.6,
        },
    ]
    assert pareto_front(rows) == [rows[1]]


def test_summary_overlap_cross_chunk_and_fanout():
    dims = {"layers": 2, "width": 3, "intermediate": 4, "experts": 2}
    spans = {"left": [2, 6], "right": [5, 8]}
    stats = {}
    for window, (start, end) in spans.items():
        count = end - start
        for layer in range(2):
            stats[("ffn_in", window, layer)] = (
                torch.full((3,), float(count)),
                count,
            )
            stats[("ffn_out", window, layer)] = (
                torch.full((3,), float(count * 2)),
                count,
            )
            stats[("w2", layer, 0, window)] = (
                torch.full((4,), float(count * 3)),
                count,
            )
    routes = {
        (layer, position): [0]
        for layer in range(2)
        for position in range(2, 8)
    }
    hits = {
        (layer, position, 0): 1
        for layer in range(2)
        for position in range(2, 8)
    }
    report = {
        "rank": 0,
        "ep_rank": 0,
        "request": "unit",
        "layers": 2,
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
    assert torch.equal(result["ffn_in"]["left"][0], torch.ones(3))
    assert torch.equal(result["ffn_out"]["right"][1], torch.full((3,), 2.0))
    assert torch.equal(result["w2"]["left"][0][0], torch.full((4,), 3.0))
    assert result["evidence"]["w2_hits"]["left"][0][0] == 4
    assert result["evidence"]["w2_hits"]["right"][1][0] == 3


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
        raise SystemExit(1)
    print("all tests passed")
