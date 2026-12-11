"""Replay A2 probe pairs on the deployed Ascend quantized model.

This is the Ascend runtime adapter for the upstream A2 measurement contract:
residual directions use the final 36 tokens, while each routed expert's W2
input is averaged over the complete generated segment after the chat prompt.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

A2_TU = 36
A2_SCHEMA = "ascend-a2-expert-seg-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def load_inputs(args, launch):
    from vllm.tokenizers.registry import get_tokenizer

    model = Path(launch["argv"][2])
    config_bytes = (model / "config.json").read_bytes()
    cfg = json.loads(config_bytes)
    cfg = cfg.get("text_config", cfg)
    tokenizer = get_tokenizer(model, tokenizer_mode="deepseek_v41", trust_remote_code=True)
    data = args.probes.read_bytes()
    pairs = json.loads(data)["pairs"]
    if len({p["prefix"] for p in pairs}) != len(pairs):
        raise ValueError("probe prefixes must be unique")
    if len(pairs) != 4:
        raise ValueError("A2 capture requires four distinct pairs")
    seqs = []
    for pair_index, pair in enumerate(pairs):
        if args.pair_index is not None and pair_index != args.pair_index:
            continue
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": pair["prefix"]}],
            add_generation_prompt=True, tokenize=True,
        )
        if not prefix or len(pair["repeat"]) < 1.3 * len(pair["valid"]):
            raise ValueError(
                f"pair {pair_index}: empty prefix or character ratio below 1.3"
            )
        for kind in ("valid", "repeat"):
            suffix = tokenizer.encode(pair[kind], add_special_tokens=False)
            ids = prefix + suffix
            if not suffix:
                raise ValueError(f"pair {pair_index} {kind}: empty suffix")
            spans = {
                "terminal": [max(0, len(ids) - A2_TU), len(ids)],
                "seg": [len(prefix), len(ids)],
            }
            if len(ids) + 1 > args.max_model_len:
                raise ValueError(
                    f"pair {pair_index} {kind}: context overflow "
                    f"({len(ids)} >= {args.max_model_len})"
                )
            seqs.append((ids, spans, {
                "pair_index": pair_index, "kind": kind,
                "prompt_tokens": len(prefix),
                "prompt_sha256": json_digest(prefix), "tokens": len(ids),
                "tokens_sha256": json_digest(ids), "archive_chars": len(pair[kind]),
                "suffix_tokens": len(suffix),
                "suffix_sha256": json_digest(suffix),
                "spans": spans,
            }))
    expected = 2 if args.pair_index is not None else 8
    if len(seqs) != expected:
        raise ValueError(f"expected {expected} sequences, found {len(seqs)}")
    if args.pair_index is not None and max(len(ids) for ids, _, _ in seqs) <= 4096:
        raise ValueError("smoke pair must exercise more than one prefill chunk")
    index = model / "model.safetensors.index.json"
    index_bytes = index.read_bytes()
    shards = sorted(set(json.loads(index_bytes)["weight_map"].values()))
    revisions = {
        pkg: subprocess.check_output(["git", "-C", f"/vllm-workspace/{pkg}", "rev-parse", "HEAD"],
                                     text=True).strip()
        for pkg in ("vllm", "vllm-ascend")
    }
    for pkg, pin in (("vllm", "5df63a7"), ("vllm-ascend", "bee8210bf")):
        if not revisions[pkg].startswith(pin):
            raise ValueError(f"{pkg}: expected {pin}, found {revisions[pkg]}")
    dimensions = {"layers": cfg["num_hidden_layers"], "width": cfg["hidden_size"],
                  "intermediate": cfg["moe_intermediate_size"], "experts": cfg["n_routed_experts"]}
    manifest = {
        "version": 2, "model": str(model), "revisions": revisions,
        "schema": A2_SCHEMA,
        "checkpoint_index_sha256": digest(index_bytes),
        "checkpoint_config_sha256": digest(config_bytes),
        "checkpoint_shards_size_and_mtime_ns": {
            name: [(model / name).stat().st_size, (model / name).stat().st_mtime_ns]
            for name in shards
        },
        "launch_sha256": json_digest(launch), "probes_sha256": digest(data),
        "tokenizer_mode": "deepseek_v41",
        "replay": "chat template prefix + separately encoded archived reasoning/newline/content",
        "statistics": {
            "residual": "terminal-36 mean",
            "w2": "per-routed-expert mean over the full generated segment",
            "pairing": "upstream paired_diff_loose during scoring",
        },
        "dimensions": dimensions,
        "tu": A2_TU,
        "max_model_len": args.max_model_len,
        "dp": args.dp, "tp": 1, "chunk_tokens": 4096,
        "request_dp_rank": 0,
        "pair_index": args.pair_index,
        "sequences": [meta for _, _, meta in seqs],
    }
    return seqs, manifest


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


async def reports(directory, phase, dp, request):
    import torch

    paths = [directory / f"{phase}-{rank:03d}.pt" for rank in range(dp)]
    deadline = time.monotonic() + 180
    while not all(path.is_file() for path in paths):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Missing {phase} reports: {[p.name for p in paths if not p.is_file()]}")
        await asyncio.sleep(0.2)
    result = [torch.load(p, weights_only=True, map_location="cpu") for p in paths]
    if any(r["rank"] != rank or r["request"] != request for rank, r in enumerate(result)):
        raise ValueError(f"inconsistent {phase} reports for {request}")
    if sorted(r["ep_rank"] for r in result) != list(range(dp)):
        raise ValueError("EP ranks are not unique across DP workers")
    return result


def summarize(reports, n, dims, ffn_only, spans):
    from collections import Counter

    import torch
    from build_window_anchors import validate_spans

    spans = validate_spans(spans, n)
    failures = {r["rank"]: r["errors"] for r in reports if r["errors"]}
    if failures:
        raise ValueError(f"worker probe errors: {failures}")
    if any(r["layers"] != dims["layers"] for r in reports):
        raise ValueError("model layer count differs from checkpoint")
    owners = [r for r in reports if r["chunks"]]
    if len(owners) != 1:
        raise ValueError("expected one prefill owner")
    owner = owners[0]
    serialized_spans = {name: list(span) for name, span in spans.items()}
    if any(r["spans"] != serialized_spans for r in reports):
        raise ValueError("worker named spans differ from the request")
    cursor = 0
    for start, end in owner["chunks"]:
        if start != cursor or not start < end <= min(n, start + 4096):
            raise ValueError("missing, replayed, or oversized prefill chunk")
        cursor = end
    if cursor != n:
        raise ValueError("incomplete prefill")
    result = {
        "n_i": n,
        "spans": serialized_spans,
        "ffn_in": {name: {} for name in spans},
        "ffn_out": {name: {} for name in spans},
        "w2": {name: {} for name in spans},
    }
    w2_hits = {}
    stats = {}
    for r in reports:
        for key, (value, count) in r["stats"].items():
            if key[0] != "w2" and r is not owner:
                raise ValueError("non-owner contributed FFN rows")
            if count <= 0 or not torch.isfinite(value).all():
                raise ValueError(f"invalid sum/count: {key}")
            old_value, old_count = stats.get(key, (0, 0))
            stats[key] = (old_value + value, old_count + count)
    for window, (start, end) in spans.items():
        for li in range(dims["layers"]):
            for kind in ("ffn_in", "ffn_out"):
                value, count = stats.pop((kind, window, li))
                if count != end - start or value.shape != (dims["width"],):
                    raise ValueError(
                        f"layer {li} {kind} {window}: unexpected rows or width"
                    )
                result[kind][window][li] = value / count
    if not ffn_only:
        if any(r["routes"] for r in reports if r is not owner):
            raise ValueError("route fanout must be reported once by source DP rank")
        source_ranks = {ep for r in reports for ep in r["mc2_source_ranks"]}
        if source_ranks - {owner["ep_rank"]}:
            raise ValueError(f"MC2 sidecar included non-owner EP ranks: {source_ranks}")
        expected_routes = Counter()
        for (layer, position), experts in owner["routes"].items():
            expected_routes.update((layer, position, expert) for expert in experts)
        actual_routes = Counter()
        for r in reports:
            actual_routes.update(r["hits"])
        if actual_routes != expected_routes:
            raise ValueError("W2 row multiset differs from source routes by layer, position and expert")
        for key, (value, count) in list(stats.items()):
            kind, li, expert, window = key
            if (kind != "w2" or not 0 <= li < dims["layers"] or not 0 <= expert < dims["experts"]
                    or window not in spans or value.shape != (dims["intermediate"],)):
                raise ValueError(f"invalid expert sum: {li}, {expert}, {window}")
            result["w2"][window].setdefault(li, {})[expert] = value / count
            layer = w2_hits.setdefault(window, {}).setdefault(li, {})
            layer[expert] = count
            stats.pop(key)
        for window, (start, end) in spans.items():
            for li in range(dims["layers"]):
                expected = sum(
                    len(owner["routes"].get((li, p), []))
                    for p in range(start, end)
                )
                if any(
                    not owner["routes"].get((li, p))
                    for p in range(start, end)
                ):
                    raise ValueError(
                        f"missing source W2 routes for layer {li} {window}"
                    )
                observed = sum(w2_hits[window].get(li, {}).values())
                if expected != observed or not observed:
                    raise ValueError(
                        f"layer {li} {window}: W2 fanout expected "
                        f"{expected}, got {observed}"
                    )
    if stats:
        raise ValueError(f"unconsumed worker statistics: {list(stats)[:5]}")
    result["evidence"] = {
        "owner": owner["rank"], "chunks": owner["chunks"],
        "ffn_per_layer": {name: end - start for name, (start, end) in spans.items()},
        "dispatch": owner["paths"], "schemes": sorted({s for r in reports for s in r["schemes"]}),
        "w2_hits": w2_hits, "spans": serialized_spans,
    }
    return result


def paired_candidates(results, window="seg"):
    from collections import Counter

    hits = Counter()
    for left, right in zip(results[::2], results[1::2]):
        left_window = left["w2"].get(window, {})
        right_window = right["w2"].get(window, {})
        for layer in left_window.keys() & right_window.keys():
            for expert in left_window[layer].keys() & right_window[layer].keys():
                hits[layer, expert] += 1
    return {str(n): sum(count >= n for count in hits.values())
            for n in range(1, len(results) // 2 + 1)}


def build_a2_stats(results, seqs, manifest):
    return {
        "schema": A2_SCHEMA,
        "tu": A2_TU,
        "n_i": [result["n_i"] for result in results],
        "n_prefix": [meta["prompt_tokens"] for _, _, meta in seqs],
        "ffn_in": [result["ffn_in"]["terminal"] for result in results],
        "ffn_out": [result["ffn_out"]["terminal"] for result in results],
        "w2": [
            {
                layer: {
                    expert: {"seg": value}
                    for expert, value in experts.items()
                }
                for layer, experts in result["w2"]["seg"].items()
            }
            for result in results
        ],
        "sequence_meta": [meta for _, _, meta in seqs],
        "manifest_sha256": json_digest(manifest),
    }


def compare_legacy(results, path, ffn_only):
    import torch

    legacy = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if len(legacy["n_i"]) < len(results):
        raise ValueError("legacy statistics contain fewer sequences")
    comparisons = 0
    max_abs = 0.0

    def check(actual, expected, label):
        nonlocal comparisons, max_abs
        if actual.shape != expected.shape:
            raise ValueError(f"legacy shape mismatch for {label}")
        delta = float((actual - expected).abs().max())
        max_abs = max(max_abs, delta)
        try:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        except AssertionError as exc:
            raise ValueError(f"legacy value mismatch for {label}: {exc}") from exc
        comparisons += 1

    for seqno, result in enumerate(results):
        if result["n_i"] != legacy["n_i"][seqno]:
            raise ValueError(f"legacy token count mismatch for sequence {seqno}")
        for kind in ("ffn_in", "ffn_out"):
            for layer, actual in result[kind]["terminal-036"].items():
                check(actual, legacy[kind][seqno][layer], f"s{seqno} {kind} L{layer}")
        if ffn_only:
            continue
        for window, old_name in (
            ("terminal-036", "tu"),
            ("terminal-024", "ts"),
        ):
            for layer, experts in result["w2"][window].items():
                for expert, actual in experts.items():
                    expected = legacy["w2"][seqno][layer][expert][old_name]
                    check(
                        actual,
                        expected,
                        f"s{seqno} {window} L{layer} E{expert}",
                    )
    return {
        "path": str(path),
        "comparisons": comparisons,
        "rtol": 1e-5,
        "atol": 1e-5,
        "max_abs": max_abs,
    }


async def run(args, launch, seqs, manifest):
    import torch
    from vllm import AsyncEngineArgs, SamplingParams, TokensPrompt
    from vllm.config.engram import EngramConfig
    from vllm.v1.engine.async_llm import AsyncLLM

    from ascend_probe_worker import atomic_save

    dims = manifest["dimensions"]
    options = launch["argv"]
    value = lambda flag: options[options.index(flag) + 1]
    args.work.mkdir(parents=True, exist_ok=True)
    manifest_path = args.work / "manifest.json"
    if manifest_path.exists():
        if json_digest(json.loads(manifest_path.read_text())) != json_digest(manifest):
            raise ValueError("existing manifest differs; choose a new --work directory")
    else:
        write_json(manifest_path, manifest)
    results = []
    engine = None

    async def replay(ids, request):
        final = None
        async for output in engine.generate(
            TokensPrompt(prompt_token_ids=ids),
            SamplingParams(max_tokens=1, temperature=0, detokenize=False),
            request_id=request,
            data_parallel_rank=manifest["request_dp_rank"],
        ):
            final = output
        if (final is None or not final.finished or len(final.outputs) != 1
                or list(final.prompt_token_ids) != ids or len(final.outputs[0].token_ids) != 1):
            raise ValueError("unexpected replay completion")
        return list(final.outputs[0].token_ids)

    try:
        for seqno, (ids, spans, meta) in enumerate(seqs):
            checkpoint = args.work / f"sequence-{seqno:02d}.pt"
            if checkpoint.exists():
                saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
                if saved["identity"] != json_digest(meta):
                    raise ValueError(f"checkpoint identity mismatch: {checkpoint}")
                results.append(saved["result"])
                continue
            if engine is None:
                engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
                    model=manifest["model"], quantization="deepseek_v4_fp8",
                    tokenizer_mode="deepseek_v41", trust_remote_code=True,
                    data_parallel_size=args.dp, data_parallel_size_local=args.dp,
                    data_parallel_address=value("--data-parallel-address"),
                    data_parallel_rpc_port=args.dp_port, tensor_parallel_size=1,
                    enable_expert_parallel=True, enforce_eager=True, enable_prefix_caching=False,
                    enable_chunked_prefill=True, max_model_len=args.max_model_len,
                    max_num_seqs=int(value("--max-num-seqs")), max_num_batched_tokens=4096,
                    block_size=int(value("--block-size")),
                    gpu_memory_utilization=float(value("--gpu-memory-utilization")),
                    engram_config=EngramConfig(**json.loads(value("--engram-config"))),
                    additional_config=json.loads(value("--additional-config")),
                    swa_bounded_replay=False, speculative_config=None,
                    worker_extension_cls="ascend_probe_worker.AscendProbeWorker",
                ))
            request = f"probe-{seqno}-{uuid.uuid4().hex}"
            baseline = None
            if args.pair_index is not None:
                baseline = await replay(ids, request + "-baseline")
                await engine.wait_for_requests_to_drain()
            stage = args.work / request
            stage.mkdir()
            await engine.collective_rpc("ascend_probe_begin", args=(
                str(stage.resolve()), request, ids, spans, False,
                dims["width"], dims["intermediate"],
            ))
            try:
                ready = await reports(stage, "ready", args.dp, request)
                if any(r["errors"] for r in ready):
                    raise ValueError(f"hook setup failed: {[(r['rank'], r['errors']) for r in ready if r['errors']]}")
                output = await replay(ids, request)
                await engine.wait_for_requests_to_drain()
            finally:
                await engine.collective_rpc("ascend_probe_end")
            if baseline is not None and output != baseline:
                raise ValueError("enabling hooks changed the sampled completion token")
            result = summarize(
                await reports(stage, "done", args.dp, request),
                len(ids),
                dims,
                False,
                spans,
            )
            if result["evidence"]["owner"] != manifest["request_dp_rank"]:
                raise ValueError("request ran on an unexpected DP rank")
            result["evidence"]["greedy_output_token_matches_baseline"] = (
                True if baseline is not None else None
            )
            atomic_save({"identity": json_digest(meta), "result": result}, checkpoint)
            results.append(result)
            print(f"Saved {checkpoint.name}: pair {meta['pair_index']} {meta['kind']} "
                  f"({len(ids)} tokens, {len(result['evidence']['chunks'])} chunks)", flush=True)
    finally:
        if engine is not None:
            engine.shutdown()
    write_json(args.work / "capture-evidence.json", {
        "sequence_evidence": [r["evidence"] for r in results],
        "expert_candidates_by_minimum_pair_count": paired_candidates(results),
        "schema": A2_SCHEMA,
    })
    output = (
        "probe_stats.smoke.pt"
        if args.pair_index is not None
        else "probe_stats.pt"
    )
    stats = build_a2_stats(results, seqs, manifest)
    atomic_save(
        stats,
        args.work / output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--pair-index", type=int, choices=range(4))
    parser.add_argument("--verified-smoke-work", type=Path,
                        help="completed full W2 smoke directory; required for formal capture")
    parser.add_argument("--run", action="store_true", help="start the dedicated Ascend engine")
    parser.add_argument("--dp", type=int, default=16, choices=[16])
    parser.add_argument("--dp-port", type=int, default=13322)
    parser.add_argument("--max-model-len", type=int, default=135000)
    args = parser.parse_args()
    if args.run and args.work is None:
        parser.error("--run requires --work")
    launch = json.loads(args.launch.read_text())
    os.environ.update(launch["env"])
    tools = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = ":".join(
        value for value in (tools, os.environ.get("PYTHONPATH")) if value
    )
    if tools not in sys.path:
        sys.path.insert(0, tools)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    seqs, manifest = load_inputs(args, launch)
    if not args.run:
        print(json.dumps({**manifest, "checkpoint_shards_size_and_mtime_ns":
                          len(manifest["checkpoint_shards_size_and_mtime_ns"])}, indent=2))
        return
    if args.pair_index is None:
        if args.verified_smoke_work is None:
            parser.error("formal capture requires --verified-smoke-work")
        smoke = args.verified_smoke_work
        prior = json.loads((smoke / "manifest.json").read_text())
        mismatches = [k for k in manifest if k not in ("pair_index", "sequences")
                      and prior.get(k) != manifest[k]]
        evidence = json.loads((smoke / "capture-evidence.json").read_text())["sequence_evidence"]
        if (mismatches or prior["pair_index"] is None or len(evidence) != 2
                or not (smoke / "probe_stats.smoke.pt").is_file()
                or any(not e["greedy_output_token_matches_baseline"] or not e["w2_hits"] for e in evidence)):
            raise ValueError(f"full W2 smoke evidence missing or incompatible: {mismatches}")
    asyncio.run(run(args, launch, seqs, manifest))


if __name__ == "__main__":
    main()
