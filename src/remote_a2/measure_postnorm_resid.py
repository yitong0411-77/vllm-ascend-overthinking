"""Capture the post-final-norm stream for the eight A2 probe sequences.

This is the residual-only companion of ``ascend_a2_measure.py``. It launches
its own dedicated Ascend engine (the 9000 serving engine must be stopped so
the NPUs are free), replays each probe pair teacher-forced, and records the
terminal-36 mean of the hidden state leaving the final RMSNorm.

Output ``final_resid.pt``::

    {
      "schema": "ascend-final-resid-v2",
      "capture_position": "after_final_rmsnorm",
      "normalization": "final_rmsnorm_output",
      "terminal_width": 36,
      "final_resid": [tensor(width) x 8],   # one per sequence, same order
      "sequence_meta": [...],
      "manifest_sha256": ...,
      "model": ...,
    }

No MoE / W2 statistics are collected; existing ``probe_stats.pt`` remains the
source for expert activation differences and all layer 0..38 directions.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

TERMINAL_WIDTH = 36
SCHEMA = "ascend-final-resid-v2"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def build_sequences(args, launch):
    from vllm.tokenizers.registry import get_tokenizer

    model = Path(launch["argv"][2])
    tokenizer = get_tokenizer(
        model, tokenizer_mode="deepseek_v41", trust_remote_code=True)
    pairs = json.loads(args.probes.read_bytes())["pairs"]
    if len(pairs) != 4:
        raise ValueError("final residual capture requires four pairs")
    seqs = []
    for pair_index, pair in enumerate(pairs):
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": pair["prefix"]}],
            add_generation_prompt=True, tokenize=True,
        )
        for kind in ("valid", "repeat"):
            suffix = tokenizer.encode(pair[kind], add_special_tokens=False)
            ids = prefix + suffix
            spans = {
                "terminal": [max(0, len(ids) - TERMINAL_WIDTH), len(ids)],
            }
            if len(ids) + 1 > args.max_model_len:
                raise ValueError(
                    f"pair {pair_index} {kind}: context overflow")
            seqs.append((ids, spans, {
                "pair_index": pair_index, "kind": kind,
                "prompt_tokens": len(prefix), "tokens": len(ids),
                "tokens_sha256": json_digest(ids),
                "spans": spans,
            }))
    if len(seqs) != 8:
        raise ValueError(f"expected 8 sequences, found {len(seqs)}")
    cfg = json.loads((model / "config.json").read_bytes())
    cfg = cfg.get("text_config", cfg)
    meta = {
        "schema": SCHEMA,
        "capture_position": "after_final_rmsnorm",
        "normalization": "final_rmsnorm_output",
        "model": str(model),
        "terminal_width": TERMINAL_WIDTH,
        "width": cfg["hidden_size"],
        "n_layers": cfg["num_hidden_layers"],
        "probes_sha256": digest(args.probes.read_bytes()),
        "sequences": [m for _, _, m in seqs],
    }
    return seqs, meta


async def collect_reports(directory, phase, dp, request):
    import torch

    paths = [directory / f"{phase}-{rank:03d}.pt" for rank in range(dp)]
    deadline = time.monotonic() + 180
    while not all(path.is_file() for path in paths):
        if time.monotonic() > deadline:
            missing = [p.name for p in paths if not p.is_file()]
            raise TimeoutError(f"missing {phase} reports: {missing}")
        await asyncio.sleep(0.2)
    reports = [torch.load(p, weights_only=True, map_location="cpu")
               for p in paths]
    for rank, report in enumerate(reports):
        if report["rank"] != rank or report["request"] != request:
            raise ValueError(f"inconsistent report from rank {rank}")
        if report["errors"]:
            raise ValueError(f"rank {rank} probe errors: {report['errors']}")
    return reports


def owner_terminal_mean(reports, n_tokens, width):
    import torch

    owners = [r for r in reports if r["chunks"]]
    if len(owners) != 1:
        raise ValueError(f"expected one prefill owner, got {len(owners)}")
    owner = owners[0]
    cursor = 0
    for start, end in owner["chunks"]:
        if start != cursor or start >= end:
            raise ValueError("non-contiguous prefill chunks")
        cursor = end
    if cursor != n_tokens:
        raise ValueError("incomplete prefill")
    key = ("final_resid", owner["n_layers"] - 1)
    if key not in owner["stats"]:
        raise ValueError("owner did not capture final residual")
    value, count = owner["stats"][key]
    if count != TERMINAL_WIDTH or value.shape != (width,):
        raise ValueError(
            f"terminal residual count/shape mismatch: {count}, {tuple(value.shape)}")
    if not torch.isfinite(value).all():
        raise ValueError("non-finite final residual")
    return value / count, owner["rank"]


async def run(args, launch, seqs, meta):
    import torch
    from vllm import AsyncEngineArgs, SamplingParams, TokensPrompt
    from vllm.config.engram import EngramConfig
    from vllm.v1.engine.async_llm import AsyncLLM

    options = launch["argv"]
    value = lambda flag: options[options.index(flag) + 1]
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    engine = None
    final_resid = []
    owner_ranks = []
    try:
        for seqno, (ids, spans, seq_meta) in enumerate(seqs):
            if engine is None:
                engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
                    model=meta["model"], quantization="deepseek_v4_fp8",
                    tokenizer_mode="deepseek_v41", trust_remote_code=True,
                    data_parallel_size=args.dp,
                    data_parallel_size_local=args.dp,
                    data_parallel_address=value("--data-parallel-address"),
                    data_parallel_rpc_port=args.dp_port, tensor_parallel_size=1,
                    enable_expert_parallel=True, enforce_eager=True,
                    enable_prefix_caching=False, enable_chunked_prefill=True,
                    max_model_len=args.max_model_len,
                    max_num_seqs=int(value("--max-num-seqs")),
                    max_num_batched_tokens=4096,
                    block_size=int(value("--block-size")),
                    gpu_memory_utilization=float(
                        value("--gpu-memory-utilization")),
                    engram_config=EngramConfig(
                        **json.loads(value("--engram-config"))),
                    additional_config=json.loads(
                        value("--additional-config")),
                    swa_bounded_replay=False, speculative_config=None,
                    worker_extension_cls=(
                        "ascend_postnorm_resid_worker.AscendFinalResidWorker"),
                ))
            request = f"finalresid-{seqno}-{uuid.uuid4().hex}"
            stage = args.work / request
            stage.mkdir()
            await engine.collective_rpc("final_resid_begin", args=(
                str(stage.resolve()), request, ids, spans, meta["width"],
            ))
            try:
                ready = await collect_reports(stage, "ready", args.dp, request)
                if any(r["errors"] for r in ready):
                    raise ValueError("hook setup failed")
                final = None
                async for output in engine.generate(
                    TokensPrompt(prompt_token_ids=ids),
                    SamplingParams(max_tokens=1, temperature=0,
                                   detokenize=False),
                    request_id=request,
                    data_parallel_rank=0,
                ):
                    final = output
                if final is None or not final.finished:
                    raise ValueError("unexpected replay completion")
                await engine.wait_for_requests_to_drain()
            finally:
                await engine.collective_rpc("final_resid_end")
            done = await collect_reports(stage, "done", args.dp, request)
            mean, owner_rank = owner_terminal_mean(
                done, len(ids), meta["width"])
            final_resid.append(mean)
            owner_ranks.append(owner_rank)
            print(f"seq {seqno} pair {seq_meta['pair_index']} "
                  f"{seq_meta['kind']}: owner rank {owner_rank}, "
                  f"|r|={mean.norm():.3f}", flush=True)
    finally:
        if engine is not None:
            engine.shutdown()

    out = {
        "schema": SCHEMA,
        "capture_position": "after_final_rmsnorm",
        "normalization": "final_rmsnorm_output",
        "terminal_width": TERMINAL_WIDTH,
        "model": meta["model"],
        "width": meta["width"],
        "n_layers": meta["n_layers"],
        "probes_sha256": meta["probes_sha256"],
        "manifest_sha256": json_digest(meta),
        "owner_ranks": owner_ranks,
        "final_resid": final_resid,
        "sequence_meta": meta["sequences"],
    }
    torch.save(out, args.work / "final_resid.pt")
    print("saved", args.work / "final_resid.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--dp", type=int, default=16, choices=[16])
    parser.add_argument("--dp-port", type=int, default=13323)
    parser.add_argument("--max-model-len", type=int, default=135000)
    args = parser.parse_args()
    launch = json.loads(args.launch.read_text())
    os.environ.update(launch["env"])
    tools = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = ":".join(
        v for v in (tools, os.environ.get("PYTHONPATH")) if v)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    seqs, meta = build_sequences(args, launch)
    asyncio.run(run(args, launch, seqs, meta))


if __name__ == "__main__":
    main()
