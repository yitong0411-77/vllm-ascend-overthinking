#!/usr/bin/env python3
"""Collect and compare paired AIME generations before and after p50c editing."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time
from urllib.request import Request, build_opener, ProxyHandler


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def tail_cycle(text, max_period=400, window=20000, slack=200, min_span=500):
    for drop in range(min(slack, max(len(text) - 1, 0)) + 1):
        end = len(text) - drop
        tail = text[max(0, end - window):end]
        for period in range(1, min(max_period, len(tail) // 3) + 1):
            unit = tail[-period:]
            if not unit.strip():
                continue
            repeats = 1
            while tail[-period * (repeats + 1):-period * repeats] == unit:
                repeats += 1
            if repeats >= 8 and repeats * period >= min_span:
                return {
                    "period_chars": period,
                    "tail_repeats": repeats,
                    "repeated_span_chars": repeats * period,
                    "unit": unit[:120],
                }
    return None


def extract_answer(content):
    patterns = (
        r"\\boxed\s*\{\s*(-?\d{1,6})\s*\}",
        r"(?:final\s+answer|answer\s+is|answer)\D{0,20}(-?\d{1,6})",
    )
    for pattern in patterns:
        hits = re.findall(pattern, content, flags=re.IGNORECASE)
        if hits:
            return int(hits[-1])
    hits = re.findall(r"(?<![\d.])-?\d{1,6}(?![\d.])", content)
    return int(hits[-1]) if hits else None


def post_answer_chars(text, answer):
    patterns = (
        rf"\\boxed\s*\{{\s*{answer}\s*\}}",
        rf"(?:final\s+answer|answer\s+is)\D{{0,20}}{answer}(?!\d)",
    )
    positions = []
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            positions.append(match.end())
    return len(text) - min(positions) if positions else None


def request_json(url, payload=None, timeout=7200):
    opener = build_opener(ProxyHandler({}))
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def collect_one(args, row, seed, subset, output):
    destination = output / f"question-{row['id']}-seed-{seed}.json"
    if destination.exists():
        return destination, "cached"
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": row["problem"]}],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": seed,
        "n": 1,
    }
    started = time.monotonic()
    response = request_json(
        args.base_url.rstrip("/") + "/chat/completions", body, args.timeout
    )
    if response.get("model") != args.model or len(response.get("choices") or []) != 1:
        raise ValueError(f"unexpected response identity for question {row['id']} seed {seed}")
    choice = response["choices"][0]
    message = choice.get("message") or {}
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    content = message.get("content") or ""
    combined = reasoning + ("\n" if reasoning and content else "") + content
    usage = response.get("usage") or {}
    answer = extract_answer(content)
    record = {
        "identity": {
            "question_id": str(row["id"]),
            "seed": seed,
            "subset": subset,
            "problem_sha256": hashlib.sha256(row["problem"].encode()).hexdigest(),
            "expected_answer": int(row["answer"]),
        },
        "request": body,
        "response": {
            "id": response.get("id"),
            "model": response.get("model"),
            "finish_reason": choice.get("finish_reason"),
            "reasoning": reasoning,
            "content": content,
            "usage": usage,
        },
        "metrics": {
            "duration_seconds": round(time.monotonic() - started, 3),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "combined_chars": len(combined),
            "completion_tokens": usage.get("completion_tokens"),
            "extracted_answer": answer,
            "correct": answer == int(row["answer"]),
            "empty": not bool(combined.strip()),
            "cycle": tail_cycle(combined),
            "post_answer_chars": post_answer_chars(combined, int(row["answer"])),
        },
    }
    write_json(destination, record)
    return destination, "written"


def collect(args):
    rows = load_jsonl(args.dataset)
    probes = {
        str(pair["source_id"])
        for pair in json.loads(args.probe_audit.read_text(encoding="utf-8"))["pairs"]
    }
    split = (
        json.loads(args.split_manifest.read_text(encoding="utf-8"))
        if args.split_manifest
        else None
    )
    if split:
        expected = {str(item["question_id"]): item["subset"] for item in split["questions"]}
        if args.seeds != [split["seed"]]:
            raise ValueError("collection seeds differ from the split manifest")
        selected = [
            (row, expected[str(row["id"])])
            for row in rows
            if str(row["id"]) in expected
        ]
        if len(selected) != len(expected):
            raise ValueError("split questions are missing from the dataset")
    else:
        selected = []
        for row in rows:
            subset = "probe" if str(row["id"]) in probes else "heldout"
            if args.subset in ("all", subset):
                selected.append((row, subset))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    models = request_json(args.base_url.rstrip("/") + "/models", timeout=30)
    manifest = {
        "label": args.label,
        "base_url": args.base_url,
        "served_model": args.model,
        "service_models": models,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "probe_audit_sha256": hashlib.sha256(args.probe_audit.read_bytes()).hexdigest(),
        "seeds": args.seeds,
        "subset": "split" if split else args.subset,
        "split_manifest_sha256": (
            hashlib.sha256(args.split_manifest.read_bytes()).hexdigest()
            if args.split_manifest
            else None
        ),
        "request": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        },
        "planned_requests": len(selected) * len(args.seeds),
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "service_models"} != {
            k: v for k, v in manifest.items() if k != "service_models"
        }:
            raise ValueError("existing collection manifest differs")
    write_json(manifest_path, manifest)
    futures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed in args.seeds:
            for row, subset in selected:
                futures.append(pool.submit(collect_one, args, row, seed, subset, output))
        for future in as_completed(futures):
            path, status = future.result()
            print(f"{status}: {path.name}", flush=True)


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    left = math.floor(index)
    right = math.ceil(index)
    if left == right:
        return ordered[left]
    return ordered[left] * (right - index) + ordered[right] * (index - left)


def summarize(rows):
    tokens = [r["metrics"]["completion_tokens"] for r in rows
              if isinstance(r["metrics"]["completion_tokens"], (int, float))]
    chars = [r["metrics"]["combined_chars"] for r in rows]
    post = [r["metrics"]["post_answer_chars"] for r in rows
            if r["metrics"]["post_answer_chars"] is not None]
    return {
        "samples": len(rows),
        "correct": sum(r["metrics"]["correct"] for r in rows),
        "accuracy": sum(r["metrics"]["correct"] for r in rows) / len(rows) if rows else None,
        "empty": sum(r["metrics"]["empty"] for r in rows),
        "cycle": sum(r["metrics"]["cycle"] is not None for r in rows),
        "length_finish": sum(r["response"]["finish_reason"] == "length" for r in rows),
        "completion_tokens": {
            "mean": statistics.fmean(tokens) if tokens else None,
            "p50": percentile(tokens, 0.5),
            "p90": percentile(tokens, 0.9),
            "p95": percentile(tokens, 0.95),
        },
        "combined_chars": {
            "mean": statistics.fmean(chars) if chars else None,
            "p50": percentile(chars, 0.5),
            "p90": percentile(chars, 0.9),
            "p95": percentile(chars, 0.95),
        },
        "post_answer_chars": {
            "observed": len(post),
            "mean": statistics.fmean(post) if post else None,
            "p50": percentile(post, 0.5),
            "p90": percentile(post, 0.9),
        },
    }


def load_collection(path):
    rows = {}
    for file in path.glob("question-*-seed-*.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        key = (row["identity"]["question_id"], row["identity"]["seed"])
        if key in rows:
            raise ValueError(f"duplicate result {key}")
        rows[key] = row
    return rows


def collection_files(path, seed):
    result = {}
    for file in path.glob(f"question-*-seed-{seed}.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        key = row["identity"]["question_id"]
        if key in result:
            raise ValueError(f"duplicate question {key} in {path}")
        result[key] = (file, row)
    return result


def build_split(args):
    audit = json.loads(args.probe_audit.read_text(encoding="utf-8"))
    probe_ids = [str(pair["source_id"]) for pair in audit["pairs"]]
    if probe_ids != ["1", "9", "11", "27"]:
        raise ValueError(f"unexpected probe IDs: {probe_ids}")
    probes = collection_files(args.baseline_probes, args.seed)
    heldout = collection_files(args.baseline_heldout, args.seed)
    for question_id in probe_ids:
        if question_id not in probes:
            raise ValueError(f"missing baseline probe {question_id}")
    eligible = []
    for question_id, (path, row) in heldout.items():
        metrics = row["metrics"]
        if (
            question_id != "29"
            and metrics["correct"]
            and row["response"]["finish_reason"] == "stop"
            and isinstance(metrics["completion_tokens"], int)
        ):
            eligible.append((metrics["completion_tokens"], question_id, path, row))
    if len(eligible) < 8:
        raise ValueError("fewer than eight eligible heldout baselines")
    longest = sorted(eligible, reverse=True)[:4]
    remaining = [item for item in eligible if item not in longest]
    center = statistics.median(item[0] for item in eligible)
    middle = sorted(remaining, key=lambda item: (abs(item[0] - center), item[1]))[:4]
    questions = []
    for question_id in probe_ids:
        path, row = probes[question_id]
        questions.append({
            "question_id": question_id,
            "subset": "probe",
            "selection": "fixed_probe",
            "baseline_path": str(path.resolve()),
            "completion_tokens": row["metrics"]["completion_tokens"],
            "correct": row["metrics"]["correct"],
            "finish_reason": row["response"]["finish_reason"],
        })
    for selection, chosen in (("longest", longest), ("near_median", middle)):
        for tokens, question_id, path, row in chosen:
            questions.append({
                "question_id": question_id,
                "subset": "heldout",
                "selection": selection,
                "baseline_path": str(path.resolve()),
                "completion_tokens": tokens,
                "correct": row["metrics"]["correct"],
                "finish_reason": row["response"]["finish_reason"],
            })
    manifest = {
        "version": 1,
        "seed": args.seed,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "probe_audit_sha256": hashlib.sha256(args.probe_audit.read_bytes()).hexdigest(),
        "selection_locked_before_candidate_evaluation": True,
        "heldout_median_completion_tokens": center,
        "excluded_question_ids": ["29"],
        "questions": questions,
    }
    write_json(args.output, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def materialize(args):
    split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    probe_files = collection_files(args.probes, split["seed"])
    heldout_files = collection_files(args.heldout, split["seed"])
    args.output.mkdir(parents=True, exist_ok=False)
    source_manifests = [
        json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        for path in (args.probes, args.heldout)
    ]
    request = source_manifests[0]["request"]
    if (
        request != source_manifests[1]["request"]
        or request != {"temperature": 1.0, "top_p": 1.0, "max_tokens": 32768}
    ):
        raise ValueError("source collections do not use the quick A/B request")
    for item in split["questions"]:
        source = (
            probe_files if item["subset"] == "probe" else heldout_files
        ).get(item["question_id"])
        if source is None:
            raise ValueError(f"missing source result for {item['question_id']}")
        path, row = source
        identity = row["identity"]
        if (
            identity["seed"] != split["seed"]
            or identity["subset"] != item["subset"]
            or identity["question_id"] != item["question_id"]
        ):
            raise ValueError(f"source identity mismatch for {item['question_id']}")
        os.link(path, args.output / path.name)
    manifest = {
        "label": args.label,
        "base_url": source_manifests[0]["base_url"],
        "served_model": source_manifests[0]["served_model"],
        "service_models": source_manifests[0]["service_models"],
        "dataset_sha256": split["dataset_sha256"],
        "probe_audit_sha256": split["probe_audit_sha256"],
        "seeds": [split["seed"]],
        "subset": "split",
        "split_manifest_sha256": hashlib.sha256(
            args.split_manifest.read_bytes()
        ).hexdigest(),
        "request": request,
        "planned_requests": len(split["questions"]),
    }
    write_json(args.output / "manifest.json", manifest)
    print(f"materialized {manifest['planned_requests']} results in {args.output}")


def bootstrap_ci(values, iterations=2000):
    if not values:
        return None
    rng = random.Random(0)
    means = []
    for _ in range(iterations):
        means.append(statistics.fmean(rng.choice(values) for _ in values))
    return [percentile(means, 0.025), percentile(means, 0.975)]


def compare(args):
    left_manifest = json.loads(
        (args.before / "manifest.json").read_text(encoding="utf-8")
    )
    right_manifest = json.loads(
        (args.after / "manifest.json").read_text(encoding="utf-8")
    )
    identity_keys = (
        "served_model",
        "dataset_sha256",
        "probe_audit_sha256",
        "seeds",
        "subset",
        "split_manifest_sha256",
        "request",
        "planned_requests",
    )
    if any(left_manifest[key] != right_manifest[key] for key in identity_keys):
        raise ValueError("A/B collection manifests use different evaluation inputs")
    left = load_collection(args.before)
    right = load_collection(args.after)
    planned = left_manifest["planned_requests"]
    if len(left) != planned or len(right) != planned:
        raise ValueError(
            f"incomplete A/B collections: before={len(left)}, after={len(right)}, "
            f"planned={planned}"
        )
    if left.keys() != right.keys():
        raise ValueError(
            f"A/B result keys differ: only-before={len(left.keys() - right.keys())}, "
            f"only-after={len(right.keys() - left.keys())}"
        )
    for key in left:
        if left[key]["identity"] != right[key]["identity"]:
            raise ValueError(f"A/B identity differs for {key}")
        a_req = {k: v for k, v in left[key]["request"].items() if k != "model"}
        b_req = {k: v for k, v in right[key]["request"].items() if k != "model"}
        if a_req != b_req:
            raise ValueError(f"A/B request differs for {key}")
    report = {
        "before": str(args.before),
        "after": str(args.after),
        "before_service_models": left_manifest["service_models"],
        "after_service_models": right_manifest["service_models"],
        "evaluation_identity": {
            key: left_manifest[key] for key in identity_keys
        },
        "groups": {},
    }
    for group in ("all", "probe", "heldout"):
        keys = [key for key, row in left.items()
                if group == "all" or row["identity"]["subset"] == group]
        a_rows, b_rows = [left[k] for k in keys], [right[k] for k in keys]
        token_delta = [
            b["metrics"]["completion_tokens"] - a["metrics"]["completion_tokens"]
            for a, b in zip(a_rows, b_rows)
            if isinstance(a["metrics"]["completion_tokens"], (int, float))
            and isinstance(b["metrics"]["completion_tokens"], (int, float))
        ]
        accuracy_delta = [
            int(b["metrics"]["correct"]) - int(a["metrics"]["correct"])
            for a, b in zip(a_rows, b_rows)
        ]
        token_percent_delta = [
            (b["metrics"]["completion_tokens"] - a["metrics"]["completion_tokens"])
            / a["metrics"]["completion_tokens"]
            for a, b in zip(a_rows, b_rows)
            if isinstance(a["metrics"]["completion_tokens"], (int, float))
            and isinstance(b["metrics"]["completion_tokens"], (int, float))
            and a["metrics"]["completion_tokens"] > 0
        ]
        post_percent_delta = [
            (b["metrics"]["post_answer_chars"] - a["metrics"]["post_answer_chars"])
            / a["metrics"]["post_answer_chars"]
            for a, b in zip(a_rows, b_rows)
            if isinstance(a["metrics"]["post_answer_chars"], (int, float))
            and isinstance(b["metrics"]["post_answer_chars"], (int, float))
            and a["metrics"]["post_answer_chars"] > 0
        ]
        report["groups"][group] = {
            "before": summarize(a_rows),
            "after": summarize(b_rows),
            "paired": {
                "mean_completion_token_delta": (
                    statistics.fmean(token_delta) if token_delta else None
                ),
                "mean_completion_token_delta_ci95": bootstrap_ci(token_delta),
                "median_completion_token_percent_delta": percentile(
                    token_percent_delta, 0.5
                ),
                "median_post_answer_char_percent_delta": percentile(
                    post_percent_delta, 0.5
                ),
                "accuracy_delta": statistics.fmean(accuracy_delta) if accuracy_delta else None,
                "accuracy_delta_ci95": bootstrap_ci(accuracy_delta),
                "shorter": sum(delta < 0 for delta in token_delta),
                "same_length": sum(delta == 0 for delta in token_delta),
                "longer": sum(delta > 0 for delta in token_delta),
            },
        }
    primary_group = "all"
    primary = report["groups"]["all"]
    n = primary["before"]["samples"]
    token_signal = primary["paired"]["median_completion_token_percent_delta"]
    post_signal = primary["paired"]["median_post_answer_char_percent_delta"]
    subgroup_not_longer = all(
        report["groups"][group]["paired"]["median_completion_token_percent_delta"]
        <= 0
        for group in ("probe", "heldout")
    )
    report["gates"] = {
        "primary_group": primary_group,
        "all_baseline_correct": primary["before"]["correct"] == n,
        "all_candidate_correct": primary["after"]["correct"] == n,
        "no_new_cycle": (
            primary["after"]["cycle"] <= primary["before"]["cycle"]
        ),
        "no_new_length_finish": (
            primary["after"]["length_finish"] <= primary["before"]["length_finish"]
        ),
        "at_least_8_of_12_shorter": (
            n == 12 and primary["paired"]["shorter"] >= 8
        ),
        "median_length_signal": (
            (token_signal is not None and token_signal <= -0.05)
            or (post_signal is not None and post_signal <= -0.20)
        ),
        "probe_and_heldout_not_longer": subgroup_not_longer,
        "passed": False,
        "paired_samples": n,
    }
    report["gates"]["passed"] = all(
        value
        for key, value in report["gates"].items()
        if key not in {"primary_group", "paired_samples", "passed"}
    )
    report["samples"] = [
        {
            "question_id": key[0],
            "seed": key[1],
            "subset": left[key]["identity"]["subset"],
            "before_correct": left[key]["metrics"]["correct"],
            "after_correct": right[key]["metrics"]["correct"],
            "before_finish": left[key]["response"]["finish_reason"],
            "after_finish": right[key]["response"]["finish_reason"],
            "before_tokens": left[key]["metrics"]["completion_tokens"],
            "after_tokens": right[key]["metrics"]["completion_tokens"],
            "token_delta": (
                right[key]["metrics"]["completion_tokens"]
                - left[key]["metrics"]["completion_tokens"]
            ),
            "before_post_answer_chars": left[key]["metrics"]["post_answer_chars"],
            "after_post_answer_chars": right[key]["metrics"]["post_answer_chars"],
        }
        for key in sorted(left)
    ]
    write_json(args.output, report)
    print(json.dumps(report["gates"], ensure_ascii=False, indent=2))


def parse_seeds(value):
    seeds = [int(item) for item in value.split(",") if item.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("seeds must be a non-empty unique comma list")
    return seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--dataset", type=Path, required=True)
    collect_parser.add_argument("--probe-audit", type=Path, required=True)
    collect_parser.add_argument("--split-manifest", type=Path)
    collect_parser.add_argument("--base-url", default="http://127.0.0.1:9000/v1")
    collect_parser.add_argument("--model", default="dsv")
    collect_parser.add_argument("--output", type=Path, required=True)
    collect_parser.add_argument("--label", required=True)
    collect_parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("7001,7002,7003,7004"))
    collect_parser.add_argument("--subset", choices=("all", "probe", "heldout"), default="all")
    collect_parser.add_argument("--temperature", type=float, default=1.0)
    collect_parser.add_argument("--top-p", type=float, default=1.0)
    collect_parser.add_argument("--max-tokens", type=int, default=131072)
    collect_parser.add_argument("--workers", type=int, default=8)
    collect_parser.add_argument("--timeout", type=int, default=7200)
    collect_parser.set_defaults(func=collect)
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--before", type=Path, required=True)
    compare_parser.add_argument("--after", type=Path, required=True)
    compare_parser.add_argument("--output", type=Path, required=True)
    compare_parser.set_defaults(func=compare)
    split_parser = sub.add_parser("build-split")
    split_parser.add_argument("--dataset", type=Path, required=True)
    split_parser.add_argument("--probe-audit", type=Path, required=True)
    split_parser.add_argument("--baseline-probes", type=Path, required=True)
    split_parser.add_argument("--baseline-heldout", type=Path, required=True)
    split_parser.add_argument("--seed", type=int, default=7001)
    split_parser.add_argument("--output", type=Path, required=True)
    split_parser.set_defaults(func=build_split)
    materialize_parser = sub.add_parser("materialize")
    materialize_parser.add_argument("--split-manifest", type=Path, required=True)
    materialize_parser.add_argument("--probes", type=Path, required=True)
    materialize_parser.add_argument("--heldout", type=Path, required=True)
    materialize_parser.add_argument("--output", type=Path, required=True)
    materialize_parser.add_argument("--label", required=True)
    materialize_parser.set_defaults(func=materialize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
