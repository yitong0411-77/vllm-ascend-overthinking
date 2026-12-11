#!/usr/bin/env python3
"""Run a three-seed AIME 2026 baseline/alpha5 interlude, then stop."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import sys
import time


TOOLS = Path(__file__).resolve().parent
WORK = TOOLS.parents[2]
RUN = WORK / "overthinking-runs/20261210-aime26-alpha5-quick"
GPQA = WORK / "overthinking-runs/20261210-gpqa-diamond-alpha5"
sys.path.insert(0, str(TOOLS))
import run_gpqa_eval as service
import validate_edit_aime as common
import validate_edit_gpqa as gpqa


URL = "http://127.0.0.1:9000"
BENCHMARK = "AIME 2026"
ARMS = ("w4a8", "alpha5")
SEEDS = (7001, 7002, 7003)
WORKERS = 16
REQUEST = {
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 131072,
    "n": 1,
}
INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
SPECULATIVE = {"method": "dspark", "num_speculative_tokens": 5, "enforce_eager": False}
GRAPH = {
    "mode": 0,
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [6, 12, 24, 48],
    "max_cudagraph_capture_size": 48,
    "cudagraph_num_of_warmups": 1,
}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message):
    print(f"{stamp()} {message}", flush=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] if low == high else (
        ordered[low] * (high - position) + ordered[high] * (position - low)
    )


def load_rows():
    path = RUN / "aime2026.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if (
        len(rows) != 30
        or [row["id"] for row in rows] != list(range(1, 31))
        or any(type(row["answer"]) is not int or not 0 <= row["answer"] <= 999 for row in rows)
        or digest(path.read_bytes()) != gpqa.read_json(RUN / "source.json")["frozen_jsonl_sha256"]
    ):
        raise RuntimeError("frozen AIME 2026 dataset failed validation")
    return rows


def prompt(row):
    return row["problem"].strip() + INSTRUCTION


def request_body(row, seed):
    return {
        "model": "dsv",
        "messages": [{"role": "user", "content": prompt(row)}],
        **REQUEST, "seed": seed,
    }


def extract_answer(text):
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    for match in reversed(boxes):
        opening = match.end() - 1
        depth = 0
        for position in range(opening, len(text)):
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
                if depth == 0:
                    value = text[opening + 1:position].strip().strip("$").replace(",", "")
                    if re.fullmatch(r"[+]?\d{1,3}", value):
                        return int(value), "boxed"
                    break
    numbers = re.findall(r"(?<![\w.])(\d{1,3})(?![\w.])", text[-400:])
    return (int(numbers[-1]), "tail_number") if numbers else (None, "none")


def accelerated_launch(original):
    launch = json.loads(json.dumps(original))
    argv = launch["argv"]
    if "--enforce-eager" not in argv:
        raise RuntimeError("source launch no longer has the expected eager setting")
    argv.remove("--enforce-eager")
    argv.extend([
        "--speculative-config", json.dumps(SPECULATIVE, separators=(",", ":")),
        "--compilation-config", json.dumps(GRAPH, separators=(",", ":")),
    ])
    launch["env"]["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    return launch


def select_launch(launch, source, run):
    service.LAUNCH = launch
    service.sweep.LAUNCH = launch
    service.sweep.SOURCE = source
    service.sweep.RUN = run


def stop_service(identity, require_idle=True):
    if service.live_identity(identity["pid"], identity["checkpoint"]) != identity:
        raise RuntimeError("service identity changed before shutdown")
    if require_idle:
        service.sweep.assert_idle()
    pid = identity["pid"]
    os.kill(pid, signal.SIGTERM)
    for attempt in range(50):
        if not service.sweep.group_alive(pid):
            return
        if attempt == 15:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                return
        time.sleep(2)
    raise RuntimeError(f"service process group {pid} did not stop")


def record_path(arm, qid, seed):
    return RUN / "collections" / arm / f"question-{qid}-seed-{seed}.json"


def load_records(arm, rows, manifest):
    expected = {row["id"]: row for row in rows}
    records = {}
    epochs = {}
    for path in sorted((RUN / "collections" / arm).glob("question-*.json")):
        record = gpqa.read_json(path)
        qid = record["question_id"]
        seed = record["seed"]
        key = (qid, seed)
        row = expected.get(qid)
        response = record["response"]
        tokens = response["usage"]["completion_tokens"]
        answer, source = extract_answer(response["content"])
        epoch = record["service_epoch"]
        if epoch not in epochs:
            identity = gpqa.read_json(path.parent / "epochs" / f"{epoch}.json")
            if gpqa.fingerprint(identity) != epoch:
                raise RuntimeError(f"invalid service epoch for {path}")
            epochs[epoch] = identity
        if (
            row is None or seed not in SEEDS or key in records
            or record["arm"] != arm
            or record["dataset_sha256"] != manifest["dataset_sha256"]
            or record["request"] != request_body(row, seed)
            or record["request_sha256"] != digest(
                json.dumps(request_body(row, seed), sort_keys=True, separators=(",", ":")).encode()
            )
            or record["checkpoint"] != manifest["models"][arm]["checkpoint"]
            or epochs[epoch]["checkpoint"] != record["checkpoint"]
            or response["model"] != "dsv" or not response["finish_reason"]
            or type(tokens) is not int or not 0 <= tokens <= REQUEST["max_tokens"]
            or record["metrics"] != {
                "answer": answer, "extract_source": source,
                "correct": answer == row["answer"], "completion_tokens": tokens,
            }
        ):
            raise RuntimeError(f"record failed validation: {path}")
        records[key] = record
    return records


def collect_one(arm, row, seed, checkpoint, epoch, manifest):
    path = record_path(arm, row["id"], seed)
    if path.exists():
        return path
    body = request_body(row, seed)
    response = common.request_json(URL + "/v1/chat/completions", body, timeout=24000)
    if response.get("model") != "dsv" or len(response.get("choices") or []) != 1:
        raise RuntimeError(f"unexpected response for {arm} question {row['id']}")
    choice = response["choices"][0]
    message = choice.get("message") or {}
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    content = message.get("content") or ""
    answer, source = extract_answer(content)
    tokens = (response.get("usage") or {}).get("completion_tokens")
    if not choice.get("finish_reason") or type(tokens) is not int:
        raise RuntimeError(f"incomplete response for {arm} question {row['id']}")
    record = {
        "arm": arm,
        "question_id": row["id"],
        "seed": seed,
        "dataset_sha256": manifest["dataset_sha256"],
        "checkpoint": checkpoint,
        "service_epoch": epoch,
        "request_sha256": digest(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()),
        "request": body,
        "response": {
            "id": response.get("id"), "model": response["model"],
            "finish_reason": choice["finish_reason"], "reasoning": reasoning,
            "content": content, "usage": response["usage"],
        },
        "metrics": {
            "answer": answer, "extract_source": source,
            "correct": answer == row["answer"], "completion_tokens": tokens,
        },
    }
    gpqa.write_json(path, record)
    return path


def collect_arm(arm, rows, manifest, identity):
    folder = RUN / "collections" / arm
    folder.mkdir(parents=True, exist_ok=True)
    epoch = gpqa.fingerprint(identity)
    gpqa.write_json(folder / "epochs" / f"{epoch}.json", identity)
    existing = load_records(arm, rows, manifest)
    pending = [(row, seed) for seed in SEEDS for row in rows if (row["id"], seed) not in existing]
    log(f"{arm}: {len(existing)}/90 cached, {len(pending)} pending")
    if pending:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {
                pool.submit(
                    collect_one, arm, row, seed, identity["checkpoint"], epoch, manifest
                ): (row["id"], seed)
                for row, seed in pending
            }
            for future in as_completed(futures):
                future.result()
                records = load_records(arm, rows, manifest)
                write_status("collecting", arm, {arm: len(records)})
                log(f"{arm}: {len(records)}/90 persisted")
    records = load_records(arm, rows, manifest)
    if len(records) != 90 or service.live_identity(identity["pid"], identity["checkpoint"]) != identity:
        raise RuntimeError(f"{arm} collection or service identity is incomplete")
    return records


def write_status(phase, arm=None, completed=None, **extra):
    previous = gpqa.read_json(RUN / "status.json") if (RUN / "status.json").exists() else {}
    counts = previous.get("completed", {name: 0 for name in ARMS})
    if completed:
        counts.update(completed)
    gpqa.write_json(RUN / "status.json", {
        "started_at": previous.get("started_at", stamp()), "updated_at": stamp(),
        "phase": phase, "active_group": arm, "completed": counts, **extra,
    })


def rotate(arm, checkpoint, models, tracked):
    current = service.checked_service(tracked)
    if current:
        tracked[str(current["pid"])] = service.process_identity(current["pid"], current["checkpoint"])

    def transition(phase, **extra):
        write_status(phase, arm, service_pid=extra.get("service_pid"),
                     checkpoint=checkpoint, **{k: v for k, v in extra.items() if k != "service_pid"})

    pid = service.sweep.rotate(arm, checkpoint, {m["checkpoint"] for m in models.values()}, transition)
    identity = service.live_identity(pid, checkpoint)
    tracked[str(pid)] = service.process_identity(pid, checkpoint)
    return identity


def summary(records):
    values = list(records.values())
    tokens = [row["metrics"]["completion_tokens"] for row in values]
    return {
        "samples": len(values),
        "correct": sum(row["metrics"]["correct"] for row in values),
        "accuracy": sum(row["metrics"]["correct"] for row in values) / len(values),
        "mean_tokens": statistics.fmean(tokens),
        "p50_tokens": percentile(tokens, 0.5),
        "p90_tokens": percentile(tokens, 0.9),
        "p95_tokens": percentile(tokens, 0.95),
        "length_finish": sum(row["response"]["finish_reason"] == "length" for row in values),
        "fallback_answers": sum(row["metrics"]["extract_source"] != "boxed" for row in values),
    }


def report(manifest, records):
    metrics = {arm: summary(records[arm]) for arm in ARMS}
    deltas = [
        records["alpha5"][key]["metrics"]["completion_tokens"]
        - records["w4a8"][key]["metrics"]["completion_tokens"]
        for key in sorted(records["w4a8"])
    ]
    paired = {
        "mean_token_delta": statistics.fmean(deltas),
        "mean_token_delta_percent": 100 * statistics.fmean(deltas) / metrics["w4a8"]["mean_tokens"],
        "alpha5_shorter": sum(delta < 0 for delta in deltas),
        "alpha5_longer": sum(delta > 0 for delta in deltas),
        "equal": sum(delta == 0 for delta in deltas),
        "w4a8_wrong_to_alpha5_correct": sum(
            not records["w4a8"][key]["metrics"]["correct"]
            and records["alpha5"][key]["metrics"]["correct"] for key in records["w4a8"]
        ),
        "w4a8_correct_to_alpha5_wrong": sum(
            records["w4a8"][key]["metrics"]["correct"]
            and not records["alpha5"][key]["metrics"]["correct"] for key in records["w4a8"]
        ),
    }
    output = {"manifest_sha256": gpqa.fingerprint(manifest), "metrics": metrics, "paired": paired}
    gpqa.write_json(RUN / "report.json", output)
    text = f"""# {BENCHMARK}：未编辑 W4A8 vs α=5 快速验证

三个 seed（7001/7002/7003），AIME I/II 共 30 题，每组 90 条；两组请求完全一致。

| 组别 | 正确 | 平均 token | P50 | P90 | P95 |
|---|---:|---:|---:|---:|---:|
| 未编辑 W4A8 | {metrics['w4a8']['correct']}/90 | {metrics['w4a8']['mean_tokens']:.1f} | {metrics['w4a8']['p50_tokens']:.0f} | {metrics['w4a8']['p90_tokens']:.0f} | {metrics['w4a8']['p95_tokens']:.0f} |
| α=5 | {metrics['alpha5']['correct']}/90 | {metrics['alpha5']['mean_tokens']:.1f} | {metrics['alpha5']['p50_tokens']:.0f} | {metrics['alpha5']['p90_tokens']:.0f} | {metrics['alpha5']['p95_tokens']:.0f} |

α=5 相对未编辑版平均 token 差为 **{paired['mean_token_delta']:+.1f}**
（**{paired['mean_token_delta_percent']:+.1f}%**）；90 个配对中更短
{paired['alpha5_shorter']} 题、更长 {paired['alpha5_longer']} 题。正确性迁移：
错→对 {paired['w4a8_wrong_to_alpha5_correct']}，对→错 {paired['w4a8_correct_to_alpha5_wrong']}。

这是三 seed 快速验证；未做额外 α 搜索。
"""
    (RUN / "REPORT.md").write_text(text)


def verify_and_pause_gpqa():
    rows, manifest = service.prepare()
    model = manifest["models"]["w4a8"]
    group = gpqa.fingerprint({
        "arm": "w4a8", "experiment_sha256": gpqa.fingerprint(manifest),
        "checkpoint": model["checkpoint"], "weights_sha256": gpqa.fingerprint(model),
    })
    records = service.load_records("w4a8", rows, manifest, group)
    status = gpqa.read_json(GPQA / "status.json")
    verified = set(status.get("verified_groups", []))
    if len(records) == 198:
        verified.add("w4a8")
    else:
        verified.discard("w4a8")
    status["verified_groups"] = [arm for arm in ("w4a8", "alpha5") if arm in verified]
    status["completed"]["w4a8"] = len(records)
    status["phase"] = "paused_for_aime26"
    status["updated_at"] = stamp()
    gpqa.write_json(GPQA / "status.json", status)
    log(f"GPQA paused with {len(records)}/198 verified baseline records")


def wait_for_gpqa_boundary():
    while True:
        status = gpqa.read_json(GPQA / "status.json")
        if (
            (GPQA / "interarm.pause").exists()
            and (GPQA / "watchdog.pause").exists()
            and not service.tag_alive(status.get("runner"))
        ):
            log("GPQA baseline boundary reached")
            return
        time.sleep(2)


def main():
    service.configure_service()
    RUN.mkdir(parents=True, exist_ok=True)
    original_source = service.SOURCE
    original_launch = gpqa.read_json(original_source / "launch.json")
    fast_launch = accelerated_launch(original_launch)
    if (RUN / "launch.json").exists() and gpqa.read_json(RUN / "launch.json") != fast_launch:
        raise RuntimeError("saved accelerated launch differs")
    gpqa.write_json(RUN / "launch.json", fast_launch)
    wait_for_gpqa_boundary()
    with (RUN / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = load_rows()
        verify_and_pause_gpqa()
        models = service.checkpoints()
        source = gpqa.read_json(RUN / "source.json")
        manifest = {
            "dataset_sha256": source["frozen_jsonl_sha256"], "source": source,
            "seeds": list(SEEDS), "workers": WORKERS, "request": REQUEST,
            "prompt_suffix": INSTRUCTION, "models": models,
            "speculative_config": SPECULATIVE, "compilation_config": GRAPH,
            "original_launch_sha256": gpqa.fingerprint(original_launch),
            "accelerated_launch_sha256": gpqa.fingerprint(fast_launch),
        }
        gpqa.write_json(RUN / "manifest.json", manifest)
        gpqa_status = gpqa.read_json(GPQA / "status.json")
        tracked = gpqa_status["tracked_service_processes"]
        if service.sweep.service_processes():
            recorded = gpqa_status["service"]
            baseline = service.live_identity(recorded["pid"], models["w4a8"]["checkpoint"])
            if tracked.get(str(baseline["pid"])) != service.process_identity(
                baseline["pid"], baseline["checkpoint"]
            ):
                raise RuntimeError("GPQA service is not tracked by the paused run")
            stop_service(baseline, require_idle=False)
        select_launch(fast_launch, RUN, RUN)
        records = {}
        for arm in ARMS:
            identity = rotate(arm, models[arm]["checkpoint"], models, tracked)
            write_status("collecting", arm, service_identity=identity)
            records[arm] = collect_arm(arm, rows, manifest, identity)
            write_status("arm_complete", arm, {arm: 90}, service_identity=identity)
        report(manifest, records)
        stop_service(identity)
        write_status("complete", completed={arm: 90 for arm in ARMS},
                     report=str(RUN / "REPORT.md"), service_stopped=True)
        log(f"{BENCHMARK} complete; service stopped; GPQA remains paused")


if __name__ == "__main__":
    main()
