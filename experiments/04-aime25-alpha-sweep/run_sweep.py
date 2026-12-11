#!/usr/bin/env python3
"""Run the final-resid v2 AIME25 experiment; resume from validated records."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import ProxyHandler, build_opener


RUN = Path(__file__).resolve().parent
WORK = RUN.parents[1]
TOOLS = WORK / "vllm-ascend-yt/tools/overthinking"
sys.path.insert(0, str(TOOLS))
from validate_edit_aime import collect_one, load_jsonl, request_json, summarize, write_json


SOURCE = WORK / "overthinking-runs/20261208-102909-dsv41-half-w4a8-aime25"
OLD = WORK / "overthinking-runs/20261209-a2-edit-aime/collections"
EDITS = WORK / "overthinking-runs/20261209-final-resid"
NATIVE = "/data01/sa/DeepSeek-V4.1-Flash-1017"
QUANT = NATIVE + "-woa-wqb-half-w4a8-1119"
SEEDS = (7001, 7002, 7003)
ALPHAS = (3, 4, 5, 6)
LONG = {"1", "9", "10", "12", "13", "14", "17", "19", "22", "27", "28", "29"}
URL = "http://127.0.0.1:9000"
PY = "/usr/local/python3.12.16/bin/python3"
CANN = "/usr/local/Ascend/cann-9.2.1/set_env.sh"
SETTINGS = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 131072}
ARGS = SimpleNamespace(
    model="dsv", base_url=URL + "/v1", timeout=24000, workers=16, **SETTINGS
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def log(message):
    print(time.strftime("%F %T"), message, flush=True)


def keyset(seeds=SEEDS):
    return {(qid, seed) for qid in ROWS for seed in seeds}


def files(path, seeds=SEEDS):
    records = {}
    for file in sorted(path.glob("question-*.json")):
        match = re.fullmatch(r"question-(\d+)-seed-(\d+)\.json", file.name)
        if not match or (key := (match[1], int(match[2]))) not in keyset(seeds):
            raise ValueError(f"unexpected record: {file}")
        qid, seed = key
        row = ROWS[qid]
        result = read(file)
        expected_identity = {
            "question_id": qid, "seed": seed,
            "subset": "probe" if qid in PROBES else "heldout",
            "problem_sha256": digest(row["problem"].encode()),
            "expected_answer": int(row["answer"]),
        }
        expected_request = {
            "model": ARGS.model, "messages": [{"role": "user", "content": row["problem"]}],
            **SETTINGS, "seed": seed, "n": 1,
        }
        response = result["response"]
        metric = result["metrics"]
        tokens = response["usage"]["completion_tokens"]
        if (
            result["identity"] != expected_identity or result["request"] != expected_request
            or response["model"] != ARGS.model or not response["finish_reason"]
            or type(tokens) is not int or not 0 <= tokens <= SETTINGS["max_tokens"]
            or metric["completion_tokens"] != tokens
            or metric["correct"] != (metric["extracted_answer"] == int(row["answer"]))
        ):
            raise ValueError(f"record does not match the experiment: {file}")
        records[key] = result
    return records


def prior(label, checkpoint, seeds, complete):
    path = OLD / label
    manifest = read(path / "manifest.json")
    [model] = manifest["service_models"]["data"]
    if (
        model["root"] != checkpoint or model["id"] != ARGS.model
        or manifest["served_model"] != ARGS.model or manifest["base_url"] != ARGS.base_url
        or manifest["dataset_sha256"] != INPUTS["dataset_sha256"]
        or manifest["probe_audit_sha256"] != INPUTS["probe_audit_sha256"]
        or manifest["seeds"] != list(seeds) or manifest["request"] != SETTINGS
        or manifest["subset"] != "all" or manifest["split_manifest_sha256"] is not None
    ):
        raise ValueError(f"baseline manifest does not match: {path}")
    records = files(path, seeds)
    if complete and set(records) != keyset(seeds):
        raise ValueError(f"incomplete baseline: {path}")
    return records


def preflight():
    for path in (CANN, PY, LAUNCH["cwd"], LAUNCH["argv"][0]):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    presets = {}
    columns = None
    for alpha in ALPHAS:
        path = EDITS / f"edited-v2-alpha{alpha:02}"
        integrity = path / "edit_integrity.json"
        data = read(integrity)
        chosen = [(t["layer"], t["expert"], tuple(t["columns"])) for t in data["targets"]]
        if columns is None:
            columns = chosen
        index = read(path / "model.safetensors.index.json")
        shards = set(index["weight_map"].values())
        if (
            chosen != columns or len(chosen) != 12 or sum(len(c) for _, _, c in chosen) != 1072
            or data["alpha"] != alpha or data["checkpoint"] != QUANT
            or data["method"] != "final_resid_bounded_log1p_frozen_columns_rank1"
            or not shards or any(not (path / shard).is_file() for shard in shards)
        ):
            raise ValueError(f"unexpected v2 checkpoint: {path}")
        presets[f"alpha{alpha}"] = {
            "checkpoint": str(path), "alpha": alpha,
            "integrity_sha256": digest(integrity.read_bytes()),
            "total_q_before": sum(t["q_before_quantized"] for t in data["targets"]),
            "total_q_after": sum(t["q_after_quantized"] for t in data["targets"]),
        }
    presets.update(native={"checkpoint": NATIVE}, w4a8={"checkpoint": QUANT})
    for label, model in presets.items():
        index = Path(model["checkpoint"]) / "model.safetensors.index.json"
        model["index_sha256"] = digest(index.read_bytes())
        if "alpha" not in model and label == "w4a8":
            model["alpha"] = 0
    native = prior("native-bf16-seed7001", NATIVE, (7001,), True)
    quant = prior("quant-before-seed7001", QUANT, (7001,), True)
    cached = {
        "native": native,
        "w4a8": quant | prior("quant-before-seed7002-7003", QUANT, (7002, 7003), False),
    }
    forecast = {
        qid: max(b[qid, SEEDS[0]]["metrics"]["completion_tokens"] for b in (native, quant))
        for qid in ROWS
    }
    experiment = INPUTS | {
        "request": SETTINGS | {"n": 1}, "seeds": list(SEEDS), "workers": ARGS.workers,
        "order": list(presets), "models": presets, "long_questions": sorted(LONG, key=int),
        "scheduler": "long first, then short; longest predicted completion first within each group",
        "forecast_tokens_from_seed7001": forecast,
        "reused_baseline_records": {
            label: sorted([list(k) for k in results]) for label, results in cached.items()
        },
    }
    return experiment, cached


def service_processes():
    servers = {}
    vllm = LAUNCH["argv"][0]
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        for pos in (0, 1):
            if argv[pos:pos + 2] != [vllm, "serve"]:
                continue
            command = argv[pos:]
            if len(command) > 3 and ("--port" not in command or
                                    command[command.index("--port") + 1] == "9000"):
                servers[int(entry.name)] = command
    return servers


def model_root():
    with build_opener(ProxyHandler({})).open(URL + "/health", timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"unexpected health status: {response.status}")
    [model] = request_json(ARGS.base_url + "/models", timeout=5)["data"]
    if model["id"] != ARGS.model or model["max_model_len"] != 135000:
        raise RuntimeError(f"unexpected endpoint model: {model}")
    return model["root"]


def assert_idle():
    with build_opener(ProxyHandler({})).open(URL + "/metrics", timeout=5) as response:
        metrics = response.read().decode()
    for name in ("running", "waiting"):
        values = re.findall(rf"^vllm:num_requests_{name}\{{[^}}]+\}}\s+(\S+)", metrics, re.M)
        if len(values) != 16 or any(float(v) != 0 for v in values):
            raise RuntimeError(f"cannot verify idle 16-engine service: {name}={values}")


def group_alive(pgid):
    # An exited service can remain a zombie until its parent reaps it.
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                state, _, group, *_ = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                continue
            if state not in ("Z", "X") and int(group) == pgid:
                return True
    return False


def rotate(label, checkpoint, allowed, state):
    servers = service_processes()
    if servers:
        if len(servers) != 1:
            raise RuntimeError(f"ambiguous service processes: {list(servers)}")
        pid, command = next(iter(servers.items()))
        current = command[2]
        argv = LAUNCH["argv"]
        if (
            current not in allowed or command != argv[:2] + [current] + argv[3:]
            or os.getpgid(pid) != pid or model_root() != current
        ):
            raise RuntimeError(f"9000 ownership and launch options could not be verified: {pid}")
        assert_idle()
        if current == checkpoint:
            log(f"{label} already healthy: PID {pid}")
            return pid
        state("stopping", previous_model=current, previous_pid=pid)
        log(f"Stopping idle service PID/PGID {pid}: {current}")
        os.kill(pid, signal.SIGTERM)
        # Allow the API server to shut down its own workers before signaling the group.
        for attempt in range(50):
            if not group_alive(pid):
                break
            if attempt == 15:
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    break
            time.sleep(2)
        if group_alive(pid):
            raise RuntimeError(f"previous process group {pid} has not exited")
    with socket.socket() as conn:
        conn.settimeout(2)
        if conn.connect_ex(("127.0.0.1", 9000)) == 0:
            raise RuntimeError("9000 is still occupied")
    log_path = RUN / f"service-{label}.log"
    state("starting", service_log=str(log_path))
    with log_path.open("ab", buffering=0) as out:
        child = subprocess.Popen(
            ["/bin/bash", "-c", 'source "$1" || exit; shift; exec "$@"', "launch", CANN,
             PY, str(TOOLS / "launch_from_json.py"), "--launch", str(SOURCE / "launch.json"),
             "--model", checkpoint],
            cwd=RUN, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    state("starting", service_pid=child.pid, service_log=str(log_path))
    log(f"{label} launching, PID {child.pid}, checkpoint {checkpoint}")
    deadline = time.monotonic() + 3600
    last = None
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"{label} service exited ({child.returncode}); see {log_path}")
        try:
            actual = model_root()
            assert_idle()
        except (OSError, RuntimeError, ValueError) as exc:
            last = exc
            time.sleep(10)
            continue
        if actual != checkpoint or list(service_processes()) != [child.pid]:
            raise RuntimeError(f"endpoint identity changed: expected {checkpoint}, got {actual}")
        log(f"{label} healthy with 16 engines")
        return child.pid
    raise RuntimeError(f"{label} health timeout: {last}; see {log_path}")


def report(experiment, results):
    def metrics(records):
        return summarize(list(records.values()))

    def pair(records, baseline):
        changes = [
            records[k]["metrics"]["completion_tokens"] - baseline[k]["metrics"]["completion_tokens"]
            for k in sorted(records)
        ]
        return {
            "accuracy_delta_pp": 100 * statistics.fmean(
                int(records[k]["metrics"]["correct"]) - int(baseline[k]["metrics"]["correct"])
                for k in records
            ),
            "token_delta_mean": statistics.fmean(changes),
            "token_delta_percent": 100 * sum(changes) / sum(
                r["metrics"]["completion_tokens"] for r in baseline.values()
            ) if any(r["metrics"]["completion_tokens"] for r in baseline.values()) else None,
            "shorter": sum(d < 0 for d in changes), "same": changes.count(0),
            "longer": sum(d > 0 for d in changes),
        }

    stats = {}
    for label, records in results.items():
        entry = stats[label] = {
            "all": metrics(records),
            "by_seed": {str(s): metrics({k: r for k, r in records.items() if k[1] == s})
                        for s in SEEDS},
            "by_length": {name: metrics({k: r for k, r in records.items()
                                         if (k[0] in LONG) == (name == "long")})
                          for name in ("long", "short")},
            "by_question": {qid: metrics({k: r for k, r in records.items() if k[0] == qid})
                            for qid in sorted(ROWS, key=int)},
        }
        entry["paired_vs"] = {
            baseline: pair(records, results[baseline])
            for baseline in ("native", "w4a8") if label != baseline
        }
    write_json(RUN / "report.json", {"experiment": experiment, "results": stats})
    lines = [
        "# AIME25：final-resid v2 α 遍历", "",
        "每组 30 题 × 3 个相同 seed，按 90 次生成汇总。输出 token 包含推理和答案，"
        "触顶样本计入汇总。按同一题、同一 seed 做配对对比。", "",
        "| 组别 | 正确 / 90 | 准确率 | 平均输出 token | 中位数 | P95 | 触顶 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, entry in stats.items():
        m, t = entry["all"], entry["all"]["completion_tokens"]
        lines.append(f"| {label} | {m['correct']} / {m['samples']} | {m['accuracy']:.2%} | "
                     f"{t['mean']:.1f} | {t['p50']:.0f} | {t['p95']:.0f} | {m['length_finish']} |")
    lines += [
        "", "| 组别 | 对照 | 准确率差（百分点） | 平均 token 差 | 输出缩短 / 持平 / 增长 |",
        "|---|---|---:|---:|---:|",
    ]
    for label, entry in stats.items():
        for baseline, d in entry["paired_vs"].items():
            lines.append(f"| {label} | {baseline} | {d['accuracy_delta_pp']:+.2f} | "
                         f"{d['token_delta_mean']:+.1f} | {d['shorter']} / {d['same']} / {d['longer']} |")
    lines += ["", "分 seed、长短题和逐题汇总见 [report.json](report.json)。", ""]
    temp = RUN / "REPORT.md.tmp"
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(RUN / "REPORT.md")


def run(experiment, cached):
    manifest = RUN / "manifest.json"
    if manifest.exists() and read(manifest) != experiment:
        raise ValueError("experiment manifest changed; refusing to mix results")
    write_json(manifest, experiment)
    results = {}
    allowed = {m["checkpoint"] for m in experiment["models"].values()}
    for label, config in experiment["models"].items():
        output = RUN / "collections" / label
        output.mkdir(parents=True, exist_ok=True)
        provenance = output / "manifest.json"
        stage_spec = {"experiment_sha256": digest(manifest.read_bytes()), **config}
        if provenance.exists() and read(provenance) != stage_spec:
            raise RuntimeError(f"stage manifest differs: {label}")
        if not provenance.exists() and any(output.glob("question-*.json")):
            raise RuntimeError(f"stage records have no provenance: {label}")
        write_json(provenance, stage_spec)
        done = files(output)
        reused = cached.get(label, {})
        if done.keys() & reused.keys():
            raise RuntimeError(f"duplicate baseline records: {label}")
        missing = keyset() - done.keys() - reused.keys()

        def state(phase, **extra):
            write_json(RUN / "status.json", {
                "updated_at": time.strftime("%FT%T%z"), "pid": os.getpid(),
                "phase": phase, "active_group": label, "checkpoint": config["checkpoint"],
                "completed_groups": list(results), "completed_requests": len(done) + len(reused),
                "total_requests": len(keyset()), **extra,
            })

        if missing or label == "w4a8":
            checkpoint = config["checkpoint"]
            pid = rotate(label, checkpoint, allowed, state)
        if missing:
            queue = sorted(missing, key=lambda k: (
                k[0] not in LONG, -experiment["forecast_tokens_from_seed7001"][k[0]],
                int(k[0]), k[1],
            ))
            write_json(output / "dispatch-order.json", [list(k) for k in queue])
            state("collecting", service_pid=pid)
            log(f"{label} collecting {len(queue)} requests, {ARGS.workers} workers, "
                f"{len(done) + len(reused)} cached")
            with ThreadPoolExecutor(max_workers=ARGS.workers) as pool:
                futures = {
                    pool.submit(collect_one, ARGS, ROWS[qid], seed,
                                "probe" if qid in PROBES else "heldout", output): (qid, seed)
                    for qid, seed in queue
                }
                try:
                    for future in as_completed(futures):
                        path, outcome = future.result()
                        done[futures[future]] = read(path)
                        state("collecting", service_pid=pid)
                        log(f"{label} {outcome} {path.name} ({len(done) + len(reused)}/90)")
                except BaseException:
                    for future in futures:
                        future.cancel()
                    state("draining_after_error", service_pid=pid)
                    raise
            if model_root() != checkpoint or list(service_processes()) != [pid]:
                raise RuntimeError(f"model identity changed during collection: {label}")
        results[label] = reused | files(output)
        if set(results[label]) != keyset():
            raise RuntimeError(f"incomplete group: {label}")
        write_json(output / "summary.json", summarize(list(results[label].values())))
        log(f"{label} complete: 90/90")
    report(experiment, results)
    state("complete", service_pid=pid, report=str(RUN / "REPORT.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate inputs without changing service")
    args = parser.parse_args()
    dataset = SOURCE / "aime25.jsonl"
    audit = SOURCE / "probes-curated-overthinking-4.audit.json"
    launch = SOURCE / "launch.json"
    ROWS = {str(row["id"]): row for row in load_jsonl(dataset)}
    PROBES = {str(pair["source_id"]) for pair in read(audit)["pairs"]}
    LAUNCH = read(launch)
    INPUTS = {"dataset_sha256": digest(dataset.read_bytes()),
              "probe_audit_sha256": digest(audit.read_bytes()),
              "launch_sha256": digest(launch.read_bytes())}
    if set(ROWS) != {str(i) for i in range(30)} or not PROBES <= ROWS.keys():
        raise ValueError("unexpected AIME25 dataset or probe split")
    if args.check:
        experiment, cached = preflight()
        log(f"Validated order: {experiment['order']}; "
            f"cached baseline counts: {[(k, len(v)) for k, v in cached.items()]}")
    else:
        with (RUN / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run(*preflight())
            except (Exception, KeyboardInterrupt) as exc:
                status = RUN / "status.json"
                previous = read(status) if status.exists() else {}
                write_json(status, previous | {
                    "phase": "failed", "error": str(exc), "pid": os.getpid(),
                    "updated_at": time.strftime("%FT%T%z"),
                })
                raise
