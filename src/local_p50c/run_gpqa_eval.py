#!/usr/bin/env python3
"""Run and supervise the fixed, paired GPQA Diamond alpha=5 experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

import validate_edit_gpqa as gpqa


TOOLS = Path(__file__).resolve().parent
RUNS = TOOLS.parents[2] / "overthinking-runs"
RUN = RUNS / "20261210-gpqa-diamond-alpha5"
AIME = RUNS / "20261209-final-resid-aime-sweep"
SOURCE = RUNS / "20261208-102909-dsv41-half-w4a8-aime25"
URL = "http://127.0.0.1:9000"
ARMS = ("w4a8", "alpha5")
WORKERS, POLL, OFFLINE, STALL, RETRIES = 16, 30, 120, 480, 3
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
PAUSE = RUN / "watchdog.pause"
OPENER = build_opener(ProxyHandler({}))
TRANSITIONS = {"starting", "stopping"}

def configure_service():
    global sweep, LAUNCH
    LAUNCH = gpqa.read_json(SOURCE / "launch.json")
    spec = importlib.util.spec_from_file_location("aime_run_sweep", AIME / "run_sweep.py")
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    sweep.LAUNCH = LAUNCH
    sweep.RUN = RUN


class Conflict(RuntimeError):
    """A service, process, or device cannot safely be claimed by this run."""


class Waiting(Conflict):
    """Wait until externally owned work releases the service or accelerators."""


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message):
    print(stamp(), message, flush=True)


def save_once(path, data):
    if path.exists():
        if gpqa.read_json(path) != data:
            raise Conflict(f"frozen file changed: {path}")
    else:
        gpqa.write_json(path, data)


def stat_signature(path):
    actual = path.resolve(strict=True)
    stat = actual.stat()
    return [str(actual), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def checkpoints(verify_bytes=False):
    previous = gpqa.read_json(AIME / "manifest.json")
    if gpqa.sha256((SOURCE / "launch.json").read_bytes()) != previous["launch_sha256"]:
        raise Conflict("saved Ascend launch options differ from AIME")
    models = {arm: dict(previous["models"][arm]) for arm in ARMS}
    base, edit = (Path(models[arm]["checkpoint"]) for arm in ARMS)
    manifest = edit / "edit_integrity.json"
    edit_data = gpqa.read_json(manifest)
    targets = {(t["layer"], t["expert"]): t["columns"] for t in edit_data["targets"]}
    affected = edit_data["output_affected_shard_sha256"]
    if (
        gpqa.sha256(manifest.read_bytes()) != models["alpha5"]["integrity_sha256"]
        or edit_data["method"] != "final_resid_bounded_log1p_frozen_columns_rank1"
        or edit_data["alpha"] != 5 or edit_data["checkpoint"] != str(base)
        or len(targets) != len(edit_data["targets"]) or len(targets) != 12
        or sum(map(len, targets.values())) != 1072 or not affected
        or set(affected) != set(edit_data["affected_shards"])
    ):
        raise Conflict("alpha=5 checkpoint does not match the validated edit")
    for arm, path in zip(ARMS, (base, edit)):
        index = path / "model.safetensors.index.json"
        if gpqa.sha256(index.read_bytes()) != models[arm]["index_sha256"]:
            raise Conflict(f"{arm} index differs from AIME")
        weight_map = gpqa.read_json(index)["weight_map"]
        shards = set(weight_map.values())
        if not shards or not set(affected) <= shards:
            raise Conflict(f"invalid checkpoint index: {path}")
        models[arm]["files"] = {name: stat_signature(path / name) for name in sorted(shards)}
        for name in sorted(shards - set(affected)):
            if (edit / name).resolve() != (base / name).resolve():
                raise Conflict(f"unmodified weights do not share storage: {name}")
    for name, expected in affected.items():
        if (edit / name).resolve() == (base / name).resolve():
            raise Conflict(f"edited shard aliases the baseline: {name}")
        if verify_bytes:
            with (edit / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise Conflict(f"edited shard content differs from the AIME manifest: {name}")
            if stat_signature(edit / name) != models["alpha5"]["files"][name]:
                raise Conflict(f"edited shard changed while hashing: {name}")
            log(f"verified edited shard {name}: {expected}")
    models["alpha5"]["edited_shard_sha256"] = affected
    return models


def prepare():
    rows = gpqa.freeze_data(RUN, SOURCE)
    models = checkpoints(verify_bytes=not (RUN / "manifest.json").exists())
    request_hashes = {qid: gpqa.fingerprint(gpqa.request_body(row)) for qid, row in rows.items()}
    manifest = {
        "data_url": gpqa.DATA_URL, "zip_sha256": gpqa.ZIP_SHA256, "csv_sha256": gpqa.CSV_SHA256,
        "questions_sha256": gpqa.sha256((RUN / "questions.json").read_bytes()),
        "known_duplicate_distractors": sorted(gpqa.SOURCE_DUPLICATES), "domains": gpqa.DOMAINS,
        "request": gpqa.REQUEST, "request_sha256": request_hashes, "submission_order": list(rows),
        "workers": WORKERS, "context_limit": gpqa.CONTEXT, "arms": list(ARMS), "models": models,
        "launch_sha256": gpqa.sha256((SOURCE / "launch.json").read_bytes()),
    }
    save_once(RUN / "manifest.json", manifest)
    return rows, manifest


def ticks(pid):
    data = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    if data[0] in {"Z", "X"}:
        raise ProcessLookupError(pid)
    return int(data[19])


def process_identity(pid, checkpoint):
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().rstrip("\0").split("\0")
    expected = LAUNCH["argv"]
    command = expected[:2] + [checkpoint] + expected[3:]
    if (argv != command and argv[1:] != command) or os.getpgid(pid) != pid:
        raise Conflict(f"PID {pid} is not the expected vLLM session")
    return {"pid": pid, "start_ticks": ticks(pid), "boot_id": BOOT, "checkpoint": checkpoint}


def listener_identity(pid):
    port = 9000
    sockets = set()
    # The recorded command listens on IPv4 localhost. Reject another listener
    # on the same port, including a wildcard or IPv6 listener.
    for proto in ("tcp", "tcp6"):
        for line in Path(f"/proc/self/net/{proto}").read_text().splitlines()[1:]:
            fields = line.split()
            if int(fields[1].split(":")[-1], 16) == port and fields[3] == "0A":
                sockets.add(fields[9])
    if not sockets:
        raise ConnectionError(f"port {port} stopped listening")
    if len(sockets) != 1:
        raise Conflict(f"expected a single listener on port {port}, found {len(sockets)}")
    inode = next(iter(sockets))
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            if os.readlink(fd) == f"socket:[{inode}]":
                return inode
        except FileNotFoundError:
            continue
    raise Conflict(f"PID {pid} does not own the port {port} listener")


def port_listening():
    import socket
    with socket.socket() as client:
        client.settimeout(2)
        return client.connect_ex(("127.0.0.1", 9000)) == 0


def live_identity(pid, checkpoint):
    process = process_identity(pid, checkpoint)
    model = sweep.model_root()
    if checkpoint != model:
        raise Conflict(f"endpoint reports {model} instead of {checkpoint}")
    listener = listener_identity(pid)
    if process != process_identity(pid, checkpoint):
        raise Conflict("service PID changed during verification")
    return process | {"listener_inode": listener}


def metrics():
    with OPENER.open(URL + "/metrics", timeout=5) as response:
        text = response.read().decode()
    counts = {}
    for key, metric in (
        ("running", "num_requests_running"), ("waiting", "num_requests_waiting"),
        ("tokens", "generation_tokens_total"),
    ):
        values = re.findall(rf"^vllm:{metric}\{{[^}}]+\}}\s+(\S+)", text, re.M)
        if len(values) != WORKERS:
            raise RuntimeError(f"expected {WORKERS} engines for {metric}, got {len(values)}")
        counts[key] = int(sum(map(float, values)))
    return counts


def assert_npu_owned(pid, require_workers=True):
    env = os.environ | {"LD_LIBRARY_PATH": LAUNCH["env"]["LD_LIBRARY_PATH"]}
    result = subprocess.run(["/usr/local/bin/npu-smi", "info"], capture_output=True, text=True,
                            timeout=20, env=env)
    if result.returncode or not re.search(r"NPU ID\s+\|\s+Process id", result.stdout):
        raise Conflict("cannot verify NPU process ownership with npu-smi info")
    devices = re.findall(r"(?m)^\|\s*(\d+)\s+\|\s+Ascend\S+\s+\|\s+(\S+)\s+\|", result.stdout)
    if {int(device) for device, _ in devices} != set(range(WORKERS)) or any(
        health != "OK" for _, health in devices
    ):
        raise Conflict("accelerator inventory or health does not match the 16-device run")
    clients = re.findall(r"(?m)^\|\s*\d+\s+\|\s*(\d+)\s+\|\s+[^|]+\|\s*\d+\s+\|",
                         result.stdout)
    if pid is not None and require_workers and len(clients) < WORKERS:
        raise Conflict("some service workers are not visible to npu-smi")
    for client in map(int, clients):
        try:
            owned = pid is not None and os.getpgid(client) == pid
        except ProcessLookupError:
            continue
        if not owned:
            raise Waiting(f"NPU process {client} does not belong to this service")


def process_tag(pid):
    return {"pid": pid, "start_ticks": ticks(pid), "boot_id": BOOT}


def tag_alive(tag):
    if not tag or tag.get("boot_id") != BOOT:
        return False
    try:
        return process_tag(tag["pid"]) == {k: tag[k] for k in ("pid", "start_ticks", "boot_id")}
    except (FileNotFoundError, ProcessLookupError):
        return False


@contextmanager
def lock_file(name):
    with (RUN / name).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def locked(name):
    try:
        with lock_file(name):
            return False
    except BlockingIOError:
        return True


def read_status():
    path = RUN / "status.json"
    return gpqa.read_json(path) if path.exists() else {}


def checked_service(tracked):
    servers = sweep.service_processes()
    if not servers:
        if port_listening():
            raise Waiting("9000 is occupied by an unrecognized listener")
        return None
    if len(servers) != 1:
        raise Waiting(f"9000 has ambiguous service processes: {list(servers)}")
    pid, command = next(iter(servers.items()))
    current = command[2]
    process = process_identity(pid, current)
    previous = gpqa.read_json(AIME / "status.json")
    inherited = (current == LAUNCH["argv"][2] and previous["phase"] == "complete"
                 and previous["service_pid"] == pid)
    if not inherited and tracked.get(str(pid)) != process:
        raise Waiting(f"9000 PID {pid} is not owned by this run or the completed AIME run")
    identity = live_identity(pid, current)
    counts = metrics()
    if counts["running"] or counts["waiting"]:
        raise Waiting(f"9000 has in-flight requests: {counts}")
    assert_npu_owned(pid)
    return identity


def samples_dir(arm):
    return RUN / "collections" / arm


def record_path(arm, qid):
    return samples_dir(arm) / f"question-{qid}-seed-{gpqa.REQUEST['seed']}.json"


def load_records(arm, rows, manifest, group):
    folder = samples_dir(arm)
    expected = {record_path(arm, qid): qid for qid in rows}
    epochs, records = {}, {}
    paths = sorted(folder.glob("question-*.json"))
    if not paths:
        return records
    budget = gpqa.read_json(folder / "tokenizer-budget.json")
    if (budget["request_sha256"] != manifest["request_sha256"]
            or budget != gpqa.read_json(RUN / "tokenizer-budget.json")
            or set(budget["prompt_tokens"]) != set(rows)):
        raise Conflict(f"unverified tokenizer budget: {folder}")
    for path in paths:
        qid = expected.get(path)
        if qid is None:
            raise Conflict(f"unexpected sample file: {path}")
        record = gpqa.read_json(path)
        epoch = record["service_epoch"]
        if not re.fullmatch(r"[0-9a-f]{64}", epoch):
            raise Conflict(f"bad service epoch: {path}")
        if epoch not in epochs:
            identity = gpqa.read_json(folder / "epochs" / f"{epoch}.json")
            if (gpqa.fingerprint(identity) != epoch
                    or identity["checkpoint"] != manifest["models"][arm]["checkpoint"]):
                raise Conflict(f"unverified service epoch: {path}")
            epochs[epoch] = identity
        if (
            record["group_sha256"] != group or record["arm"] != arm
            or record["record_id"] != qid or record["seed"] != gpqa.REQUEST["seed"]
            or record["request_sha256"] != manifest["request_sha256"][qid]
            or record["request"] != gpqa.request_body(rows[qid])
            or record["expected_answer"] != rows[qid]["gold"]
            or record["response"]["usage"]["prompt_tokens"] != budget["prompt_tokens"][qid]
            or record["metrics"] != gpqa.grade(record["response"], rows[qid])
        ):
            raise Conflict(f"sample does not belong to the frozen experiment: {path}")
        records[qid] = record
    return records


def collect_one(arm, row, manifest, identity, epoch, group, stop):
    qid = row["record_id"]
    last_error = None
    for attempt in range(3):
        if stop.is_set():
            return
        started = stamp()
        monotonic = time.monotonic()
        response = None
        try:
            if live_identity(identity["pid"], identity["checkpoint"]) != identity:
                raise Conflict("model identity changed before request")
            response, graded = gpqa.collect(URL, row)
            if live_identity(identity["pid"], identity["checkpoint"]) != identity:
                raise Conflict("model identity changed during request")
            if response["usage"]["prompt_tokens"] != manifest["prompt_tokens"][qid]:
                raise Conflict(f"chat prompt length differs from the tokenizer check for {qid}")
        except (Conflict, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            last_error = exc
            if response is not None:
                gpqa.write_json(samples_dir(arm) / "quarantine" / f"{qid}-{time.time_ns()}.json", {
                    "record_id": qid, "service_epoch": epoch, "started_at": started,
                    "error": str(exc), "response": response,
                })
            log(f"{arm} {qid} attempt {attempt + 1} failed: {exc}")
            if isinstance(exc, Conflict) or stop.wait(5 * (attempt + 1)):
                break
            continue
        path = record_path(arm, qid)
        if path.exists():
            raise Conflict(f"refusing to overwrite a GPQA result: {path}")
        record = {
            "arm": arm, "record_id": qid, "seed": gpqa.REQUEST["seed"],
            "service_epoch": epoch, "group_sha256": group, "started_at": started,
            "verified_at": stamp(), "duration_seconds": round(time.monotonic() - monotonic, 3),
            "request_sha256": manifest["request_sha256"][qid], "request": gpqa.request_body(row),
            "expected_answer": row["gold"], "response": response, "metrics": graded,
        }
        gpqa.write_json(path, record)
        return path
    if isinstance(last_error, Conflict):
        raise last_error
    raise RuntimeError(f"failed completion for {arm} {qid}: {last_error}") from last_error


def run_worker(rows, manifest):
    from threading import Event

    previous = read_status()
    tracked = previous.get("tracked_service_processes", {})
    counts = {arm: 0 for arm in ARMS}
    total_tokens = dict(counts)
    complete = set(previous.get("verified_groups", []))
    active, checkpoint, identity = None, None, None
    first_wave = {}
    runner = process_tag(os.getpid())

    def state(phase, **extra):
        gpqa.write_json(RUN / "status.json", {
            "started_at": previous.get("started_at", stamp()), "updated_at": stamp(),
            "phase": phase, "runner": runner, "active_group": active, "checkpoint": checkpoint,
            "service": identity, "tracked_service_processes": tracked, "completed": counts,
            "completed_tokens": total_tokens,
            "verified_groups": [arm for arm in ARMS if arm in complete],
            "first_wave": first_wave, "total_per_group": gpqa.SAMPLES, **extra,
        })

    models = manifest["models"]
    allowed = {model["checkpoint"] for model in models.values()}
    results, groups = {}, {}
    for arm in ARMS:
        group = {"arm": arm, "experiment_sha256": gpqa.fingerprint(manifest),
                 "checkpoint": models[arm]["checkpoint"], "weights_sha256": gpqa.fingerprint(models[arm])}
        groups[arm] = gpqa.fingerprint(group)
        folder = samples_dir(arm)
        if not (folder / "manifest.json").exists() and any(folder.glob("question-*.json")):
            raise Conflict(f"GPQA sample files have no arm manifest: {folder}")
        save_once(folder / "manifest.json", group)
        results[arm] = load_records(arm, rows, manifest, groups[arm])
        counts[arm] = len(results[arm])
        total_tokens[arm] = sum(r["metrics"]["completion_tokens"] for r in results[arm].values())
        first_wave[arm] = min(WORKERS, counts[arm])
        if counts[arm] != gpqa.SAMPLES:
            complete.discard(arm)

    def rotate(label, model_path):
        nonlocal identity, checkpoint
        checkpoint = model_path
        identity = checked_service(tracked)
        if identity:
            pid = identity["pid"]
            tracked[str(pid)] = process_identity(pid, identity["checkpoint"])
        state("checking_service")

        def transition(phase, **extra):
            nonlocal identity
            if phase == "starting":
                identity = None
                pid = extra.get("service_pid")
                if pid is None:
                    assert_npu_owned(None)
                else:
                    tracked[str(pid)] = process_tag(pid) | {"checkpoint": model_path}
            state(phase, **extra)

        pid = sweep.rotate(label, model_path, allowed, transition)
        identity = live_identity(pid, model_path)
        tracked[str(pid)] = process_identity(pid, model_path)
        assert_npu_owned(pid)
        state("checking_service")

    try:
        state("preparing")
        for active in ARMS:
            model_path = models[active]["checkpoint"]
            pending = [qid for qid in rows if qid not in results[active]]
            if not pending and active in complete:
                continue
            rotate(active, model_path)
            stage = samples_dir(active)
            epoch = gpqa.fingerprint(identity)
            save_once(stage / "epochs" / f"{epoch}.json", identity)
            state("tokenizer_check")
            prompt_tokens = gpqa.token_budget(URL, rows)
            if live_identity(identity["pid"], model_path) != identity:
                raise Conflict("service changed during tokenizer verification")
            budget = {"request_sha256": manifest["request_sha256"], "prompt_tokens": prompt_tokens,
                      "max_prompt_tokens": max(prompt_tokens.values()), "context_limit": gpqa.CONTEXT}
            save_once(RUN / "tokenizer-budget.json", budget)
            save_once(stage / "tokenizer-budget.json", budget)
            if pending:
                state("collecting")
                log(f"{active}: {len(pending)} prompts pending; {WORKERS} workers; "
                    f"max prompt {budget['max_prompt_tokens']} tokens; PID {identity['pid']}")
                stop = Event()
                with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                    futures = {
                        executor.submit(collect_one, active, rows[qid], manifest | budget,
                                        identity, epoch, groups[active], stop): qid
                        for qid in pending
                    }
                    try:
                        for future in as_completed(futures):
                            path = future.result()
                            qid = futures[future]
                            results[active][qid] = gpqa.read_json(path)
                            counts[active] = len(results[active])
                            total_tokens[active] += results[active][qid]["metrics"]["completion_tokens"]
                            first_wave[active] = min(WORKERS, counts[active])
                            state("collecting")
                            log(f"{active} persisted {qid} ({counts[active]}/{gpqa.SAMPLES})")
                    except BaseException:
                        stop.set()
                        for future in futures:
                            future.cancel()
                        state("draining", error="request or identity verification failed; see runner.log")
                        raise
            if live_identity(identity["pid"], model_path) != identity:
                raise Conflict(f"service identity changed at the end of {active}")
            results[active] = load_records(active, rows, manifest, groups[active])
            if set(results[active]) != set(rows):
                raise Conflict(f"missing questions after collecting {active}")
            counts[active] = len(results[active])
            complete.add(active)
            state("arm_complete")
        active = "restore"
        rotate("restore", models["w4a8"]["checkpoint"])
        state("reporting")
        gpqa.report(RUN, manifest, rows, results)
        if live_identity(identity["pid"], checkpoint) != identity:
            raise Conflict("could not verify the restored baseline")
        state("complete", report=str(RUN / "REPORT.md"))
        log("complete: 396 verified responses; baseline restored")
    except BaseException as exc:
        # Preserve transition PIDs so the watchdog can verify ownership after failure.
        old = read_status()
        phase = "waiting" if isinstance(exc, Waiting) else "blocked" if isinstance(exc, Conflict) else "failed"
        state(phase,
              error=str(exc), previous_phase=old.get("phase"), service_pid=old.get("service_pid"))
        raise


def inspect_service(state):
    servers = sweep.service_processes()
    if not servers:
        return {"health": "conflict" if port_listening() else "absent"}
    if len(servers) != 1:
        return {"health": "conflict", "detail": f"multiple servers: {list(servers)}"}
    pid, argv = next(iter(servers.items()))
    try:
        process = process_identity(pid, argv[2])
    except (OSError, Conflict) as exc:
        return {"health": "conflict", "detail": str(exc)}
    tracked = state.get("tracked_service_processes", {})
    # The first baseline is the only pre-existing process the plan authorizes.
    previous = gpqa.read_json(AIME / "status.json")
    inherited = (argv[2] == LAUNCH["argv"][2] and previous["phase"] == "complete"
                 and previous["service_pid"] == pid)
    if tracked.get(str(pid)) != process and not inherited:
        return {"health": "conflict", "detail": f"untracked 9000 PID {pid}"}
    try:
        identity = live_identity(pid, argv[2])
    except OSError as exc:
        return {"health": "offline", "process": process, "detail": str(exc)}
    except (Conflict, RuntimeError, ValueError, KeyError) as exc:
        return {"health": "conflict", "detail": str(exc)}
    try:
        return {"health": "ready", "process": process, "identity": identity, **metrics()}
    except (OSError, RuntimeError, ValueError, OverflowError) as exc:
        return {"health": "degraded", "process": process, "detail": str(exc)}


def choose_action(state, service, worker_locked, unchanged_for, offline_for):
    phase = state.get("phase")
    health = service["health"]
    busy = service.get("running", 0) + service.get("waiting", 0)
    if phase == "complete":
        return "complete", "两组均已收齐，已复查并恢复未编辑服务"
    if PAUSE.exists():
        return "paused", "自动恢复已暂停"
    if worker_locked and (phase in TRANSITIONS or phase in {"preparing", "tokenizer_check", "reporting"}):
        return "transition", "正在准备、切换权重或汇总"
    if phase == "blocked":
        return "blocked", f"评测验证失败：{state.get('error')}"
    if health in {"conflict", "degraded"}:
        return health, f"等待服务可验证：{service.get('detail', '9000 归属未确认')}"
    if phase == "waiting":
        if (health == "ready" and not busy or health == "absent") and not worker_locked:
            return "wait_clear", f"复查占用状态：{state.get('error')}"
        return "waiting", f"等待其他任务释放资源：{state.get('error')}"
    if health in {"offline", "absent"}:
        if offline_for < OFFLINE:
            return "observing", "服务暂不可用，持续观察"
        return ("replace" if health == "offline" else "resume"), "服务已持续不可用"
    if worker_locked and phase in {"collecting", "draining"}:
        if state["service"] != service["identity"]:
            return "conflict", "当前服务身份与采集开始时不同"
        if unchanged_for >= STALL:
            return ("replace" if busy else "resume"), "8 分钟无生成 token 或样本进展"
        return "healthy", "模型身份与 16 个引擎指标正常"
    if worker_locked:
        return "healthy", "调度器仍在工作"
    if busy:
        if unchanged_for >= STALL and phase in {"draining", "failed", "collecting"} and (
            state.get("service") == service.get("identity")
        ):
            return "replace", "调度器已退出，在途请求连续 8 分钟无进展"
        return "draining", "等待在途请求结束"
    return "resume", "调度器未运行，服务已空闲"


def wait_for(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not PAUSE.exists():
        if predicate():
            return True
        time.sleep(1)
    return predicate()


def stop_worker(state):
    if not locked("run.lock"):
        return
    runner = state.get("runner")
    if not tag_alive(runner):
        raise Conflict("runner lock is held by an unverified process")
    os.kill(runner["pid"], signal.SIGTERM)
    if not wait_for(lambda: not locked("run.lock"), 20):
        raise Conflict("previous runner did not exit safely")


def stop_service(process, state):
    pid = process["pid"]
    tracked = state.get("tracked_service_processes", {})
    if (tracked.get(str(pid)) != process or process_identity(pid, process["checkpoint"]) != process):
        raise Conflict(f"refusing to stop unverified service {pid}")
    assert_npu_owned(pid, require_workers=False)
    if PAUSE.exists():
        raise Waiting("automatic recovery paused")
    os.killpg(pid, signal.SIGTERM)
    if not wait_for(lambda: not sweep.group_alive(pid), 45):
        raise Conflict(f"previous model process group {pid} did not exit safely")


def clear_orphans(state, keep):
    for key, process in state.get("tracked_service_processes", {}).items():
        pid = int(key)
        if pid == keep or not sweep.group_alive(pid):
            continue
        if process["boot_id"] != BOOT or tag_alive(process):
            raise Conflict(f"unexpected previous service group still alive: {pid}")
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if os.getpgid(int(entry.name)) != pid:
                    continue
                command = (entry / "cmdline").read_bytes()
                if command and not (command.startswith(
                    (b"VLLM::EngineCore", b"VLLM::Worker", b"VLLM::DPCoordinator")
                ) or b"multiprocessing.resource_tracker" in command):
                    raise Conflict(f"orphan group {pid} contains an unrecognized process")
            except (FileNotFoundError, ProcessLookupError):
                continue
        if PAUSE.exists():
            raise Waiting("automatic recovery paused")
        os.killpg(pid, signal.SIGTERM)
        if not wait_for(lambda: not sweep.group_alive(pid), 40):
            raise Conflict(f"orphan group {pid} did not exit safely")


def spawn_worker():
    with (RUN / "runner.log").open("ab", buffering=0) as out:
        return subprocess.Popen(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker"],
            cwd=RUN, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def recover(state, service, action):
    if PAUSE.exists() or read_status() != state:
        return None
    current = inspect_service(state)
    if current["health"] != service["health"] or current.get("process") != service.get("process"):
        return None
    if current["health"] == "ready" and any(
        current[key] != service[key] for key in ("tokens", "running", "waiting")
    ):
        return None
    process = current.get("process")
    if PAUSE.exists() or read_status() != state:
        return None
    if action == "wait_clear":
        assert_npu_owned(process["pid"] if process else None)
    else:
        stop_worker(state)
    if PAUSE.exists():
        return None
    if action == "replace":
        stop_service(process, state)
    clear_orphans(state, process["pid"] if process and action != "replace" else None)
    if PAUSE.exists() or locked("run.lock"):
        return None
    return spawn_worker()


def publish(state, service, action, detail, attempts, rate):
    now = stamp()
    gpqa.write_json(RUN / "watchdog.json", {
        "checked_at": now, "pid": os.getpid(), "action": action, "detail": detail,
        "restart_attempts": attempts, "restart_limit": RETRIES,
        "service": service, "observed_tokens_per_second": rate,
    })
    counts = state.get("completed", {arm: 0 for arm in ARMS})
    verified = state.get("verified_groups", [])
    restored = state.get("phase") in {"reporting", "complete"}
    budget = RUN / "tokenizer-budget.json"
    check = lambda done: "[x]" if done else "[ ]"
    lines = [
        "# GPQA Diamond：α=5 泛化验证进度", "",
        f"更新时间（UTC）：{now}。已落盘 **{sum(counts.values())}/396** 条。", "",
        f"- {check(True)} 冻结 198 题、选项顺序、两组请求、权重指纹",
        f"- {check(budget.exists())} 用实际 tokenizer 检查 198 题的上下文预算",
    ]
    for arm, label in (("w4a8", "未编辑 Attention 部分 W4A8"), ("alpha5", "编辑后 α=5")):
        first = state.get("first_wave", {}).get(arm, 0)
        lines.append(f"- {check(arm in verified)} {label}：**{counts[arm]}/198**，"
                     f"首 16 份结果的协议、模型身份和 token 字段校验：{first}/16")
    lines += [
        f"- {check(restored)} 恢复 9000 未编辑服务并核对模型身份",
        f"- {check(action == 'complete')} 收齐 198 对并输出统计报告",
        "", f"监视器：**{detail}**。自动恢复已使用 {attempts}/{RETRIES} 次。",
    ]
    if service["health"] == "ready":
        lines.append(f"运行中 {service['running']} 条，排队 {service['waiting']} 条。")
    if rate is not None and rate > 0 and action == "healthy":
        lines.append(f"近期生成速率约 {rate:.0f} tokens/s。")
        arm = state.get("active_group")
        if arm in ARMS and 16 <= counts[arm] < gpqa.SAMPLES:
            persisted = state["completed_tokens"][arm]
            approximate = (gpqa.SAMPLES - counts[arm]) * (persisted / counts[arm]) / rate
            lines.append(f"按已完成题的平均长度粗估，本组剩余约 {approximate / 3600:.1f} 小时；"
                         "长题可能让实际耗时更久。")
    lines += [
        "", "两题含重复的错误选项，保留原题；最终报告会补算剔除这两题的结果。",
        "", "[运行状态](status.json) · [监视器](watchdog.json) · [冻结清单](manifest.json)"
        + (" · [评测报告](REPORT.md)" if action == "complete" else ""),
        "",
    ]
    gpqa.replace(RUN / "PLAN.md", "\n".join(lines).encode())


def supervise():
    saved = RUN / "watchdog.json"
    attempts = gpqa.read_json(saved).get("restart_attempts", 0) if saved.exists() else 0
    child = None
    if not read_status() and not locked("run.lock") and not PAUSE.exists():
        child = spawn_worker()
        log(f"started GPQA runner PID {child.pid}")
    last_retry = 0
    activity = outage = None
    recent = []
    changed_at = offline_at = time.monotonic()
    previous_message = None
    while True:
        if child is not None and child.poll() is not None:
            child = None
        state = read_status()
        worker_locked = locked("run.lock")
        service = inspect_service(state)
        now = time.monotonic()
        signature = state.get("phase"), state.get("active_group"), state.get("completed"), \
            service.get("process"), service.get("tokens")
        if activity != signature or service["health"] != "ready":
            activity, changed_at = signature, now
        fault = service["health"], service.get("process")
        if outage != fault:
            outage, offline_at = fault, now
            recent.clear()
        rate = None
        if service["health"] == "ready":
            recent = (recent + [(now, service["tokens"])])[-5:]
            if len(recent) >= 2:
                rate = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0])
        action, detail = choose_action(state, service, worker_locked, now - changed_at, now - offline_at)
        if action in {"replace", "resume", "wait_clear"}:
            if child is not None and not worker_locked:
                action, detail = "observing", "调度器正在启动"
            elif action != "wait_clear" and attempts >= RETRIES:
                action, detail = "blocked", "已用完 3 次自动恢复，等待人工检查"
            elif now - last_retry < 90:
                action, detail = "cooldown", "恢复冷却中，稍后复查"
            else:
                is_retry = action != "wait_clear"
                try:
                    child = recover(state, service, action)
                    if child is None:
                        action, detail = "observing", "状态已变化，下一轮复核"
                    else:
                        attempts += is_retry
                        last_retry = now
                        action, detail = "restarted", f"已启动续跑调度器 PID {child.pid}"
                except Waiting as exc:
                    action, detail = "waiting", str(exc)
                except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                    attempts += is_retry
                    last_retry = now
                    action, detail = "recovery_error", f"未能安全恢复：{exc}"
        publish(state, service, action, detail, attempts, rate)
        if previous_message != (action, detail):
            log(f"{action}: {detail}")
            previous_message = (action, detail)
        if action == "complete":
            return
        time.sleep(POLL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the frozen inputs and live budget")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--pause", action="store_true", help="pause automatic recovery")
    mode.add_argument("--resume", action="store_true", help="re-enable automatic recovery")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if not (args.pause or args.resume):
        configure_service()
    if args.pause:
        PAUSE.touch()
    elif args.resume:
        PAUSE.unlink(missing_ok=True)
    elif args.check:
        with lock_file("watchdog.lock"):
            rows, _ = prepare()
            service = checked_service(read_status().get("tracked_service_processes", {}))
            if service is None:
                raise Conflict("no live service for tokenizer preflight")
            counts = gpqa.token_budget(URL, rows)
            if service != live_identity(service["pid"], service["checkpoint"]):
                raise Conflict("service identity changed during preflight")
            log(f"preflight passed: {len(rows)} prompts, {min(counts.values())}–{max(counts.values())} "
                f"tokens, generation cap {gpqa.REQUEST['max_tokens']}, checkpoint {service['checkpoint']}")
    elif args.worker:
        with lock_file("run.lock"):
            run_worker(*prepare())
    else:
        with lock_file("watchdog.lock"):
            prepare()
            supervise()


if __name__ == "__main__":
    main()
