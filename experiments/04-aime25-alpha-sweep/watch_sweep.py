#!/usr/bin/env python3
"""Watch this AIME sweep and resume missing requests after an interruption."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

import run_sweep as sweep
from update_progress import render, runner_alive


RUN = sweep.RUN
STATE = RUN / "watchdog.json"
PAUSE = RUN / "watchdog.pause"
POLL = 30
OFFLINE = 120
STALL = 480
STARTUP = 3600
RETRY_DELAY = 90
MAX_RETRIES = 3
TRANSITION = {"stopping", "starting"}
COLLECTION = {"collecting", "draining_after_error"}
OPENER = build_opener(ProxyHandler({}))


@dataclass
class Service:
    health: str
    detail: str
    pid: int | None = None
    model: str | None = None
    running: int | None = None
    waiting: int | None = None
    tokens: int | None = None


def runner_locked():
    with (RUN / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def recognized(state):
    return {
        state.get("service_pid"): state.get("checkpoint"),
        state.get("previous_pid"): state.get("previous_model"),
    }


def probe(manifest, state):
    servers = sweep.service_processes()
    if not servers:
        with socket.socket() as conn:
            conn.settimeout(2)
            occupied = conn.connect_ex(("127.0.0.1", 9000)) == 0
        return (Service("conflict", "9000 被未识别的服务占用") if occupied
                else Service("absent", "9000 尚无服务"))
    if len(servers) != 1:
        return Service("conflict", "存在多个 9000 服务进程")
    pid, command = next(iter(servers.items()))
    model = command[2]
    expected = sweep.LAUNCH["argv"]
    allowed = {k["checkpoint"] for k in manifest["models"].values()}
    try:
        own_group = os.getpgid(pid) == pid
    except ProcessLookupError:
        return Service("absent", "服务进程刚退出")
    if (not own_group or model not in allowed
            or command != expected[:2] + [model] + expected[3:]):
        return Service("conflict", "9000 服务的启动参数不属于本轮计划", pid, model)
    if recognized(state).get(pid) != model:
        return Service("unverified", "服务参数匹配，但未在本轮状态中确认进程归属", pid, model)
    try:
        root = sweep.model_root()
    except HTTPError as exc:
        return Service("offline", f"服务接口 HTTP {exc.code}", pid, model)
    except OSError as exc:
        return Service("offline", f"服务无响应：{exc}", pid, model)
    except (RuntimeError, ValueError, KeyError) as exc:
        return Service("conflict", f"模型身份异常：{exc}", pid, model)
    if root != model:
        return Service("conflict", "接口返回的模型与进程启动参数不同", pid, model)
    try:
        with OPENER.open(sweep.URL + "/metrics", timeout=5) as response:
            text = response.read().decode()
        counts = []
        for name in ("num_requests_running", "num_requests_waiting", "generation_tokens_total"):
            entries = re.findall(rf"^vllm:{name}\{{[^}}]+\}}\s+(\S+)", text, re.M)
            if len(entries) != 16:
                raise ValueError(f"{name}: {len(entries)}/16")
            counts.append(int(sum(map(float, entries))))
    except (OSError, ValueError, OverflowError) as exc:
        return Service("metrics_unavailable", f"服务在线，活动指标不可用：{exc}", pid, model)
    return Service("ready", "模型身份与 16 个引擎指标正常", pid, model, *counts)


def decision(state, service, locked, unhealthy_for, still_for, phase_age):
    phase = state["phase"]
    if phase == "complete":
        return "complete", "六组已完成"
    if service.health in {"conflict", "unverified"}:
        if locked and phase in TRANSITION:
            return "transition", "调度器正在切换服务"
        return "blocked", service.detail
    if locked and phase in TRANSITION:
        return "transition", "调度器正在停服或加载权重"
    if service.health == "metrics_unavailable":
        return "degraded", service.detail
    if service.health in {"absent", "offline"}:
        if phase == "starting" and phase_age < STARTUP and service.health == "offline":
            return "transition", "调度器已退出，等待已启动的模型完成加载"
        if unhealthy_for < OFFLINE:
            return "observing", service.detail
        return ("replace" if service.pid else "resume"), "服务持续不可用"
    busy = service.running + service.waiting
    if locked and phase in COLLECTION and service.model != state["checkpoint"]:
        return "blocked", "运行中的评测与 9000 权重不一致"
    if phase in COLLECTION and still_for >= STALL:
        return ("replace" if busy else "resume"), "连续 8 分钟无生成进展且无新样本"
    if locked:
        return "healthy", "调度器正常，长题可继续生成" if busy else "调度器和服务正常"
    if busy:
        return "draining", "调度器已退出，等待在途请求结束"
    return "resume", "调度器已退出，服务空闲"


def wait_until(predicate, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        if PAUSE.exists():
            return False
        time.sleep(1)
    return predicate()


def stop_runner(pid):
    if not runner_alive(pid):
        return not runner_locked()
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    return wait_until(lambda: not runner_locked(), 20)


def group_members(pgid):
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                status, _, group, *_ = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                if status not in ("Z", "X") and int(group) == pgid:
                    yield (entry / "cmdline").read_bytes()
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                continue


def stop_orphans(state, keep):
    for pgid in recognized(state):
        if type(pgid) is not int or pgid <= 1 or pgid == keep:
            continue
        members = list(group_members(pgid))
        if not members:
            continue
        if not all(
            c.startswith((b"VLLM::EngineCore", b"VLLM::Worker", b"VLLM::DPCoordinator"))
            or b"multiprocessing.resource_tracker" in c for c in members
        ):
            raise RuntimeError(f"进程组 {pgid} 仍有无法确认归属的进程")
        if PAUSE.exists():
            raise RuntimeError("监视器已暂停")
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        if not wait_until(lambda: not sweep.group_alive(pgid), 40):
            raise RuntimeError(f"旧引擎进程组 {pgid} 未退出")


def recover(manifest, state, target, action, locked):
    if PAUSE.exists() or sweep.read(RUN / "status.json") != state:
        return None
    fresh = probe(manifest, state)
    if fresh != target or runner_locked() != locked or PAUSE.exists():
        return None
    if locked and not stop_runner(state["pid"]):
        raise RuntimeError("未能安全结束原调度器")
    if PAUSE.exists():
        return None
    if action == "replace":
        pid = target.pid
        command = sweep.service_processes().get(pid)
        if command and command[2] == recognized(state).get(pid) and os.getpgid(pid) == pid:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if not wait_until(lambda: not sweep.group_alive(pid), 45):
                raise RuntimeError(f"旧服务进程组 {pid} 未退出")
    stop_orphans(state, target.pid if action == "resume" else None)
    if PAUSE.exists() or runner_locked():
        return None
    with (RUN / "sweep.log").open("ab", buffering=0) as out:
        return subprocess.Popen(
            [sweep.PY, "-B", "-u", str(RUN / "run_sweep.py")],
            cwd=RUN, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def publish(manifest, state, service, health, detail, retries, last_retry):
    sweep.write_json(STATE, {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "watchdog_pid": os.getpid(),
        "health": health,
        "detail": detail,
        "stage": state["active_group"],
        "scheduler_pid": state["pid"],
        "service": vars(service),
        "restart_attempts": retries,
        "restart_limit": MAX_RETRIES,
        "last_retry_epoch": last_retry,
    })
    page, _ = render(manifest, state)
    page += f"\n监视器：**{detail}**。自动恢复尝试 {retries}/{MAX_RETRIES} 次。\n"
    if service.health == "ready":
        page += f"服务运行中 {service.running} 条，排队 {service.waiting} 条。\n"
    page += "\n[监视器最近一次探测](watchdog.json)\n"
    output = RUN / "PLAN.md"
    if not output.exists() or output.read_text(encoding="utf-8") != page:
        temp = RUN / "PLAN.watchdog.tmp"
        temp.write_text(page, encoding="utf-8")
        temp.replace(output)


def watch(manifest):
    previous = sweep.read(STATE) if STATE.exists() else {}
    retries = previous.get("restart_attempts", 0)
    last_retry = previous.get("last_retry_epoch", 0)
    activity = outage = None
    changed_at = offline_at = time.monotonic()
    child = None
    previous_message = None
    while True:
        if child is not None and child.poll() is not None:
            child = None
        state = sweep.read(RUN / "status.json")
        locked = runner_locked()
        service = probe(manifest, state)
        now = time.monotonic()
        signature = (state["pid"], state["active_group"], state["phase"],
                     state["completed_requests"], service.pid, service.tokens)
        if activity != signature or service.health != "ready":
            activity, changed_at = signature, now
        error = (service.health, service.pid, state["active_group"], state["phase"])
        if outage != error:
            outage, offline_at = error, now
        phase_age = time.time() - datetime.fromisoformat(state["updated_at"]).timestamp()
        action, detail = decision(state, service, locked, now - offline_at, now - changed_at,
                                  phase_age)
        if PAUSE.exists() and action != "complete":
            action, detail = "paused", "已暂停自动恢复"
        elif action in {"replace", "resume"}:
            if retries >= MAX_RETRIES:
                action, detail = "blocked", "已用完自动恢复次数，需人工检查"
            elif time.time() - last_retry < RETRY_DELAY:
                action, detail = "cooldown", "恢复冷却中，稍后重试"
            else:
                publish(manifest, state, service, "recovering", detail, retries, last_retry)
                try:
                    child = recover(manifest, state, service, action, locked)
                    if child is None:
                        action, detail = "observing", "状态已变化，下一轮复核"
                    else:
                        action, detail = "restarted", f"已启动续跑，调度器 PID {child.pid}"
                        retries += 1
                        last_retry = time.time()
                except (OSError, RuntimeError) as exc:
                    retries += 1
                    last_retry = time.time()
                    action, detail = "recovery_error", f"本次未能安全恢复：{exc}"
        publish(manifest, state, service, action, detail, retries, last_retry)
        if previous_message != (action, detail):
            sweep.log(f"{action}: {detail}")
            previous_message = (action, detail)
        if action == "complete":
            return
        time.sleep(POLL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pause", action="store_true", help="disable automatic recovery")
    mode.add_argument("--resume", action="store_true", help="re-enable automatic recovery")
    mode.add_argument("--check", action="store_true", help="probe once without changing anything")
    args = parser.parse_args()
    if args.pause:
        PAUSE.touch()
    elif args.resume:
        PAUSE.unlink(missing_ok=True)
    else:
        sweep.LAUNCH = sweep.read(sweep.SOURCE / "launch.json")
        manifest = sweep.read(RUN / "manifest.json")
        if args.check:
            print(probe(manifest, sweep.read(RUN / "status.json")))
        else:
            with (RUN / "watchdog.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                watch(manifest)
