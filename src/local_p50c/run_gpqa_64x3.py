#!/usr/bin/env python3
"""Run three-seed GPQA Diamond baseline/alpha5 evaluation with 64 workers."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time


TOOLS = Path(__file__).resolve().parent
WORK = TOOLS.parents[2]
RUN = WORK / "overthinking-runs/20261210-gpqa-diamond-alpha5-64x3"
SOURCE_RUN = WORK / "overthinking-runs/20261210-gpqa-diamond-alpha5"
AIME24 = WORK / "overthinking-runs/20261210-aime24-alpha5-32"
sys.path.insert(0, str(TOOLS))
import run_aime26_quick as runner
import run_gpqa_eval as service
import validate_edit_aime as common
import validate_edit_gpqa as gpqa


URL = "http://127.0.0.1:9000"
ARMS = ("w4a8", "alpha5")
SEEDS = (7001, 7002, 7003)
WORKERS = 64
TOTAL = gpqa.SAMPLES * len(SEEDS)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message):
    print(f"{stamp()} {message}", flush=True)


def wait_for_aime24():
    while True:
        path = AIME24 / "status.json"
        if path.exists():
            status = gpqa.read_json(path)
            if (
                status.get("phase") == "complete"
                and status.get("completed") == {"w4a8": 90, "alpha5": 90}
                and status.get("service_stopped") is True
            ):
                log("AIME 2024 complete; starting GPQA Diamond with 64 workers")
                return
        time.sleep(5)


def freeze_rows():
    source = gpqa.read_json(SOURCE_RUN / "questions.json")
    if len(source) != gpqa.SAMPLES:
        raise RuntimeError("source GPQA question count changed")
    rows = {row["record_id"]: row for row in source}
    if (
        len(rows) != gpqa.SAMPLES
        or list(rows) != sorted(rows)
        or gpqa.sha256((SOURCE_RUN / "questions.json").read_bytes())
        != gpqa.read_json(SOURCE_RUN / "manifest.json")["questions_sha256"]
    ):
        raise RuntimeError("source GPQA frozen dataset failed validation")
    path = RUN / "questions.json"
    if path.exists() and gpqa.read_json(path) != source:
        raise RuntimeError("dedicated GPQA frozen dataset changed")
    if not path.exists():
        gpqa.write_json(path, source)
    return rows


def request_body(row, seed):
    return gpqa.request_body(row) | {"seed": seed}


def request_hash(body):
    return gpqa.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    )


def record_path(arm, qid, seed):
    return RUN / "collections" / arm / f"question-{qid}-seed-{seed}.json"


def load_records(arm, rows, manifest):
    folder = RUN / "collections" / arm
    expected_paths = {
        record_path(arm, qid, seed): (qid, seed) for seed in SEEDS for qid in rows
    }
    records = {}
    epochs = {}
    for path in sorted(folder.glob("question-*.json")):
        key = expected_paths.get(path)
        if key is None or key in records:
            raise RuntimeError(f"unexpected or duplicate GPQA record: {path}")
        qid, seed = key
        row = rows[qid]
        record = gpqa.read_json(path)
        epoch = record["service_epoch"]
        if epoch not in epochs:
            identity = gpqa.read_json(folder / "epochs" / f"{epoch}.json")
            if (
                gpqa.fingerprint(identity) != epoch
                or identity["checkpoint"] != manifest["models"][arm]["checkpoint"]
            ):
                raise RuntimeError(f"invalid service epoch: {path}")
            epochs[epoch] = identity
        body = request_body(row, seed)
        if (
            record["arm"] != arm
            or record["record_id"] != qid
            or record["seed"] != seed
            or record["dataset_sha256"] != manifest["dataset_sha256"]
            or record["checkpoint"] != manifest["models"][arm]["checkpoint"]
            or record["request"] != body
            or record["request_sha256"] != request_hash(body)
            or record["expected_answer"] != row["gold"]
            or record["metrics"] != gpqa.grade(record["response"], row)
        ):
            raise RuntimeError(f"GPQA record failed validation: {path}")
        records[key] = record
    return records


def collect_one(arm, row, seed, manifest, identity, epoch):
    qid = row["record_id"]
    path = record_path(arm, qid, seed)
    if path.exists():
        return path
    body = request_body(row, seed)
    started = stamp()
    monotonic = time.monotonic()
    payload = common.request_json(URL + "/v1/chat/completions", body, timeout=24000)
    response = gpqa.unpack_completion(payload)
    metrics = gpqa.grade(response, row)
    if service.live_identity(identity["pid"], identity["checkpoint"]) != identity:
        raise RuntimeError(f"service identity changed while collecting {qid} seed {seed}")
    expected_prompt = manifest["prompt_tokens"][qid]
    if response["usage"]["prompt_tokens"] != expected_prompt:
        raise RuntimeError(f"prompt token count changed for {qid}")
    if path.exists():
        raise RuntimeError(f"refusing to overwrite GPQA record: {path}")
    gpqa.write_json(path, {
        "arm": arm,
        "record_id": qid,
        "seed": seed,
        "dataset_sha256": manifest["dataset_sha256"],
        "checkpoint": identity["checkpoint"],
        "service_epoch": epoch,
        "started_at": started,
        "verified_at": stamp(),
        "duration_seconds": round(time.monotonic() - monotonic, 3),
        "request_sha256": request_hash(body),
        "request": body,
        "expected_answer": row["gold"],
        "response": response,
        "metrics": metrics,
    })
    return path


def write_status(phase, arm=None, completed=None, **extra):
    path = RUN / "status.json"
    previous = gpqa.read_json(path) if path.exists() else {}
    counts = previous.get("completed", {name: 0 for name in ARMS})
    if completed:
        counts.update(completed)
    gpqa.write_json(path, {
        "started_at": previous.get("started_at", stamp()),
        "updated_at": stamp(),
        "phase": phase,
        "active_group": arm,
        "workers": WORKERS,
        "seeds": list(SEEDS),
        "total_per_group": TOTAL,
        "completed": counts,
        **extra,
    })


def wait_for_devices():
    clear_since = None
    last_error = None
    while True:
        try:
            service.assert_npu_owned(None, require_workers=False)
        except service.Waiting as exc:
            clear_since = None
            error = str(exc)
            write_status("waiting_for_npus", error=error)
            if error != last_error:
                log(f"waiting for external NPU task: {error}")
                last_error = error
            time.sleep(30)
            continue
        if clear_since is None:
            clear_since = time.monotonic()
            write_status("npu_release_settle")
            log("all external NPU clients exited; waiting 60 seconds for contexts to settle")
        if time.monotonic() - clear_since >= 60:
            return
        time.sleep(10)


def collect_arm(arm, rows, manifest, identity):
    folder = RUN / "collections" / arm
    (folder / "epochs").mkdir(parents=True, exist_ok=True)
    epoch = gpqa.fingerprint(identity)
    gpqa.write_json(folder / "epochs" / f"{epoch}.json", identity)
    records = load_records(arm, rows, manifest)
    pending = [
        (rows[qid], seed) for seed in SEEDS for qid in rows if (qid, seed) not in records
    ]
    log(f"{arm}: {len(records)}/{TOTAL} cached, {len(pending)} pending")
    if pending:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {
                pool.submit(collect_one, arm, row, seed, manifest, identity, epoch):
                (row["record_id"], seed)
                for row, seed in pending
            }
            for future in as_completed(futures):
                future.result()
                qid, seed = futures[future]
                records[(qid, seed)] = gpqa.read_json(record_path(arm, qid, seed))
                write_status("collecting", arm, {arm: len(records)}, service_identity=identity)
                log(f"{arm}: {len(records)}/{TOTAL} persisted")
    records = load_records(arm, rows, manifest)
    if (
        len(records) != TOTAL
        or service.live_identity(identity["pid"], identity["checkpoint"]) != identity
    ):
        raise RuntimeError(f"{arm} collection or service identity is incomplete")
    return records


def rotate(arm, checkpoint, models, tracked):
    current = service.checked_service(tracked)
    if current:
        tracked[str(current["pid"])] = service.process_identity(
            current["pid"], current["checkpoint"]
        )

    def transition(phase, **extra):
        write_status(
            phase,
            arm,
            checkpoint=checkpoint,
            service_pid=extra.get("service_pid"),
        )

    pid = service.sweep.rotate(
        arm, checkpoint, {model["checkpoint"] for model in models.values()}, transition
    )
    identity = service.live_identity(pid, checkpoint)
    tracked[str(pid)] = service.process_identity(pid, checkpoint)
    return identity


def metrics(records, keys):
    selected = [records[key]["metrics"] for key in keys]
    tokens = [item["completion_tokens"] for item in selected]
    correct = sum(item["correct"] for item in selected)
    return {
        "samples": len(selected),
        "correct": correct,
        "accuracy": correct / len(selected),
        "mean_tokens": statistics.fmean(tokens),
        "p50_tokens": runner.percentile(tokens, 0.50),
        "p90_tokens": runner.percentile(tokens, 0.90),
        "p95_tokens": runner.percentile(tokens, 0.95),
        "length_finish": sum(item["length_finish"] for item in selected),
        "unparseable": sum(item["unparseable"] for item in selected),
    }


def pair_metrics(records, keys):
    deltas = [
        records["alpha5"][key]["metrics"]["completion_tokens"]
        - records["w4a8"][key]["metrics"]["completion_tokens"]
        for key in keys
    ]
    baseline = sum(records["w4a8"][key]["metrics"]["completion_tokens"] for key in keys)
    gained = sum(
        not records["w4a8"][key]["metrics"]["correct"]
        and records["alpha5"][key]["metrics"]["correct"] for key in keys
    )
    lost = sum(
        records["w4a8"][key]["metrics"]["correct"]
        and not records["alpha5"][key]["metrics"]["correct"] for key in keys
    )
    return {
        "samples": len(keys),
        "mean_token_delta": statistics.fmean(deltas),
        "token_delta_percent": 100 * sum(deltas) / baseline,
        "accuracy_delta_pp": 100 * (gained - lost) / len(keys),
        "wrong_to_right": gained,
        "right_to_wrong": lost,
        "shorter": sum(delta < 0 for delta in deltas),
        "same": sum(delta == 0 for delta in deltas),
        "longer": sum(delta > 0 for delta in deltas),
    }


def report(manifest, rows, records):
    all_keys = [(qid, seed) for seed in SEEDS for qid in rows]
    arms = {arm: metrics(records[arm], all_keys) for arm in ARMS}
    paired = pair_metrics(records, all_keys)
    by_seed = {}
    for seed in SEEDS:
        keys = [(qid, seed) for qid in rows]
        by_seed[str(seed)] = {
            "arms": {arm: metrics(records[arm], keys) for arm in ARMS},
            "paired": pair_metrics(records, keys),
        }
    by_domain = {}
    for domain in gpqa.DOMAINS:
        keys = [(qid, seed) for seed in SEEDS for qid, row in rows.items()
                if row["domain"] == domain]
        by_domain[domain] = {
            "arms": {arm: metrics(records[arm], keys) for arm in ARMS},
            "paired": pair_metrics(records, keys),
        }
    output = {
        "manifest_sha256": gpqa.fingerprint(manifest),
        "arms": arms,
        "paired": paired,
        "by_seed": by_seed,
        "by_domain": by_domain,
    }
    gpqa.write_json(RUN / "report.json", output)

    csv_output = io.StringIO(newline="")
    fields = [
        "record_id", "seed", "domain", "gold", "w4a8_answer", "alpha5_answer",
        "w4a8_correct", "alpha5_correct", "w4a8_tokens", "alpha5_tokens", "token_delta",
    ]
    writer = csv.DictWriter(csv_output, fieldnames=fields)
    writer.writeheader()
    for qid, seed in all_keys:
        base = records["w4a8"][(qid, seed)]["metrics"]
        edit = records["alpha5"][(qid, seed)]["metrics"]
        writer.writerow({
            "record_id": qid,
            "seed": seed,
            "domain": rows[qid]["domain"],
            "gold": rows[qid]["gold"],
            "w4a8_answer": base["answer"],
            "alpha5_answer": edit["answer"],
            "w4a8_correct": base["correct"],
            "alpha5_correct": edit["correct"],
            "w4a8_tokens": base["completion_tokens"],
            "alpha5_tokens": edit["completion_tokens"],
            "token_delta": edit["completion_tokens"] - base["completion_tokens"],
        })
    gpqa.replace(RUN / "paired.csv", csv_output.getvalue().encode())

    lines = [
        "# GPQA Diamond：未编辑 W4A8 vs α=5（三 seed）",
        "",
        "198 题 × seeds 7001/7002/7003，每组 594 条；两组请求与加速配置完全一致。",
        "",
        "| 组别 | 正确 | 准确率 | 平均 token | P50 | P90 | P95 | 触顶 | 无法解析 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in (("w4a8", "未编辑 W4A8"), ("alpha5", "编辑后 α=5")):
        item = arms[arm]
        lines.append(
            f"| {label} | {item['correct']}/{item['samples']} | {item['accuracy']:.2%} | "
            f"{item['mean_tokens']:.1f} | {item['p50_tokens']:.0f} | "
            f"{item['p90_tokens']:.0f} | {item['p95_tokens']:.0f} | "
            f"{item['length_finish']} | {item['unparseable']} |"
        )
    lines += [
        "",
        f"α=5 − 未编辑：平均 **{paired['mean_token_delta']:+.1f} tokens**"
        f"（{paired['token_delta_percent']:+.2f}%），准确率 "
        f"**{paired['accuracy_delta_pp']:+.2f} 个百分点**；更短 {paired['shorter']} 条，"
        f"更长 {paired['longer']} 条；错→对 {paired['wrong_to_right']}，"
        f"对→错 {paired['right_to_wrong']}。",
        "",
        "| Seed | 正确（未编辑 → α=5） | 平均 token（未编辑 → α=5） | token 差 | 准确率差 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        item = by_seed[str(seed)]
        base, edit, pair = item["arms"]["w4a8"], item["arms"]["alpha5"], item["paired"]
        lines.append(
            f"| {seed} | {base['correct']} → {edit['correct']} | "
            f"{base['mean_tokens']:.1f} → {edit['mean_tokens']:.1f} | "
            f"{pair['mean_token_delta']:+.1f} | {pair['accuracy_delta_pp']:+.2f} |"
        )
    lines += [
        "",
        "| 学科 | 样本 | 正确（未编辑 → α=5） | token 差 | 准确率差 |",
        "|---|---:|---:|---:|---:|",
    ]
    for domain, item in by_domain.items():
        base, edit, pair = item["arms"]["w4a8"], item["arms"]["alpha5"], item["paired"]
        lines.append(
            f"| {domain} | {pair['samples']} | {base['correct']} → {edit['correct']} | "
            f"{pair['mean_token_delta']:+.1f} | {pair['accuracy_delta_pp']:+.2f} |"
        )
    lines += ["", "[逐条配对 CSV](paired.csv) · [完整指标 JSON](report.json)", ""]
    gpqa.replace(RUN / "REPORT.md", "\n".join(lines).encode())


def prepare(rows):
    models = service.checkpoints(verify_bytes=not (RUN / "manifest.json").exists())
    launch = gpqa.read_json(AIME24 / "launch.json")
    if (
        "--enforce-eager" in launch["argv"]
        or not any(arg == "--speculative-config" for arg in launch["argv"])
        or not any(arg == "--compilation-config" for arg in launch["argv"])
    ):
        raise RuntimeError("AIME24 accelerated launch configuration changed")
    prompt_tokens = None
    manifest = {
        "dataset_sha256": gpqa.sha256((RUN / "questions.json").read_bytes()),
        "source_dataset_sha256": gpqa.sha256((SOURCE_RUN / "questions.json").read_bytes()),
        "seeds": list(SEEDS),
        "workers": WORKERS,
        "samples_per_arm": TOTAL,
        "request": {**gpqa.REQUEST, "seed": list(SEEDS)},
        "request_sha256": {
            str(seed): {qid: request_hash(request_body(row, seed)) for qid, row in rows.items()}
            for seed in SEEDS
        },
        "models": models,
        "launch_sha256": gpqa.fingerprint(launch),
        "prompt_tokens": prompt_tokens,
    }
    return manifest, launch


def main():
    os.environ.pop("LD_PRELOAD", None)
    service.configure_service()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_status("queued_after_aime24")
        wait_for_aime24()
        rows = freeze_rows()
        manifest, launch = prepare(rows)
        launch_path = RUN / "launch.json"
        if launch_path.exists() and gpqa.read_json(launch_path) != launch:
            raise RuntimeError("dedicated GPQA launch configuration changed")
        gpqa.write_json(launch_path, launch)
        runner.select_launch(launch, RUN, RUN)
        tracked = {}
        identity = None
        for attempt in range(4):
            wait_for_devices()
            try:
                identity = rotate(
                    "w4a8",
                    manifest["models"]["w4a8"]["checkpoint"],
                    manifest["models"],
                    tracked,
                )
                break
            except RuntimeError as exc:
                if attempt == 3:
                    raise
                write_status(
                    "startup_retry",
                    "w4a8",
                    restart_attempts=attempt + 1,
                    restart_limit=3,
                    error=str(exc),
                )
                log(f"w4a8 startup failed; retry {attempt + 1}/3 after resource recheck: {exc}")
                time.sleep(60)
        if identity is None:
            raise RuntimeError("w4a8 service did not produce a verified identity")
        prompt_tokens = gpqa.token_budget(URL, rows)
        manifest["prompt_tokens"] = prompt_tokens
        manifest_path = RUN / "manifest.json"
        if manifest_path.exists() and gpqa.read_json(manifest_path) != manifest:
            raise RuntimeError("dedicated GPQA manifest changed")
        gpqa.write_json(manifest_path, manifest)
        records = {}
        for arm in ARMS:
            if arm != "w4a8":
                identity = rotate(
                    arm, manifest["models"][arm]["checkpoint"], manifest["models"], tracked
                )
            write_status("collecting", arm, service_identity=identity)
            records[arm] = collect_arm(arm, rows, manifest, identity)
            write_status("arm_complete", arm, {arm: TOTAL}, service_identity=identity)
        report(manifest, rows, records)
        runner.stop_service(identity)
        write_status(
            "complete",
            completed={arm: TOTAL for arm in ARMS},
            report=str(RUN / "REPORT.md"),
            service_stopped=True,
        )
        log("GPQA 64x3 complete; service stopped")


if __name__ == "__main__":
    main()
