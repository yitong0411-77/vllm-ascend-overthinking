#!/usr/bin/env python3
"""Run the post-final-RMSNorm GPQA alpha sweep with a reused baseline."""

import csv
import fcntl
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time


RUN = Path(__file__).resolve().parent
WORK = RUN.parents[1]
TOOLS = WORK / "vllm-ascend-yt/tools/overthinking"
BASELINE_RUN = WORK / "overthinking-runs/20261210-gpqa-diamond-alpha5-64x3"
sys.path.insert(0, str(TOOLS))

import run_gpqa_64x3 as core  # noqa: E402


EDIT_ARMS = (
    "alpha0p25", "alpha0p5", "alpha0p75", "alpha1",
    "alpha2", "alpha3", "alpha4", "alpha5", "alpha6",
)
ARMS = ("w4a8",) + EDIT_ARMS
TOTAL = core.TOTAL


def configure_core():
    core.RUN = RUN
    core.ARMS = ARMS


def ensure_baseline_link():
    collections = RUN / "collections"
    collections.mkdir(parents=True, exist_ok=True)
    link = collections / "w4a8"
    target = BASELINE_RUN / "collections/w4a8"
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError(f"baseline link changed: {link}")
    elif link.exists():
        raise RuntimeError(f"baseline path is not a symlink: {link}")
    else:
        link.symlink_to(target, target_is_directory=True)


def checkpoint_models():
    old = core.gpqa.read_json(BASELINE_RUN / "manifest.json")
    batch = core.gpqa.read_json(RUN / "weights-manifest.json")
    models = {"w4a8": old["models"]["w4a8"]}
    base = Path(batch["base_checkpoint"])
    base_index = base / "model.safetensors.index.json"
    index_hash = core.gpqa.sha256(base_index.read_bytes())
    if index_hash != models["w4a8"]["index_sha256"]:
        raise RuntimeError("baseline checkpoint index changed")
    for item in batch["variants"]:
        arm = item["arm"]
        path = Path(item["checkpoint"])
        integrity_path = path / "edit_integrity.json"
        integrity = core.gpqa.read_json(integrity_path)
        affected = integrity["output_affected_shard_sha256"]
        if (
            arm not in EDIT_ARMS
            or core.gpqa.sha256(integrity_path.read_bytes())
            != item["integrity_sha256"]
            or integrity["method"]
            != "post_final_rmsnorm_bounded_log1p_frozen_columns_rank1"
            or float(integrity["alpha"]) != float(item["alpha"])
            or integrity["checkpoint"] != str(base)
            or integrity["identity"]["n_targets"] != 5
            or integrity["identity"]["n_columns"] != 464
            or set(affected) != set(integrity["affected_shards"])
        ):
            raise RuntimeError(f"invalid postnorm edit identity: {arm}")
        index = path / "model.safetensors.index.json"
        if core.gpqa.sha256(index.read_bytes()) != index_hash:
            raise RuntimeError(f"checkpoint index changed: {arm}")
        shards = set(core.gpqa.read_json(index)["weight_map"].values())
        if not set(affected) <= shards:
            raise RuntimeError(f"affected shard absent from index: {arm}")
        for name in shards - set(affected):
            if (path / name).resolve() != (base / name).resolve():
                raise RuntimeError(f"{arm} does not share unedited shard {name}")
        for name in affected:
            if (path / name).resolve() == (base / name).resolve():
                raise RuntimeError(f"{arm} edited shard aliases baseline: {name}")
        models[arm] = {
            "checkpoint": str(path),
            "alpha": item["alpha"],
            "integrity_sha256": item["integrity_sha256"],
            "index_sha256": index_hash,
            "edited_shard_sha256": affected,
        }
    if tuple(models) != ARMS:
        raise RuntimeError(f"unexpected model order: {tuple(models)}")
    return models


def prepare(rows):
    old_manifest = core.gpqa.read_json(BASELINE_RUN / "manifest.json")
    launch = core.gpqa.read_json(BASELINE_RUN / "launch.json")
    if (
        "--enforce-eager" in launch["argv"]
        or "--speculative-config" not in launch["argv"]
        or "--compilation-config" not in launch["argv"]
    ):
        raise RuntimeError("accelerated launch configuration changed")
    prompt_tokens = old_manifest["prompt_tokens"]
    if set(prompt_tokens) != set(rows):
        raise RuntimeError("reused prompt-token budget is incomplete")
    models = checkpoint_models()
    manifest = {
        "schema": "postnorm-gpqa-alpha-sweep-v1",
        "dataset_sha256": core.gpqa.sha256((RUN / "questions.json").read_bytes()),
        "source_dataset_sha256": old_manifest["source_dataset_sha256"],
        "baseline_run": str(BASELINE_RUN),
        "baseline_manifest_sha256": core.gpqa.sha256(
            (BASELINE_RUN / "manifest.json").read_bytes()
        ),
        "seeds": list(core.SEEDS),
        "workers": core.WORKERS,
        "samples_per_arm": TOTAL,
        "request": old_manifest["request"],
        "request_sha256": old_manifest["request_sha256"],
        "models": models,
        "launch_sha256": core.gpqa.fingerprint(launch),
        "prompt_tokens": prompt_tokens,
    }
    for seed in core.SEEDS:
        for qid, row in rows.items():
            expected = core.request_hash(core.request_body(row, seed))
            if manifest["request_sha256"][str(seed)][qid] != expected:
                raise RuntimeError(f"request hash changed: {qid} seed {seed}")
    for path, data in ((RUN / "launch.json", launch), (RUN / "manifest.json", manifest)):
        if path.exists() and core.gpqa.read_json(path) != data:
            raise RuntimeError(f"frozen file changed: {path}")
        core.gpqa.write_json(path, data)
    return manifest, launch


def pair_metrics(records, arm, keys):
    deltas = [
        records[arm][key]["metrics"]["completion_tokens"]
        - records["w4a8"][key]["metrics"]["completion_tokens"]
        for key in keys
    ]
    baseline_tokens = sum(
        records["w4a8"][key]["metrics"]["completion_tokens"] for key in keys
    )
    gained = sum(
        not records["w4a8"][key]["metrics"]["correct"]
        and records[arm][key]["metrics"]["correct"] for key in keys
    )
    lost = sum(
        records["w4a8"][key]["metrics"]["correct"]
        and not records[arm][key]["metrics"]["correct"] for key in keys
    )
    return {
        "samples": len(keys),
        "mean_token_delta": statistics.fmean(deltas),
        "token_delta_percent": 100 * sum(deltas) / baseline_tokens,
        "accuracy_delta_pp": 100 * (gained - lost) / len(keys),
        "wrong_to_right": gained,
        "right_to_wrong": lost,
        "shorter": sum(delta < 0 for delta in deltas),
        "same": sum(delta == 0 for delta in deltas),
        "longer": sum(delta > 0 for delta in deltas),
    }


def write_pair_csv(arm, rows, records, keys):
    output = io.StringIO(newline="")
    fields = [
        "record_id", "seed", "domain", "gold", "baseline_answer",
        "edited_answer", "baseline_correct", "edited_correct",
        "baseline_tokens", "edited_tokens", "token_delta",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for qid, seed in keys:
        base = records["w4a8"][(qid, seed)]["metrics"]
        edit = records[arm][(qid, seed)]["metrics"]
        writer.writerow({
            "record_id": qid,
            "seed": seed,
            "domain": rows[qid]["domain"],
            "gold": rows[qid]["gold"],
            "baseline_answer": base["answer"],
            "edited_answer": edit["answer"],
            "baseline_correct": base["correct"],
            "edited_correct": edit["correct"],
            "baseline_tokens": base["completion_tokens"],
            "edited_tokens": edit["completion_tokens"],
            "token_delta": edit["completion_tokens"] - base["completion_tokens"],
        })
    paired = RUN / "paired"
    paired.mkdir(exist_ok=True)
    core.gpqa.replace(paired / f"{arm}.csv", output.getvalue().encode())


def report(manifest, rows, records):
    keys = [(qid, seed) for seed in core.SEEDS for qid in rows]
    arm_metrics = {arm: core.metrics(records[arm], keys) for arm in ARMS}
    paired = {arm: pair_metrics(records, arm, keys) for arm in EDIT_ARMS}
    by_seed = {}
    for arm in EDIT_ARMS:
        by_seed[arm] = {}
        for seed in core.SEEDS:
            seed_keys = [(qid, seed) for qid in rows]
            by_seed[arm][str(seed)] = {
                "baseline": core.metrics(records["w4a8"], seed_keys),
                "edited": core.metrics(records[arm], seed_keys),
                "paired": pair_metrics(records, arm, seed_keys),
            }
        write_pair_csv(arm, rows, records, keys)
    output = {
        "manifest_sha256": core.gpqa.fingerprint(manifest),
        "arms": arm_metrics,
        "paired": paired,
        "by_seed": by_seed,
    }
    core.gpqa.write_json(RUN / "report.json", output)

    lines = [
        "# GPQA Diamond：post-final-RMSNorm alpha 扫描",
        "",
        "未编辑 W4A8 复用既有 594 条；每个 alpha 均为 198 题 × 3 seeds 的新采集。",
        "",
        "| Alpha | 正确 | 准确率 | 平均 token | token 差 | token 差率 | 准确率差 | 更短/相同/更长 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base = arm_metrics["w4a8"]
    lines.append(
        f"| 未编辑 | {base['correct']}/{base['samples']} | {base['accuracy']:.2%} | "
        f"{base['mean_tokens']:.2f} | - | - | - | - |"
    )
    for arm in EDIT_ARMS:
        item, pair = arm_metrics[arm], paired[arm]
        label = str(manifest["models"][arm]["alpha"])
        lines.append(
            f"| {label} | {item['correct']}/{item['samples']} | {item['accuracy']:.2%} | "
            f"{item['mean_tokens']:.2f} | {pair['mean_token_delta']:+.2f} | "
            f"{pair['token_delta_percent']:+.2f}% | {pair['accuracy_delta_pp']:+.2f} pp | "
            f"{pair['shorter']}/{pair['same']}/{pair['longer']} |"
        )
    lines.extend(["", "## 分 Seed", ""])
    for arm in EDIT_ARMS:
        lines.extend([
            f"### alpha={manifest['models'][arm]['alpha']}",
            "",
            "| Seed | 正确（未编辑→编辑） | 平均 token（未编辑→编辑） | token 差 | 准确率差 |",
            "|---:|---:|---:|---:|---:|",
        ])
        for seed in core.SEEDS:
            item = by_seed[arm][str(seed)]
            b, e, p = item["baseline"], item["edited"], item["paired"]
            lines.append(
                f"| {seed} | {b['correct']}→{e['correct']} | "
                f"{b['mean_tokens']:.2f}→{e['mean_tokens']:.2f} | "
                f"{p['mean_token_delta']:+.2f} | {p['accuracy_delta_pp']:+.2f} pp |"
            )
        lines.append("")
    core.gpqa.replace(RUN / "REPORT.md", "\n".join(lines).encode())


def update_plan(completed, phase):
    path = RUN / "PLAN.md"
    text = path.read_text()
    text = text.replace("更新时间：准备中。", f"更新时间：{core.stamp()}；阶段：{phase}。")
    text = text.replace(
        "- [ ] 生成并校验 9 个编辑权重",
        "- [x] 生成并校验 9 个编辑权重",
    )
    for arm in EDIT_ARMS:
        alpha = arm.removeprefix("alpha").replace("p", ".")
        count = completed.get(arm, 0)
        mark = "x" if count == TOTAL else " "
        old_prefix = f"- [ ] alpha={alpha}：0/594"
        new = f"- [{mark}] alpha={alpha}：{count}/594"
        if old_prefix in text:
            text = text.replace(old_prefix, new)
        else:
            lines = text.splitlines()
            for index, line in enumerate(lines):
                if line.startswith(f"- [") and f"alpha={alpha}：" in line:
                    lines[index] = new
            text = "\n".join(lines) + "\n"
    core.gpqa.replace(path, text.encode())


def collect_with_retries(arm, rows, manifest, tracked):
    last_error = None
    for attempt in range(4):
        core.wait_for_devices()
        try:
            identity = core.rotate(
                arm, manifest["models"][arm]["checkpoint"],
                manifest["models"], tracked,
            )
            core.write_status(
                "collecting", arm, service_identity=identity,
                restart_attempts=attempt, restart_limit=3,
            )
            records = core.collect_arm(arm, rows, manifest, identity)
            return records, identity
        except Exception as exc:
            last_error = exc
            if attempt == 3:
                raise
            core.write_status(
                "runtime_retry", arm, restart_attempts=attempt + 1,
                restart_limit=3, error=str(exc),
            )
            core.log(f"{arm} failed; retry {attempt + 1}/3: {exc}")
            time.sleep(60)
    raise RuntimeError(f"{arm} failed: {last_error}")


def main():
    os.environ.pop("LD_PRELOAD", None)
    configure_core()
    core.service.configure_service()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = core.freeze_rows()
        ensure_baseline_link()
        manifest, launch = prepare(rows)
        core.runner.select_launch(launch, RUN, RUN)
        records = {"w4a8": core.load_records("w4a8", rows, manifest)}
        if len(records["w4a8"]) != TOTAL:
            raise RuntimeError("reused baseline is incomplete")
        completed = {"w4a8": TOTAL}
        completed.update({
            arm: len(core.load_records(arm, rows, manifest)) for arm in EDIT_ARMS
        })
        core.write_status("waiting_for_npus", completed=completed, baseline_reused=True)
        update_plan(completed, "waiting_for_npus")
        tracked = {}
        identity = None
        for arm in EDIT_ARMS:
            if completed[arm] == TOTAL:
                records[arm] = core.load_records(arm, rows, manifest)
                continue
            records[arm], identity = collect_with_retries(
                arm, rows, manifest, tracked
            )
            completed[arm] = TOTAL
            core.write_status(
                "arm_complete", arm, completed=completed,
                service_identity=identity, baseline_reused=True,
            )
            update_plan(completed, f"{arm}_complete")
        report(manifest, rows, records)
        if identity is not None:
            core.runner.stop_service(identity)
        core.write_status(
            "complete", completed=completed, report=str(RUN / "REPORT.md"),
            service_stopped=True, baseline_reused=True,
        )
        update_plan(completed, "complete")
        core.log("postnorm GPQA alpha sweep complete; service stopped")


if __name__ == "__main__":
    main()
