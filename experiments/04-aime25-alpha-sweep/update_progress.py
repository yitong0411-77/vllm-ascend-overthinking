#!/usr/bin/env python3
"""Render a human-readable checklist from the AIME sweep's saved state."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import time


RUN = Path(__file__).resolve().parent
LABELS = {
    "alpha3": "编辑后 W4A8，α=3",
    "alpha4": "编辑后 W4A8，α=4",
    "alpha5": "编辑后 W4A8，α=5",
    "alpha6": "编辑后 W4A8，α=6",
    "native": "原生 FP8",
    "w4a8": "未编辑 W4A8",
}
PHASES = {
    "stopping": "正在切换服务",
    "starting": "正在加载权重",
    "collecting": "正在评测",
    "draining_after_error": "请求出错，等待已发请求结束",
    "failed": "运行中断",
    "complete": "完成",
}


def read(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def runner_alive(pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return str(RUN / "run_sweep.py").encode() in args
    except (OSError, KeyError):
        return False


def render(manifest, state):
    seeds = manifest["seeds"]
    order = manifest["order"]
    finished = set(state["completed_groups"])
    phase = state["phase"]
    terminal = phase in {"failed", "complete"}
    halted = not terminal and not runner_alive(state["pid"])
    timestamp = datetime.fromisoformat(state["updated_at"]).astimezone(
        timezone(timedelta(hours=8))
    ).strftime("%m-%d %H:%M:%S")
    reused = totals = fresh = 0
    groups = []
    for label in order:
        existing = {tuple(k) for k in manifest["reused_baseline_records"].get(label, [])}
        saved = set()
        for path in (RUN / "collections" / label).glob("question-*-seed-*.json"):
            if (m := re.fullmatch(r"question-(\d+)-seed-(\d+)\.json", path.name)):
                saved.add((m[1], int(m[2])))
        counts = [sum(seed == s for _, seed in existing | saved) for s in seeds]
        step = "已完成" if label in finished else "待开始"
        if label == state["active_group"] and label not in finished:
            step = "运行进程已退出" if halted else PHASES[phase]
        groups.append((LABELS[label], step, counts, len(existing)))
        reused += len(existing)
        fresh += len(saved - existing)
        totals += sum(counts)

    per_group = state["total_requests"]
    per_seed = per_group // len(seeds)
    planned = per_group * len(order)
    edits_done = sum(k.startswith("alpha") for k in finished)
    lines = [
        "# AIME25 α 遍历：计划与进度", "",
        f"已完成编辑组 **{edits_done}/4**；全部 **{len(finished)}/{len(order)} 组**。"
        f"已落盘 **{totals}/{planned} 条**，其中复用 {reused} 条基线、本轮新增 "
        f"**{fresh}/{planned - reused} 条**。", "",
        f"调度器最近更新：{timestamp}（北京时间）。本页在进度变化时刷新。", "",
        "- [x] 核对四份 final-resid v2 编辑权重与历史基线；停止初始未编辑 W4A8 服务。",
        *[f"- [{'x' if step == '已完成' else ' '}] {label}：{step}"
          for label, step, _, _ in groups],
        f"- [{'x' if phase == 'complete' else ' '}] 汇总三 seed 的准确率、输出 token 和"
        "逐题配对差值；完成后保留未编辑 W4A8 服务。", "",
        "| 顺序 | 组别 | 状态 | " + " | ".join(f"seed {s}" for s in seeds) + " | 合计 | 复用 |",
        "|---:|---|---|" + "---:|" * (len(seeds) + 2),
    ]
    for i, (label, step, counts, cached) in enumerate(groups, start=1):
        cells = " | ".join(f"{c}/{per_seed}" for c in counts)
        lines.append(f"| {i} | {label} | {step} | {cells} | "
                     f"{sum(counts)}/{per_group} | {cached} |")
    lines += [
        "",
        "每组 30 道题、3 个 seed；16 路并发，按历史长度把长题放在前面。"
        "四个编辑组全部新采集，基线只补缺失项。各组沿用同一提示和生成配置"
        "（temperature=1、top_p=1、max_tokens=131072、n=1），全部跑完再分析。", "",
        "原生组使用 `DeepSeek-V4.1-Flash-1017` 发布权重，配置为 FP8，专家权重为 FP4。"
        "旧采集目录名里的 `bf16` 是历史误标，权重路径和复用样本保持原样。", "",
    ]
    if terminal and phase == "complete":
        lines += ["[最终对比报告](REPORT.md)", ""]
    if phase == "failed":
        lines += [f"中断原因：{state.get('error', '详见调度日志')}。", ""]
    return "\n".join(lines), terminal or halted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    manifest = read("manifest.json")
    previous = None
    while True:
        page, done = render(manifest, read("status.json"))
        if previous != page:
            temp = RUN / "PLAN.md.tmp"
            temp.write_text(page, encoding="utf-8")
            temp.replace(RUN / "PLAN.md")
            previous = page
        if done or args.once:
            break
        time.sleep(15)
