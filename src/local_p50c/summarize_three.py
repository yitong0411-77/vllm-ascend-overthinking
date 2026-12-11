#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三组(原生 / 编辑前量化 / 编辑后)AIME 同 seed 采集汇总。

每组目录由 validate_edit_aime.py collect 产出,本脚本只做只读汇总与
逐题并排对比,不重新发请求。
用法:
  python3 summarize_three.py <group_name=dir> ... --output report.json
  例: python3 summarize_three.py \
        native=.../native-seed7001 quant_before=.../quant-before-seed7001 \
        edited=.../edited-a05-seed7001 --output three-group-report.json
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "vea", HERE / "validate_edit_aime.py")
vea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vea)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", required=True,
                        help="name=dir,可重复传入三组")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    groups = {}
    for item in args.group:
        name, path = item.split("=", 1)
        path = Path(path)
        rows = vea.load_collection(path)
        manifest = json.loads((path / "manifest.json").read_text())
        groups[name] = {
            "dir": str(path),
            "manifest_request": manifest["request"],
            "n": len(rows),
            "summary": vea.summarize(list(rows.values())),
            "rows": rows,
        }
    sizes = {g["n"] for g in groups.values()}
    if len(sizes) != 1:
        raise SystemExit(f"三组样本数不一致: { {k: v['n'] for k,v in groups.items()} }")

    # 以第一组的键为基准,逐题并排
    base_name = next(iter(groups))
    keys = sorted(groups[base_name]["rows"])
    per_question = []
    for key in keys:
        qid, seed = key
        line = {"question_id": qid, "seed": seed}
        for name, g in groups.items():
            r = g["rows"][key]
            line[name] = {
                "correct": r["metrics"]["correct"],
                "completion_tokens": r["metrics"]["completion_tokens"],
                "finish_reason": r["response"]["finish_reason"],
                "cycle": r["metrics"]["cycle"] is not None,
                "empty": r["metrics"]["empty"],
                "post_answer_chars": r["metrics"]["post_answer_chars"],
                "expected": r["identity"]["expected_answer"],
                "extracted": r["metrics"]["extracted_answer"],
            }
        per_question.append(line)

    report = {
        "groups": {
            name: {k: v for k, v in g.items() if k != "rows"}
            for name, g in groups.items()
        },
        "per_question": per_question,
    }
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    # 控制台简表
    print(f"{'组':<16}{'样本':>4}{'正确':>5}{'准确率':>8}{'触顶':>5}{'循环':>5}"
          f"{'空答':>5}{'mean tok':>10}{'P50':>9}{'P90':>9}{'P95':>9}")
    for name, g in groups.items():
        s = g["summary"]
        print(f"{name:<16}{s['samples']:>4}{s['correct']:>5}"
              f"{100*s['accuracy']:>7.1f}%{s['length_finish']:>5}"
              f"{s['cycle']:>5}{s['empty']:>5}"
              f"{round(s['completion_tokens']['mean']):>10}"
              f"{round(s['completion_tokens']['p50']):>9}"
              f"{round(s['completion_tokens']['p90']):>9}"
              f"{round(s['completion_tokens']['p95']):>9}")
    print("\n报告 ->", args.output)


if __name__ == "__main__":
    main()
