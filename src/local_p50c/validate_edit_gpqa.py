#!/usr/bin/env python3
"""Freeze, score, and compare paired GPQA Diamond generations."""

import csv
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import re
import statistics
from urllib.request import urlopen
from zipfile import ZipFile

from validate_edit_aime import load_jsonl, percentile, request_json, write_json


DATA_URL = "https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gpqa.zip"
ZIP_SHA256 = "3ea7acd5c550280b428524b33ffe8f5998c9fcfda2250e0b97a12e9c9e78b40f"
CSV_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
DOMAINS = {"Chemistry": 93, "Physics": 86, "Biology": 19}
SAMPLES = sum(DOMAINS.values())
SOURCE_DUPLICATES = {"recZSGUkn56v9kEp1", "recnGEpF1srQpaqWq"}
LETTERS = "ABCD"
REQUEST = {"model": "dsv", "seed": 7001, "temperature": 1.0, "top_p": 1.0,
           "max_tokens": 131072, "n": 1}
CONTEXT = 135000
PROMPT = (
    "Solve the following multiple-choice question. Choose one option (A, B, C, or D). "
    "The last non-empty line of your final response must be `Final answer: X`, "
    "where X is the letter of your chosen option.\n\n"
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def freeze_data(run, aime_dir):
    source = run / "gpqa_diamond.csv"
    if source.exists():
        data = source.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            archive = response.read(10_000_000)
        if sha256(archive) != ZIP_SHA256:
            raise ValueError("GPQA source ZIP does not match the approved SHA-256")
        with ZipFile(io.BytesIO(archive)) as archive:
            data = archive.read("gpqa/gpqa_diamond.csv")
    if sha256(data) != CSV_SHA256:
        raise ValueError("GPQA Diamond CSV does not match the approved SHA-256")
    audit = read_json(aime_dir / "probes-curated-overthinking-4.audit.json")
    probe_ids = {str(item["source_id"]) for item in audit["pairs"]}
    normalize = lambda text: " ".join(text.split()).casefold()
    probes = {normalize(r["problem"]) for r in load_jsonl(aime_dir / "aime25.jsonl")
              if str(r["id"]) in probe_ids}
    if len(probes) != 4:
        raise ValueError("expected four distinct AIME probes")
    rows = {}
    duplicates = set()
    for raw in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")):
        qid = raw["Record ID"].strip()
        question = raw["Question"].strip()
        options = [raw["Correct Answer"].strip()] + [
            raw[f"Incorrect Answer {i}"].strip() for i in range(1, 4)
        ]
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", qid) or qid in rows or not question
                or normalize(question) in probes or not all(options)):
            raise ValueError(f"invalid or duplicated GPQA record: {qid!r}")
        # Case matters for scientific notation. Two published questions have
        # an identical pair of distractors; the gold option remains unique.
        if len(set(options)) != 4:
            if len(set(options)) != 3 or options[0] in options[1:]:
                raise ValueError(f"ambiguous GPQA gold or unexpected duplicate: {qid}")
            duplicates.add(qid)
        indices = sorted(range(4), key=lambda i: sha256(f"gpqa-diamond-v1|{qid}|{i}".encode()))
        rows[qid] = {
            "record_id": qid, "domain": raw["High-level domain"].strip(),
            "question": question, "options": dict(zip(LETTERS, (options[i] for i in indices))),
            "gold": LETTERS[indices.index(0)],
        }
    if duplicates != SOURCE_DUPLICATES:
        raise ValueError(f"unrecognized GPQA duplicate option set: {sorted(duplicates)}")
    if Counter(row["domain"] for row in rows.values()) != DOMAINS:
        raise ValueError("GPQA Diamond domain counts differ from the approved dataset")
    rows = dict(sorted(rows.items()))
    frozen = run / "questions.json"
    if frozen.exists() and read_json(frozen) != list(rows.values()):
        raise ValueError("frozen GPQA prompts or answers changed")
    if not source.exists():
        replace(source, data)
    if not frozen.exists():
        write_json(frozen, list(rows.values()))
    return rows


def request_body(row):
    options = "\n".join(f"{letter}. {row['options'][letter]}" for letter in LETTERS)
    return REQUEST | {"messages": [{"role": "user",
                                    "content": f"{PROMPT}{row['question']}\n\n{options}"}]}


def token_budget(url, rows):
    counts = {}
    for qid, row in rows.items():
        request = request_body(row)
        response = request_json(url + "/tokenize", {
            "model": request["model"], "messages": request["messages"],
            "add_generation_prompt": True,
        }, timeout=15)
        count = response.get("count")
        if (type(count) is not int or count <= 0 or count + REQUEST["max_tokens"] > CONTEXT
                or response.get("max_model_len") != CONTEXT):
            raise ValueError(f"prompt plus generation does not fit for {qid}: {count}")
        counts[qid] = count
    return counts


def extract_answer(content):
    if not content or not content.strip():
        return None
    line = content.strip().splitlines()[-1].strip()
    # Strip only balanced presentation markup, never look for letters in prose.
    def unwrap(text):
        if text.endswith("."):
            text = text[:-1].rstrip()
        if text.startswith("**") and text.endswith("**") and text.count("**") == 2:
            text = text[2:-2].strip().removesuffix(".").rstrip()
        return text

    line = unwrap(line)
    if re.fullmatch(r"[A-D]", line, re.I):
        return line.upper()
    for left, right in ((r"\(", r"\)"), ("$$", "$$"), ("$", "$")):
        if line.startswith(left) and line.endswith(right):
            line = line[len(left):-len(right)].strip()
            break
    if boxed := re.fullmatch(r"\\boxed\s*\{\s*([A-D])\s*\}", line, re.I):
        return boxed[1].upper()
    match = re.fullmatch(
        r"(?:(?:final\s+)?answer\s*:\s*|\*\*(?:final\s+)?answer\s*:\*\*\s*)(.+)", line, re.I
    )
    if match and re.fullmatch(r"[A-D]", answer := unwrap(match[1].strip()), re.I):
        return answer.upper()
    return None


def grade(response, row):
    usage = response["usage"]
    tokens = usage.get("completion_tokens")
    prompt = usage.get("prompt_tokens")
    if (
        not isinstance(response["id"], str) or not response["id"]
        or response["model"] != REQUEST["model"]
        or response["finish_reason"] not in {"stop", "length"}
        or type(tokens) is not int or not 0 <= tokens <= REQUEST["max_tokens"]
        or type(prompt) is not int or not 0 < prompt <= CONTEXT - REQUEST["max_tokens"]
        or not all(isinstance(response[key], str) for key in ("reasoning", "content"))
    ):
        raise ValueError(f"invalid completion protocol for {row['record_id']}")
    answer = extract_answer(response["content"])
    return {
        "completion_tokens": tokens, "answer": answer, "correct": answer == row["gold"],
        "length_finish": response["finish_reason"] == "length" or tokens == REQUEST["max_tokens"],
        "unparseable": answer is None,
    }


def unpack_completion(payload):
    [choice] = payload["choices"]
    message = choice["message"]
    if not any(key in message for key in ("content", "reasoning", "reasoning_content")):
        raise ValueError("missing assistant output fields")

    def text(field):
        value = message.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"invalid text field: {field}")
        return value or ""

    return {
        "id": payload["id"], "model": payload["model"], "finish_reason": choice["finish_reason"],
        "content": text("content"), "reasoning": text("reasoning") or text("reasoning_content"),
        "usage": payload["usage"],
    }


def collect(url, row):
    response = request_json(url + "/v1/chat/completions", request_body(row), timeout=24000)
    output = unpack_completion(response)
    return output, grade(output, row)


def group_metrics(records, ids):
    rows = [records[qid]["metrics"] for qid in ids]
    tokens = [r["completion_tokens"] for r in rows]
    correct = sum(r["correct"] for r in rows)
    return {
        "samples": len(rows), "correct": correct, "accuracy": correct / len(rows),
        "mean_tokens": statistics.fmean(tokens),
        **{f"p{p}": percentile(tokens, p / 100) for p in (50, 90, 95)},
        **{key: sum(r[key] for r in rows) for key in ("length_finish", "unparseable")},
    }


def pair_stats(pairs):
    changed = [r["token_delta"] for r in pairs]
    baseline = sum(r["w4a8_tokens"] for r in pairs)
    gained = sum(not r["w4a8_correct"] and r["alpha5_correct"] for r in pairs)
    lost = sum(r["w4a8_correct"] and not r["alpha5_correct"] for r in pairs)
    return {
        "samples": len(pairs), "mean_delta_tokens": statistics.fmean(changed),
        "total_delta_tokens": sum(changed),
        "delta_tokens_percent": 100 * sum(changed) / baseline if baseline else None,
        "delta_accuracy_pp": 100 * (gained - lost) / len(pairs),
        "wrong_to_right": gained, "right_to_wrong": lost,
        "shorter": sum(d < 0 for d in changed), "same": changed.count(0),
        "longer": sum(d > 0 for d in changed),
    }


def paired_intervals(pairs):
    rng = random.Random(20261210)
    n = len(pairs)
    tokens = [r["token_delta"] for r in pairs]
    acc = [int(r["alpha5_correct"]) - int(r["w4a8_correct"]) for r in pairs]
    tok_samples, acc_samples = [], []
    for _ in range(20000):
        indices = rng.choices(range(n), k=n)
        tok_samples.append(sum(tokens[i] for i in indices) / n)
        acc_samples.append(100 * sum(acc[i] for i in indices) / n)
    return {
        "resamples": 20000, "seed": 20261210,
        "mean_delta_tokens_95": [percentile(tok_samples, p) for p in (0.025, 0.975)],
        "delta_accuracy_pp_95": [percentile(acc_samples, p) for p in (0.025, 0.975)],
    }


def report(run, manifest, rows, results):
    if (len(rows) != SAMPLES or set(results) != {"w4a8", "alpha5"}
            or any(set(v) != set(rows) for v in results.values())):
        raise ValueError("a GPQA report requires 198 complete pairs")
    pairs = []
    for qid, row in rows.items():
        pair = {"record_id": qid, "domain": row["domain"], "seed": REQUEST["seed"]}
        for arm, records in results.items():
            m = records[qid]["metrics"]
            pair.update({f"{arm}_{key}": m[key]
                         for key in ("correct", "length_finish", "unparseable")})
            pair[f"{arm}_tokens"] = m["completion_tokens"]
        pair["token_delta"] = pair["alpha5_tokens"] - pair["w4a8_tokens"]
        pairs.append(pair)
    overall = pair_stats(pairs)
    intervals = paired_intervals(pairs)
    arms = {arm: group_metrics(records, rows) for arm, records in results.items()}
    domains = {}
    for domain in DOMAINS:
        subset = [r for r in pairs if r["domain"] == domain]
        domains[domain] = pair_stats(subset) | {
            arm: group_metrics(records, [r["record_id"] for r in subset])
            for arm, records in results.items()
        }
    ranked = sorted(pairs, key=lambda r: (r["token_delta"], r["record_id"]))
    top = [r for r in ranked if r["token_delta"] < 0][:10]
    removed = {r["record_id"] for r in top[:2]}
    without_top = pair_stats([r for r in pairs if r["record_id"] not in removed])
    without_duplicates = pair_stats([r for r in pairs if r["record_id"] not in SOURCE_DUPLICATES])
    observed = overall["mean_delta_tokens"] < 0 and overall["delta_accuracy_pp"] >= 0
    result = {
        "manifest_sha256": fingerprint(manifest), "arms": arms, "paired": overall,
        "intervals": intervals, "by_domain": domains, "largest_savings": top,
        "largest_increases": [r for r in reversed(ranked) if r["token_delta"] > 0][:10],
        "excluding_top_savings": {"removed": sorted(removed), **without_top},
        "excluding_duplicate_distractors": {"removed": sorted(SOURCE_DUPLICATES), **without_duplicates},
        "observed_benefit": observed,
    }
    write_json(run / "report.json", result)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(pairs[0]))
    writer.writeheader()
    writer.writerows(pairs)
    replace(run / "paired.csv", output.getvalue().encode())

    lines = [
        "# GPQA Diamond：固定 α=5 的泛化验证", "",
        f"**{'本轮观察到收益：平均输出下降，准确率未降。' if observed else '本轮未同时观察到平均输出下降和准确率不降。'}**",
        "", f"同一底座、仅 12 个路由专家的 W2 不同。198 题全部配对，seed={REQUEST['seed']}。"
        "长度计入答错、无法解析和触顶的样本。", "",
        "| 组别 | 正确数 | 准确率 | 平均输出 | P50 | P90 | P95 | 触顶 | 无法解析 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in (("w4a8", "未编辑 Attention 部分 W4A8"), ("alpha5", "编辑后 α=5")):
        m = arms[arm]
        n = m["samples"]
        lines.append(
            f"| {label} | {m['correct']}/{n} | {m['accuracy']:.2%} | {m['mean_tokens']:,.1f} | "
            f"{m['p50']:,.0f} | {m['p90']:,.0f} | {m['p95']:,.0f} | "
            f"{m['length_finish']} ({m['length_finish']/n:.2%}) | "
            f"{m['unparseable']} ({m['unparseable']/n:.2%}) |"
        )
    lo, hi = intervals["mean_delta_tokens_95"]
    alo, ahi = intervals["delta_accuracy_pp_95"]
    percent = overall["delta_tokens_percent"]
    relative = f"（{percent:+.2f}%）" if percent is not None else ""
    lines += [
        "", f"α=5 − 未编辑：平均输出 **{overall['mean_delta_tokens']:+,.1f} tokens**{relative}，"
        f"配对 bootstrap 95% 区间 [{lo:+,.1f}, {hi:+,.1f}]；"
        f"准确率 **{overall['delta_accuracy_pp']:+.2f} 个百分点**，95% 区间 [{alo:+.2f}, {ahi:+.2f}]。"
        f"原错→对 {overall['wrong_to_right']} 题，原对→错 {overall['right_to_wrong']} 题。",
        "", "区间按题配对抽样 20,000 次。"
        + ("平均输出差的区间包含零；" if lo <= 0 <= hi else "")
        + ("准确率差的区间包含零；" if alo <= 0 <= ahi else "")
        + "单 seed 无法检验跨 seed 稳定性，也未做正式非劣效检验。",
        "", "| 学科 | 题数 | 正确数（未编辑 → α=5） | 准确率差（百分点） | 平均 token 差 |",
        "|---|---:|---:|---:|---:|",
    ]
    for domain, m in domains.items():
        lines.append(f"| {domain} | {m['samples']} | {m['w4a8']['correct']} → {m['alpha5']['correct']} "
                     f"| {m['delta_accuracy_pp']:+.2f} | {m['mean_delta_tokens']:+,.1f} |")
    lines += [
        "", "原始题单有两题各含两个相同的错误选项，正确项仍然唯一，两组均使用原题。"
        f"排除这两题后，平均输出差为 **{without_duplicates['mean_delta_tokens']:+,.1f} tokens**，"
        f"准确率差为 **{without_duplicates['delta_accuracy_pp']:+.2f} 个百分点**。",
    ]
    if removed:
        saved = -sum(r["token_delta"] for r in top[:2])
        net = -overall["total_delta_tokens"]
        share = f"，占全部净节省的 {saved / net:.1%}" if net > 0 else ""
        lines += [
            "", f"节省最多的 {len(removed)} 题合计节省 **{saved:,} tokens**{share}；去掉后平均差为 "
            f"**{without_top['mean_delta_tokens']:+,.1f} tokens**（剩 {without_top['samples']} 题）。",
            "", "| Record ID | 学科 | 未编辑 tokens | α=5 tokens | 差值 |",
            "|---|---|---:|---:|---:|",
        ]
        lines.extend(f"| {r['record_id']} | {r['domain']} | {r['w4a8_tokens']:,} | "
                     f"{r['alpha5_tokens']:,} | {r['token_delta']:+,} |" for r in top)
    lines += ["", "[逐题配对 CSV](paired.csv) · [完整指标 JSON](report.json)", ""]
    replace(run / "REPORT.md", "\n".join(lines).encode())
