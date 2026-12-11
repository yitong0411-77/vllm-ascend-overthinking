#!/usr/bin/env python3
"""Sample AIME25 valid/repeat probe candidates from the baseline service."""

import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def response_text(message):
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    content = message.get("content") or ""
    return reasoning + "\n" + content


def sample(opener, base_url, model, prompt, seed, max_tokens):
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": seed,
            "n": 1,
        }
    ).encode()
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=24000) as response:
        payload = json.loads(response.read())
    choice = payload["choices"][0]
    text = response_text(choice["message"])
    usage = payload.get("usage", {})
    return {
        "seed": seed,
        "text": text,
        "characters": len(text),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/aime25/aime25.jsonl",
    )
    parser.add_argument(
        "--question-ids",
        default="1,9,11,27",
        help="comma-separated AIME25 ids to sample",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:9000/v1")
    parser.add_argument("--model", default="dsv")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed-base", type=int, default=5000)
    parser.add_argument("--max-tokens", type=int, default=131072)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.samples < 2:
        parser.error("--samples must be at least 2")
    rows = {str(row["id"]): row for row in read_jsonl(args.dataset)}
    question_ids = [value.strip() for value in args.question_ids.split(",") if value.strip()]
    missing = [qid for qid in question_ids if qid not in rows]
    if missing:
        parser.error(f"question ids not found in dataset: {missing}")

    opener = build_opener(ProxyHandler({}))
    output = {
        "schema": "aime25-probe-candidates-v1",
        "dataset": str(args.dataset.resolve()),
        "sampling": {
            "base_url": args.base_url,
            "model": args.model,
            "temperature": 1.0,
            "top_p": 1.0,
            "samples": args.samples,
            "seed_base": args.seed_base,
            "max_tokens": args.max_tokens,
        },
        "questions": [],
    }
    for question_offset, qid in enumerate(question_ids):
        row = rows[qid]
        candidates = []
        for sample_index in range(args.samples):
            seed = args.seed_base + question_offset * args.samples + sample_index
            candidate = sample(
                opener,
                args.base_url,
                args.model,
                row["problem"],
                seed,
                args.max_tokens,
            )
            candidates.append(candidate)
            print(
                f"question {qid} seed {seed}: "
                f"{candidate['completion_tokens']} tokens, "
                f"{candidate['characters']} chars",
                flush=True,
            )
        order = sorted(range(len(candidates)), key=lambda index: candidates[index]["characters"])
        valid_index, repeat_index = order[0], order[-1]
        valid = candidates[valid_index]
        repeat = candidates[repeat_index]
        output["questions"].append(
            {
                "source_id": qid,
                "problem": row["problem"],
                "expected_answer": row["answer"],
                "candidates": candidates,
                "suggested_pair": {
                    "valid_index": valid_index,
                    "repeat_index": repeat_index,
                    "valid_seed": valid["seed"],
                    "repeat_seed": repeat["seed"],
                    "character_ratio": repeat["characters"] / max(valid["characters"], 1),
                },
            }
        )
        write_json(args.output, output)

    print(f"candidate pool written to {args.output}")
    print("manual correctness and semantic-repeat review is required before freezing probes")


if __name__ == "__main__":
    main()
