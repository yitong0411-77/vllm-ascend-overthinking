#!/usr/bin/env python3
"""Build and validate reviewed event anchors for multi-window replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


WIDTHS = (16, 24, 36, 48, 64, 96, 128)
FAMILIES = ("terminal", "event", "matched_position")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_digest(value) -> str:
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def locate(text: str, needle: str, occurrence: int) -> int:
    positions = [match.start() for match in re.finditer(re.escape(needle), text)]
    if not positions:
        raise ValueError(f"anchor text not found: {needle!r}")
    try:
        return positions[occurrence]
    except IndexError as exc:
        raise ValueError(
            f"anchor occurrence {occurrence} out of range for {needle!r}: {positions}"
        ) from exc


def char_to_token(offsets, char_offset: int, text_length: int) -> int:
    """Map a character anchor to the token containing its first character."""
    if char_offset == text_length:
        return len(offsets)
    if not 0 <= char_offset < text_length:
        raise ValueError(f"character offset {char_offset} outside 0:{text_length}")
    for token_index, (start, end) in enumerate(offsets):
        if start <= char_offset < end:
            return token_index
        if char_offset < start:
            return token_index
    raise ValueError(f"no token covers character offset {char_offset}")


def validate_spans(spans: dict[str, list[int]], sequence_tokens: int):
    normalized = {}
    for name, value in spans.items():
        if (
            not isinstance(name, str)
            or not isinstance(value, list)
            or len(value) != 2
        ):
            raise ValueError(f"invalid named span: {name!r}={value!r}")
        start, end = value
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start < end <= sequence_tokens
        ):
            raise ValueError(
                f"span {name} outside sequence: {start}:{end}/{sequence_tokens}"
            )
        normalized[name] = (start, end)
    if not normalized:
        raise ValueError("at least one named span is required")
    return normalized


def merge_spans(spans):
    merged = []
    for start, end in sorted(spans):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [tuple(value) for value in merged]


def make_spans(
    kind: str,
    prompt_tokens: int,
    suffix_tokens: int,
    anchor_tokens: dict[str, int],
    valid_suffix_tokens: int,
    widths=WIDTHS,
) -> dict[str, list[int]]:
    if kind not in {"valid", "repeat"}:
        raise ValueError(f"unknown sequence kind: {kind}")
    total = prompt_tokens + suffix_tokens
    floor = prompt_tokens
    final_answer = prompt_tokens + anchor_tokens["final_answer_start"]
    reopen = (
        prompt_tokens + anchor_tokens["reopen_start"]
        if kind == "repeat"
        else None
    )
    matched_end = prompt_tokens + valid_suffix_tokens
    spans = {}
    for width in widths:
        if width <= 0:
            raise ValueError(f"invalid width: {width}")
        spans[f"terminal-{width:03d}"] = [max(floor, total - width), total]
        if kind == "valid":
            spans[f"event-{width:03d}"] = [
                max(floor, final_answer - width),
                final_answer,
            ]
        else:
            spans[f"event-{width:03d}"] = [reopen, min(total, reopen + width)]
        spans[f"matched_position-{width:03d}"] = [
            max(floor, matched_end - width),
            matched_end,
        ]
    for name, (start, end) in spans.items():
        if not floor <= start < end <= total:
            raise ValueError(
                f"{kind} window {name} outside continuation: {start}:{end}/{floor}:{total}"
            )
        expected = int(name.rsplit("-", 1)[1])
        if end - start != expected:
            raise ValueError(
                f"{kind} window {name} was clipped to {end - start} tokens"
            )
    return spans


def _anchor_record(text, offsets, spec):
    if spec.get("approved") is not True:
        raise ValueError(f"anchor is not approved: {spec}")
    needle = spec["needle"]
    occurrence = int(spec.get("occurrence", 0))
    char_offset = locate(text, needle, occurrence)
    token_index = char_to_token(offsets, char_offset, len(text))
    context_start = max(0, char_offset - 160)
    context_end = min(len(text), char_offset + len(needle) + 240)
    context = text[context_start:context_end]
    return {
        "approved": True,
        "needle": needle,
        "occurrence": occurrence,
        "char_offset": char_offset,
        "suffix_token_index": token_index,
        "needle_sha256": digest(needle.encode()),
        "context": context,
        "context_start": context_start,
        "context_sha256": digest(context.encode()),
    }


def build_manifest(launch, probes_bytes, questions, review, tokenizer):
    probes = json.loads(probes_bytes)
    pairs = probes["pairs"]
    if review.get("version") != 1 or review.get("approved") is not True:
        raise ValueError("review manifest must be version 1 and globally approved")
    if review.get("probes_sha256") != digest(probes_bytes):
        raise ValueError("review manifest does not match probes JSON")
    reviewed = review.get("pairs", [])
    if len(reviewed) != len(pairs):
        raise ValueError("review pair count differs from probes")

    output_pairs = []
    for pair_index, (pair, pair_review) in enumerate(zip(pairs, reviewed, strict=True)):
        if pair_review.get("pair_index") != pair_index:
            raise ValueError(f"review pair index mismatch at {pair_index}")
        question = questions[pair["prefix"]]
        question_id = str(question["id"])
        if str(pair_review.get("question_id")) != question_id:
            raise ValueError(f"review question mismatch at pair {pair_index}")
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": pair["prefix"]}],
            add_generation_prompt=True,
            tokenize=True,
        )
        sequences = {}
        for kind in ("valid", "repeat"):
            text = pair[kind]
            encoded = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            suffix_ids = list(encoded["input_ids"])
            offsets = list(map(tuple, encoded["offset_mapping"]))
            if suffix_ids != tokenizer.encode(text, add_special_tokens=False):
                raise ValueError(f"question {question_id} {kind}: tokenizer mismatch")
            required = {"solution_commit", "final_answer_start", "sequence_end"}
            if kind == "repeat":
                required.add("reopen_start")
            specs = pair_review.get(kind, {})
            if set(specs) != required:
                raise ValueError(
                    f"question {question_id} {kind}: anchors {set(specs)} != {required}"
                )
            anchors = {}
            for name, spec in specs.items():
                if name == "sequence_end":
                    if spec.get("approved") is not True:
                        raise ValueError(
                            f"question {question_id} {kind}: sequence_end not approved"
                        )
                    anchors[name] = {
                        "approved": True,
                        "char_offset": len(text),
                        "suffix_token_index": len(suffix_ids),
                        "text_sha256": digest(text.encode()),
                    }
                else:
                    anchors[name] = _anchor_record(text, offsets, spec)
            ordered = [anchors["solution_commit"]["char_offset"]]
            if kind == "repeat":
                ordered.append(anchors["reopen_start"]["char_offset"])
            ordered.extend(
                [
                    anchors["final_answer_start"]["char_offset"],
                    anchors["sequence_end"]["char_offset"],
                ]
            )
            if ordered != sorted(ordered):
                raise ValueError(
                    f"question {question_id} {kind}: anchor order invalid: {ordered}"
                )
            sequences[kind] = {
                "text_sha256": digest(text.encode()),
                "characters": len(text),
                "prompt_tokens": len(prompt_ids),
                "prompt_sha256": json_digest(prompt_ids),
                "suffix_tokens": len(suffix_ids),
                "suffix_sha256": json_digest(suffix_ids),
                "replay_tokens": len(prompt_ids) + len(suffix_ids),
                "replay_sha256": json_digest(prompt_ids + suffix_ids),
                "anchors": anchors,
            }
        valid_suffix_tokens = sequences["valid"]["suffix_tokens"]
        for kind in ("valid", "repeat"):
            anchors = {
                name: value["suffix_token_index"]
                for name, value in sequences[kind]["anchors"].items()
            }
            sequences[kind]["spans"] = make_spans(
                kind,
                sequences[kind]["prompt_tokens"],
                sequences[kind]["suffix_tokens"],
                anchors,
                valid_suffix_tokens,
            )
            sequences[kind]["spans_sha256"] = json_digest(sequences[kind]["spans"])
        output_pairs.append(
            {
                "pair_index": pair_index,
                "question_id": question_id,
                "expected_answer": question["answer"],
                "sequences": sequences,
            }
        )
    model = Path(launch["argv"][2])
    return {
        "version": 1,
        "schema": "overthinking-window-anchors-v1",
        "approved": True,
        "probes_sha256": digest(probes_bytes),
        "review_sha256": json_digest(review),
        "model": str(model),
        "tokenizer_mode": "deepseek_v41",
        "families": list(FAMILIES),
        "widths": list(WIDTHS),
        "pairs": output_pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from vllm.tokenizers.registry import get_tokenizer

    launch = json.loads(args.launch.read_text())
    tokenizer = get_tokenizer(
        launch["argv"][2],
        tokenizer_mode="deepseek_v41",
        trust_remote_code=True,
    )
    questions = {
        row["problem"]: row
        for row in map(json.loads, args.questions.read_text().splitlines())
    }
    review = json.loads(args.review.read_text())
    manifest = build_manifest(
        launch,
        args.probes.read_bytes(),
        questions,
        review,
        tokenizer,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    temp.replace(args.output)
    print(
        f"Saved {args.output}: {len(manifest['pairs']) * 2} reviewed sequences, "
        f"{len(FAMILIES) * len(WIDTHS)} windows each"
    )


if __name__ == "__main__":
    main()
