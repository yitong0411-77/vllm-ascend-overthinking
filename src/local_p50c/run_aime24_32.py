#!/usr/bin/env python3
"""Run AIME 2024 after the three-seed AIME 2026 comparison completes."""

import json
from pathlib import Path
import time

import run_aime26_quick as runner


RUN = runner.WORK / "overthinking-runs/20261210-aime24-alpha5-32"
AIME26 = runner.WORK / "overthinking-runs/20261210-aime26-alpha5-quick"


def load_rows():
    path = RUN / "aime2024.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    source = runner.gpqa.read_json(RUN / "source.json")
    if (
        len(rows) != 30
        or [row["id"] for row in rows] != list(range(1, 31))
        or any(type(row["answer"]) is not int or not 0 <= row["answer"] <= 999 for row in rows)
        or runner.digest(path.read_bytes()) != source["frozen_jsonl_sha256"]
    ):
        raise RuntimeError("frozen AIME 2024 dataset failed validation")
    return rows


def wait_for_aime26():
    while True:
        path = AIME26 / "status.json"
        if path.exists():
            status = runner.gpqa.read_json(path)
            if (
                status.get("phase") == "complete"
                and status.get("completed") == {"w4a8": 90, "alpha5": 90}
                and status.get("service_stopped") is True
            ):
                runner.log("AIME 2026 complete; starting AIME 2024 with 32 workers")
                return
        time.sleep(5)


def keep_gpqa_paused():
    for marker in ("interarm.pause", "watchdog.pause"):
        if not (runner.GPQA / marker).exists():
            raise RuntimeError(f"GPQA pause marker disappeared: {marker}")


def main():
    runner.RUN = RUN
    runner.BENCHMARK = "AIME 2024"
    runner.WORKERS = 32
    runner.load_rows = load_rows
    runner.wait_for_gpqa_boundary = wait_for_aime26
    runner.verify_and_pause_gpqa = keep_gpqa_paused
    runner.main()


if __name__ == "__main__":
    main()
