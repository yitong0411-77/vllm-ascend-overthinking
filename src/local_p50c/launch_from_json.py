#!/usr/bin/env python3
"""Exec a recorded launch.json, optionally replacing its model path."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--model")
    args = parser.parse_args()
    launch = json.loads(args.launch.read_text(encoding="utf-8"))
    argv = list(launch["argv"])
    if args.model:
        if len(argv) < 3 or argv[1] != "serve":
            raise ValueError("recorded command is not a vllm serve command")
        argv[2] = args.model
    environment = os.environ.copy()
    environment.update({key: str(value) for key, value in launch["env"].items()})
    os.chdir(launch["cwd"])
    os.execvpe(argv[0], argv, environment)


if __name__ == "__main__":
    main()
