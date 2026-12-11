#!/usr/bin/env python3
"""Build and validate all post-final-RMSNorm alpha checkpoints."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


RUN = Path(__file__).resolve().parent
SOURCE = Path(
    "/data01/yt/smart-benchmark-evals/overthinking/norm-after-alpha-search"
)
EDITOR = SOURCE / "tools/overthinking/a2_edit_postnorm.py"
BASE = Path("/data01/sa/DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119")
ALPHAS = (0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6)


def alpha_name(alpha):
    return f"alpha{alpha:g}".replace(".", "p")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def validate(output, alpha):
    path = output / "edit_integrity.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if (
        data.get("method")
        != "post_final_rmsnorm_bounded_log1p_frozen_columns_rank1"
        or float(data.get("alpha")) != float(alpha)
        or data.get("checkpoint") != str(BASE)
        or data["identity"].get("n_targets") != 5
        or data["identity"].get("n_columns") != 464
        or len(data.get("targets", [])) != 5
    ):
        raise RuntimeError(f"invalid edit identity: {path}")
    expected = data["output_affected_shard_sha256"]
    if set(expected) != set(data["affected_shards"]):
        raise RuntimeError(f"affected shard set mismatch: {path}")
    for name, expected_hash in expected.items():
        if digest(output / name) != expected_hash:
            raise RuntimeError(f"edited shard hash mismatch: {output / name}")
    return data


def main():
    weights = RUN / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    log_dir = RUN / "weight-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    variants = []
    for alpha in ALPHAS:
        name = alpha_name(alpha)
        output = weights / name
        data = validate(output, alpha) if output.exists() else None
        if data is None:
            if output.exists():
                raise RuntimeError(f"incomplete output exists: {output}")
            command = [
                sys.executable,
                str(EDITOR),
                "edit",
                "--stats",
                str(SOURCE / "inputs/alpha5/probe_stats_compact.pt"),
                "--score",
                str(SOURCE / "results/postnorm/rescored-postnorm.json"),
                "--neurons",
                str(SOURCE / "results/postnorm/neuron-selection-editor.json"),
                "--final-resid",
                str(SOURCE / "inputs/postnorm/final_resid.pt"),
                "--ckpt",
                str(BASE),
                "--min-pairs",
                "0",
                "--alpha",
                str(alpha),
                "--output",
                str(output),
            ]
            log_path = log_dir / f"{name}.log"
            with log_path.open("wb") as log:
                result = subprocess.run(
                    command,
                    cwd=SOURCE,
                    env=os.environ | {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise RuntimeError(
                    f"{name} edit failed ({result.returncode}); see {log_path}"
                )
            data = validate(output, alpha)
        variants.append(
            {
                "arm": name,
                "alpha": alpha,
                "checkpoint": str(output),
                "integrity_sha256": digest(output / "edit_integrity.json"),
                "affected_shards": data["output_affected_shard_sha256"],
                "targets": len(data["targets"]),
                "columns": data["identity"]["n_columns"],
            }
        )
        print(f"{name}: validated", flush=True)

    manifest = {
        "schema": "postnorm-alpha-checkpoint-batch-v1",
        "base_checkpoint": str(BASE),
        "editor": str(EDITOR),
        "editor_sha256": digest(EDITOR),
        "variants": variants,
    }
    (RUN / "weights-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"manifest -> {RUN / 'weights-manifest.json'}")


if __name__ == "__main__":
    main()
