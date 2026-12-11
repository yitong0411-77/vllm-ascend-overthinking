"""Read-only pre-final-norm residual capture for the Ascend V4.1 runner."""

import os
import re
from pathlib import Path
from types import MethodType

import torch


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def add_rows(bucket, key, rows):
    if not torch.isfinite(rows).all():
        raise ValueError(f"non-finite activation: {key}")
    value = rows.sum(dim=0, dtype=torch.float32)
    previous = bucket.get(key)
    bucket[key] = (value, len(rows)) if previous is None else (
        previous[0] + value,
        previous[1] + len(rows),
    )


class FinalResidualCapture:
    def __init__(self, worker, directory, request, ids, spans, width):
        self.rank = None
        self.directory = Path(directory)
        self.request = request
        self.ids = ids
        self.terminal_lo, self.terminal_hi = spans["terminal"]
        self.width = width
        self.runner = worker.model_runner
        model = worker.get_model()
        model = getattr(model, "language_model", model)
        if not hasattr(model, "model") or not hasattr(model.model, "norm"):
            raise ValueError("model.model.norm (final RMSNorm) not found")
        self.final_norm = model.model.norm
        self.n_layers = len(model.model.layers)
        self.patches = []
        self.handles = []
        self.errors = []
        self.chunks = []
        self.stats = {}
        self.batch = None

    def patch(self, obj, name, wrapper):
        original = getattr(obj, name)
        own = name in vars(obj)
        setattr(obj, name, MethodType(wrapper(original), obj))
        self.patches.append((obj, name, original, own))

    def install(self):
        from vllm.distributed import get_dp_group

        self.rank = get_dp_group().rank_in_group

        def prepare(original):
            def call(_, *args, **kwargs):
                batch = original(*args, **kwargs)
                try:
                    self.observe_batch(batch)
                except Exception as exc:  # noqa: BLE001
                    self.note(exc)
                return batch

            return call

        def execute(original):
            def call(_, *args, **kwargs):
                try:
                    return original(*args, **kwargs)
                finally:
                    self.batch = None

            return call

        self.patch(self.runner, "prepare_inputs", prepare)
        self.patch(self.runner, "execute_model", execute)
        # PRE-hook is the defining contract: args[0] is the residual stream
        # entering final RMSNorm, not the normalized output.
        self.handles.append(
            self.final_norm.register_forward_pre_hook(self.norm_pre)
        )

    def restore(self):
        for handle in self.handles:
            handle.remove()
        for obj, name, original, own in reversed(self.patches):
            if own:
                setattr(obj, name, original)
            else:
                delattr(obj, name)
        self.patches.clear()
        self.handles.clear()

    def note(self, exc):
        text = str(exc)
        if text not in self.errors:
            self.errors.append(text)

    def observe_batch(self, batch):
        self.batch = None
        if batch.num_reqs != 1:
            raise ValueError(
                f"expected exactly one local request, got {batch.num_reqs}"
            )
        request_id = batch.req_ids[0]
        pattern = re.escape(self.request) + r"(?:-[a-zA-Z0-9]{8})?"
        if not re.fullmatch(pattern, request_id):
            raise ValueError(f"unexpected request: {request_id}")
        lo, hi = map(int, batch.query_start_loc_np[:2])
        if lo != 0 or hi != batch.num_tokens or batch.num_draft_tokens:
            raise ValueError("unexpected query span or speculative tokens")
        start = int(batch.num_computed_tokens_np[0])
        end = start + hi
        if not (0 <= start < end <= len(self.ids)):
            raise ValueError(f"scheduled beyond fixed prefill: {start}:{end}")
        if batch.positions[:hi].cpu().tolist() != list(range(start, end)):
            raise ValueError("runner position mismatch")
        if batch.input_ids[:hi].cpu().tolist() != self.ids[start:end]:
            raise ValueError("runner token mismatch")
        self.chunks.append((start, end))
        self.batch = (start, end)

    def norm_pre(self, _module, args):
        if self.batch is None:
            return
        hidden = args[0]
        start, end = self.batch
        count = end - start
        if (
            hidden.ndim != 2
            or hidden.shape[0] < count
            or hidden.shape[1] != self.width
        ):
            raise ValueError(
                f"final norm input has unaligned shape {tuple(hidden.shape)}"
            )
        lo = max(start, self.terminal_lo)
        stop = min(end, self.terminal_hi)
        if lo < stop:
            add_rows(
                self.stats,
                ("final_resid", self.n_layers - 1),
                hidden[lo - start : stop - start].detach().cpu().float(),
            )

    def save(self, phase):
        atomic_save(
            {
                "rank": self.rank,
                "request": self.request,
                "n_layers": self.n_layers,
                "width": self.width,
                "capture_position": "before_final_rmsnorm",
                "terminal_span": [self.terminal_lo, self.terminal_hi],
                "errors": self.errors,
                "chunks": self.chunks,
                "stats": self.stats if phase == "done" else {},
            },
            self.directory / f"{phase}-{self.rank:03d}.pt",
        )


class AscendFinalResidWorker:
    def final_resid_begin(self, directory, request, ids, spans, width):
        if getattr(self, "_final_resid", None) is not None:
            raise RuntimeError("final residual probe already active")
        capture = FinalResidualCapture(
            self, directory, request, ids, spans, width
        )
        self._final_resid = capture
        try:
            capture.install()
        except Exception as exc:  # noqa: BLE001
            capture.restore()
            capture.note(exc)
        capture.save("ready")

    def final_resid_end(self):
        capture = self._final_resid
        capture.restore()
        self._final_resid = None
        capture.save("done")
