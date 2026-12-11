"""Read-only probes for the pinned DeepSeek V4.1 Ascend V2 runner."""

import os
import re
from pathlib import Path
from types import MethodType

import torch


def atomic_save(value, path):
    path = Path(path)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(value, temp)
    temp.replace(path)


def grouped_rows(hidden, scale, rows, width):
    """Decode selected E4M3 rows using one E8M0 scale per 32 values."""
    if hidden.ndim != 2 or hidden.shape[1] != width or hidden.dtype != torch.float8_e4m3fn:
        raise ValueError(f"unexpected GMM2 input {hidden.shape}, {hidden.dtype}")
    blocks = (width + 31) // 32
    padded = (blocks + 1) // 2 * 2
    if scale is None or scale.shape != (hidden.shape[0], padded // 2, 2):
        raise ValueError("unexpected GMM2 scale layout")
    if str(scale.dtype) != "torch.float8_e8m0fnu":
        raise ValueError(f"unexpected GMM2 scale dtype {scale.dtype}")
    index = rows.to(hidden.device)
    data = hidden.view(torch.uint8).index_select(0, index).cpu()
    data = data.view(torch.float8_e4m3fn).float()
    exponent = scale.view(torch.uint8).index_select(0, index).cpu().flatten(1)[:, :blocks]
    if (exponent == 255).any():
        raise ValueError("non-finite GMM2 scale")
    return torch.ldexp(data, (exponent.int() - 127).repeat_interleave(32, dim=1)[:, :width])


def add_rows(bucket, key, rows):
    if not torch.isfinite(rows).all():
        raise ValueError(f"non-finite activation: {key}")
    value = rows.sum(dim=0, dtype=torch.float32)
    previous = bucket.get(key)
    bucket[key] = (value, len(rows)) if previous is None else (
        previous[0] + value, previous[1] + len(rows)
    )


def output_to_input_rows(sorted_indices, size):
    """Invert npu_moe_token_permute's input-to-output row mapping."""
    mapping = sorted_indices.flatten().to(torch.long)
    expected = torch.arange(size, dtype=torch.long, device=mapping.device)
    if mapping.numel() != size or not torch.equal(mapping.sort().values, expected):
        raise ValueError("permutation metadata is not a complete bijection")
    return mapping.argsort()


class Capture:
    def __init__(
        self, worker, directory, request, ids, spans, ffn_only, width, intermediate
    ):
        from vllm.distributed import get_dp_group, get_ep_group
        from build_window_anchors import merge_spans, validate_spans

        self.rank = get_dp_group().rank_in_group
        self.ep_rank = get_ep_group().rank_in_group
        self.directory, self.request, self.ids = Path(directory), request, ids
        self.spans = validate_spans(spans, len(ids))
        self.selected_intervals = merge_spans(self.spans.values())
        self.ffn_only, self.width, self.intermediate = ffn_only, width, intermediate
        self.runner = worker.model_runner
        model = worker.get_model()
        # The registered V4.1 multimodal wrapper owns the text model here.
        model = getattr(model, "language_model", model)
        self.layers = model.model.layers
        self.n = len(ids)
        self.patches, self.handles = [], []
        self.errors, self.chunks, self.stats, self.routes = [], [], {}, {}
        self.hits, self.mc2_source_ranks = {}, set()
        self.batch = self.tags = self.mapping = None
        self.layer = None
        self.calls = set()
        self.paths = set()
        self.schemes = set()

    def selected_mask(self, positions):
        mask = torch.zeros_like(positions, dtype=torch.bool)
        for start, end in self.selected_intervals:
            mask |= (positions >= start) & (positions < end)
        return mask

    def batch_has_selected(self):
        if self.batch is None:
            return False
        start, end = self.batch
        return any(start < span_end and span_start < end
                   for span_start, span_end in self.selected_intervals)

    def note(self, exc):
        text = str(exc)
        if text not in self.errors:
            self.errors.append(text)

    def patch(self, obj, name, wrapper):
        original = getattr(obj, name)
        own = name in vars(obj)
        setattr(obj, name, MethodType(wrapper(original), obj))
        self.patches.append((obj, name, original, own))

    def install(self):
        from vllm_ascend.ops.fused_moe.token_dispatcher import (
            TokenDispatcherWithAll2AllV, TokenDispatcherWithAllGather, TokenDispatcherWithMC2,
        )
        from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import (
            AscendW4A8MXFPDynamicFusedMoEMethod,
        )

        def prepare(orig):
            def call(_, *args, **kwargs):
                batch = orig(*args, **kwargs)
                try:
                    self.observe_batch(batch)
                except Exception as exc:
                    self.note(exc)
                return batch
            return call

        def execute(orig):
            def call(_, *args, **kwargs):
                try:
                    return orig(*args, **kwargs)
                finally:
                    self.batch = self.tags = self.mapping = None
            return call

        self.patch(self.runner, "prepare_inputs", prepare)
        self.patch(self.runner, "execute_model", execute)
        for li, layer in enumerate(self.layers):
            if type(layer).__name__ != "DeepseekV41DecoderLayer":
                raise ValueError(f"unexpected decoder layer {li}: {type(layer)}")
            self.handles.extend((
                layer.mlp.register_forward_pre_hook(self.pre(li)),
                layer.mlp.register_forward_hook(self.post(li)),
            ))

        if self.ffn_only:
            return
        # These wrappers are local to the dedicated worker process.
        def dispatch(orig, mapper):
            def call(obj, token_dispatch_input):
                output = orig(obj, token_dispatch_input)
                if self.layer is not None:
                    if self.batch_has_selected():
                        self.paths.add(type(obj).__name__)
                    try:
                        mapper(obj, token_dispatch_input, output)
                    except Exception as exc:
                        self.note(f"layer {self.layer} {type(obj).__name__} mapping: {exc}")
                return output
            return call

        def gmm2(obj, mlp_compute_input, hidden_states, act_out_scale):
            if self.layer is not None:
                self.schemes.add(type(obj).__name__)
                if self.mapping is not None:
                    try:
                        self.observe_w2(mlp_compute_input, hidden_states, act_out_scale)
                    except Exception as exc:
                        self.note(f"layer {self.layer} GMM2: {exc}")
            return original_gmm2(obj, mlp_compute_input, hidden_states, act_out_scale)

        for cls, mapper in ((TokenDispatcherWithAllGather, self.map_allgather),
                            (TokenDispatcherWithAll2AllV, self.map_alltoall),
                            (TokenDispatcherWithMC2, self.map_mc2)):
            original = cls.token_dispatch
            self.patches.append((cls, "token_dispatch", original, True))
            cls.token_dispatch = dispatch(original, mapper)
        original_gmm2 = AscendW4A8MXFPDynamicFusedMoEMethod.apply_gmm2
        self.patches.append(
            (AscendW4A8MXFPDynamicFusedMoEMethod, "apply_gmm2", original_gmm2, True)
        )
        AscendW4A8MXFPDynamicFusedMoEMethod.apply_gmm2 = gmm2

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

    def observe_batch(self, batch):
        self.batch = None
        if batch.num_reqs != 1:
            raise ValueError(f"expected exactly one local request, got {batch.num_reqs}")
        rid = batch.req_ids[0]
        if not re.fullmatch(re.escape(self.request) + r"(?:-[a-zA-Z0-9]{8})?", rid):
            raise ValueError(f"unexpected request: {rid}")
        lo, hi = map(int, batch.query_start_loc_np[:2])
        if lo != 0 or hi != batch.num_tokens or batch.num_draft_tokens:
            raise ValueError("unexpected query span or speculative tokens")
        start = int(batch.num_computed_tokens_np[0])
        end = start + hi
        if not (0 <= start < end <= self.n):
            raise ValueError(f"scheduled beyond fixed prefill: {start}:{end}/{self.n}")
        if batch.positions[:hi].cpu().tolist() != list(range(start, end)):
            raise ValueError("runner position mismatch")
        if batch.input_ids[:hi].cpu().tolist() != self.ids[start:end]:
            raise ValueError("runner token mismatch")
        self.chunks.append((start, end))
        self.batch = (start, end)

    def ffn(self, li, name, x):
        if self.batch is None:
            return
        start, end = self.batch
        hi = end - start
        if x.ndim != 2 or x.shape[0] < hi or x.shape[1] != self.width:
            raise ValueError(f"layer {li} {name} has unaligned shape {tuple(x.shape)}")
        key = (li, name, start)
        if key in self.calls:
            raise ValueError(f"duplicate FFN forward: {key}")
        self.calls.add(key)
        for window, (span_start, span_end) in self.spans.items():
            lo = max(start, span_start)
            stop = min(end, span_end)
            if lo < stop:
                add_rows(
                    self.stats,
                    (name, window, li),
                    x[lo - start:stop - start].detach().cpu().float(),
                )

    def pre(self, li):
        def hook(_, args):
            self.layer, self.tags, self.mapping = li, None, None
            try:
                x = args[0]
                if self.ffn_only:
                    self.ffn(li, "ffn_in", x)
                    return
                # Communication is selected inside the MoE call, after this
                # module pre-hook. Build labels before that selection so every
                # staged dispatcher sees a valid tensor.
                tags = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
                if self.batch is not None:
                    start, end = self.batch
                    if end - start <= x.shape[0]:
                        positions = torch.arange(
                            start, end, dtype=torch.int32, device=x.device
                        )
                        selected = self.selected_mask(positions)
                        tags[:end - start][selected] = positions[selected] + 1
                self.tags = tags
                self.ffn(li, "ffn_in", x)
            except Exception as exc:
                self.note(exc)
        return hook

    def post(self, li):
        def hook(_, _args, out):
            try:
                self.ffn(li, "ffn_out", out)
            except Exception as exc:
                self.note(exc)
            finally:
                self.layer = self.tags = self.mapping = None
        return hook

    def map_allgather(self, dispatcher, inputs, output):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.device.device_op import DeviceOperator

        comm = _EXTRA_CTX.moe_comm_method
        # This is the same row layout used by the runtime's hash routing.
        gathered = comm.prepare_finalize.all_gather_input_ids(self.tags)
        relevant = gathered.nonzero().flatten()
        if relevant.numel() == 0:
            return
        ids = inputs.topk_ids
        expert_map = inputs.routing.expert_map
        if (ids.ndim != 2 or ids.shape[0] != gathered.numel() or expert_map is None
                or inputs.routing.global_redundant_expert_num or output.group_list_type != 1):
            raise ValueError("unsupported ALLGATHER routing layout")
        local = dispatcher.num_experts_local
        first = self.ep_rank * local
        last = first + local
        # Route exact FP32 row labels through the same native permutation.
        # Check its permutation metadata against the real quantized dispatch.
        labels = torch.arange(1, len(gathered) + 1, dtype=torch.float32, device=ids.device)
        labels = labels[:, None].expand(-1, 32).contiguous()
        permuted, indices, counts, _ = DeviceOperator.npu_moe_init_routing(
            labels, ids, scale=None, active_num=len(gathered) * ids.shape[1],
            expert_num=len(expert_map), expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[first, last], quant_mode=-1,
            act_quant_type=None,
        )
        real_counts = output.group_list.cpu().long()
        if (not torch.equal(indices, output.combine_metadata.expanded_row_idx)
                or not torch.equal(counts.cpu().long(), real_counts)
                or real_counts.numel() != local or (real_counts < 0).any()):
            raise ValueError("label permutation does not match real dispatch")
        total = int(real_counts.sum())
        if min(len(permuted), len(output.hidden_states)) < total:
            raise ValueError("expert counts exceed dispatch capacity")
        raw = permuted[:total, 0].cpu()
        row_ids = raw.long() - 1
        if (not torch.equal(raw, (row_ids + 1).float()) or
                (row_ids < 0).any() or (row_ids >= len(gathered)).any()):
            raise ValueError("dispatch returned invalid row labels")
        experts = torch.arange(first, last).repeat_interleave(real_counts)
        positions = gathered.cpu()[row_ids].long() - 1
        keep = self.selected_mask(positions)
        rows = keep.nonzero().flatten()
        # Independently compare the position/expert multiset against top-k
        # routing on valid source rows; routed padding is never counted.
        found = sorted(zip(positions[rows].tolist(), experts[rows].tolist()))
        topk = ids.index_select(0, relevant).cpu().tolist()
        labels = (gathered.index_select(0, relevant).cpu() - 1).tolist()
        expected = sorted((p, e) for p, ee in zip(labels, topk) for e in ee if first <= e < last)
        if found != expected:
            raise ValueError("labeled rows disagree with source top-k routes")
        self.mapping = (output.group_list, 1, len(output.hidden_states), rows,
                        positions[rows], experts[rows])
        if self.batch is not None:
            self.record_routes(labels, topk)

    def record_routes(self, positions, experts):
        for p, ids in zip(positions, experts, strict=True):
            key = (self.layer, p)
            if key in self.routes:
                raise ValueError(f"duplicate route observation: {key}")
            self.routes[key] = ids

    def has_tail(self, group):
        mark = self.tags.amax().reshape(1).clone()
        torch.distributed.all_reduce(mark, op=torch.distributed.ReduceOp.MAX, group=group)
        return mark

    def map_alltoall(self, dispatcher, inputs, output):
        import torch_npu

        topk_ids = inputs.topk_ids
        meta = output.combine_metadata
        # All EP ranks need the same decision about adding a tag collective.
        has_tail = self.has_tail(dispatcher.ep_group)
        if int(has_tail.item()) == 0:
            return
        device = topk_ids.device
        error = None
        try:
            if (output.group_list_type != 1 or inputs.routing.global_redundant_expert_num
                    or topk_ids.ndim != 2 or topk_ids.shape[0] != len(self.tags)):
                raise ValueError("unsupported AllToAll routing layout")
            # Verify the real permutation's (row, slot) indexing against
            # an independent run of the native operator on source row labels.
            n_rows, top_k = topk_ids.shape
            labels = torch.arange(n_rows, device=device, dtype=torch.float32)
            labels = labels[:, None].expand(-1, 32).contiguous()
            permuted, mapping = torch_npu.npu_moe_token_permute(
                labels, topk_ids, num_out_tokens=topk_ids.numel())
            if not torch.equal(mapping, meta.reversed_local_input_permutation_mapping):
                raise ValueError("local permutation metadata mismatch")
            source_flat = output_to_input_rows(mapping, topk_ids.numel())
            rows = source_flat // top_k
            if not torch.equal(permuted[:, 0], rows.to(permuted.dtype)):
                raise ValueError("local permutation does not identify (row, slot)")
            experts = topk_ids.flatten().index_select(0, source_flat).to(torch.int32)
            tags = torch.stack((self.tags.index_select(0, rows), experts), dim=1)
            send = [int(n) for n in meta.input_splits]
            recv = [int(n) for n in meta.output_splits]
            if sum(send) != len(tags):
                raise ValueError("local permutation length disagrees with send splits")
        except Exception as exc:
            error = exc
        failed = torch.full_like(has_tail, int(error is not None))
        torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX,
                                     group=dispatcher.ep_group)
        if int(failed.item()):
            raise ValueError(f"EP tag validation failed: {error or 'another rank rejected the mapping'}")
        received = torch.empty((sum(recv), 2), dtype=torch.int32, device=device)
        torch.distributed.all_to_all_single(received, tags.contiguous(), recv, send,
                                            group=dispatcher.ep_group)
        total = len(received)
        rev = meta.reversed_global_input_permutation_mapping
        if rev is not None and total:
            # rev maps each received row to its expert-grouped GMM row.
            # Invert it to index received metadata in GMM row order.
            received = received.cpu().index_select(
                0, output_to_input_rows(rev, total).cpu())
        else:
            received = received.cpu()
        first = dispatcher.local_expert_indices[0]
        local = len(dispatcher.local_expert_indices)
        groups = output.group_list.cpu().long()
        if groups.numel() != local or int(groups.sum()) != total or len(output.hidden_states) != total:
            raise ValueError("AllToAll group counts disagree with received splits")
        expected_experts = torch.arange(first, first + local).repeat_interleave(groups)
        if not torch.equal(received[:, 1].long(), expected_experts):
            raise ValueError("exchanged experts disagree with GMM2 grouping")
        positions = received[:, 0].long() - 1
        rows = self.selected_mask(positions).nonzero().flatten()
        self.mapping = (output.group_list, 1, total, rows, positions[rows], expected_experts[rows])
        selected = self.tags.nonzero().flatten()
        self.record_routes((self.tags[selected].cpu() - 1).tolist(),
                           topk_ids.index_select(0, selected).cpu().tolist())

    def map_mc2(self, dispatcher, inputs, output):
        import torch_npu

        tail = self.has_tail(dispatcher.ep_group)
        if not int(tail.item()):
            return
        source = inputs.hidden_states
        topk = inputs.topk_ids
        bad_layout = (source.ndim != 2 or topk.shape[0] != len(source) or len(source) < len(self.tags)
                      or inputs.routing.global_redundant_expert_num or inputs.routing.expert_map is None)
        failed = torch.full_like(tail, int(bool(bad_layout)))
        torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX,
                                     group=dispatcher.ep_group)
        if int(failed.item()):
            raise ValueError("unsupported MC2 routing layout")
        cfg = dispatcher.get_dispatch_mc2_kwargs(inputs)
        # Use the same MC2 dispatcher with BF16 labels. Separate base-256
        # digits are exactly representable in BF16. A quantization-dependent
        # permutation is accepted only if the real combine metadata agrees.
        labels = torch.zeros_like(source, dtype=torch.bfloat16)
        labels[:len(self.tags), 0] = self.tags % 256
        labels[:len(self.tags), 1] = (self.tags // 256) % 256
        labels[:len(self.tags), 2] = self.tags // 65536
        labels[:len(self.tags), 3] = (self.ep_rank + 1) * (self.tags > 0).to(torch.int32)
        cfg.update(x=labels, quant_mode=0, scales=None)
        cfg.pop("y_dtype", None)
        expanded, _, assist, group, recv, *_ = torch_npu.npu_moe_distribute_dispatch_v2(**cfg)
        meta = output.combine_metadata
        if (not torch.equal(assist, meta.assist_info_for_combine)
                or not torch.equal(group, output.group_list)
                or not torch.equal(recv, meta.ep_recv_counts)):
            raise ValueError("MC2 label dispatch metadata differs from the real dispatch")
        groups = group.cpu().long()
        group_type = output.group_list_type
        if group_type == 0:
            groups = torch.diff(groups, prepend=groups.new_zeros(1))
        local, remainder = divmod(len(inputs.routing.expert_map), dispatcher.ep_size)
        if remainder or groups.numel() != local or group_type not in (0, 1) or (groups < 0).any():
            raise ValueError("invalid MC2 expert groups")
        total = int(groups.sum())
        if min(len(expanded), len(output.hidden_states)) < total:
            raise ValueError("MC2 expert counts exceed dispatch capacity")
        tags = expanded[:total, :4].cpu().float()
        digits = tags.long()
        if not torch.equal(digits.float(), tags):
            raise ValueError("invalid MC2 label values")
        positions = digits[:, 0] + digits[:, 1] * 256 + digits[:, 2] * 65536 - 1
        rows = self.selected_mask(positions).nonzero().flatten()
        if (positions[rows] >= self.n).any() or (digits[rows, 3] <= 0).any():
            raise ValueError("invalid MC2 source positions")
        first = self.ep_rank * local
        experts = torch.arange(first, first + local).repeat_interleave(groups)
        self.mapping = (output.group_list, group_type, len(output.hidden_states), rows,
                        positions[rows], experts[rows])
        selected = self.tags.nonzero().flatten()
        self.record_routes((self.tags[selected].cpu() - 1).tolist(),
                           topk.index_select(0, selected).cpu().tolist())
        self.mc2_source_ranks.update(r - 1 for r in digits[rows, 3].unique().tolist())

    def observe_w2(self, compute, hidden, scale):
        counts, group_type, size, rows, positions, experts = self.mapping
        self.mapping = None
        if compute.group_list is not counts or compute.group_list_type != group_type or len(hidden) != size:
            raise ValueError("GMM2 rows differ from verified dispatch layout")
        if not len(rows):
            return
        values = grouped_rows(hidden, scale, rows, self.intermediate)
        for expert in experts.unique().tolist():
            for name, (start, end) in self.spans.items():
                mask = (
                    (experts == expert)
                    & (positions >= start)
                    & (positions < end)
                )
                if mask.any():
                    add_rows(self.stats, ("w2", self.layer, expert, name), values[mask])
        for position, expert in zip(positions.tolist(), experts.tolist(), strict=True):
            key = (self.layer, position, expert)
            self.hits[key] = self.hits.get(key, 0) + 1

    def save(self, phase):
        value = {"rank": self.rank, "ep_rank": self.ep_rank, "request": self.request,
                 "layers": len(self.layers), "errors": self.errors, "chunks": self.chunks,
                 "paths": sorted(self.paths), "schemes": sorted(self.schemes),
                 "routes": self.routes, "hits": self.hits,
                 "spans": {name: list(span) for name, span in self.spans.items()},
                 "mc2_source_ranks": sorted(self.mc2_source_ranks),
                 "stats": self.stats if phase == "done" else {}}
        atomic_save(value, self.directory / f"{phase}-{self.rank:03d}.pt")


class AscendProbeWorker:
    def ascend_probe_begin(
        self, directory, request, ids, spans, ffn_only, width, intermediate
    ):
        if getattr(self, "_ascend_probe", None) is not None:
            raise RuntimeError("probe already active")
        capture = Capture(
            self, directory, request, ids, spans, ffn_only, width, intermediate
        )
        self._ascend_probe = capture
        try:
            capture.install()
        except Exception as exc:
            capture.restore()
            capture.note(exc)
        capture.save("ready")

    def ascend_probe_end(self):
        capture = self._ascend_probe
        capture.restore()
        self._ascend_probe = None
        capture.save("done")
