# SPDX-FileCopyrightText: Copyright (c) 2026, Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
"""CUDA-event instrumentation of the installed vLLM 0.33.0 NVIDIA V3.2 path."""
import functools
import os

import torch
import torch.distributed as dist

CATEGORIES = ("indexer_scoring", "local_topk", "candidate_all_gather", "merge_with_pack", "flash_mla")
_installed = False
_target = None
_current = None
_steps = {}
_inside_merge = False


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def start(batch, chunk):
    global _target
    _steps.clear()
    _target = (batch, chunk)


def finish(layers):
    global _target
    _target = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    dist.barrier()
    summary = {}
    for phase in ("prefill", "decode"):
        step = _steps.get(phase)
        # All ranks must agree on the same step before timing reductions.
        n = torch.tensor(int(step is not None),device="cuda")
        dist.all_reduce(n)
        if n.item() != dist.get_world_size():
            raise RuntimeError(f"No complete {phase} step at the requested batch on every rank")
        buckets = {name:0.0 for name in CATEGORIES}
        count = {}
        local_err = ""
        data = None
        try:
            for idx_ev, (key, a, b) in enumerate(step["events"]):
                try:
                    dt = a.elapsed_time(b)
                except Exception as ev_exc:
                    print(f"[DP.finish WARN] rank {dist.get_rank()} {phase} event#{idx_ev} key={key}: {ev_exc}", flush=True)
                    dt = 0.0
                buckets[key] += dt
                count[key] = count.get(key, 0) + 1
            # Long prefill chunks may split the indexer into several row chunks per layer.
            if any(count.get(key,0) == 0 or (key != 'candidate_all_gather' and count[key] % layers) or count[key] < layers for key in CATEGORIES):
                local_err = f"rank {dist.get_rank()} {phase} expected a positive multiple of {layers} calls per component, saw {count}"
            else:
                raw_merge = buckets["merge_with_pack"] - buckets["candidate_all_gather"]
                if raw_merge < -0.5:
                    local_err = f"rank {dist.get_rank()} {phase} merge<all_gather: {buckets['merge_with_pack']:.4f} < {buckets['candidate_all_gather']:.4f}"
                else:
                    buckets["merge_with_pack"] = max(0.0, raw_merge)
                    total = step["begin"].elapsed_time(step["end"])
                    rest = total - sum(buckets.values())
                    if rest < -0.5:
                        local_err = f"rank {dist.get_rank()} {phase} overlapping timings: buckets={buckets}, total={total:.4f}, rest={rest:.4f}"
                    else:
                        data = [*buckets.values(), max(0.0, rest), total]
        except Exception as exc:
            local_err = f"rank {dist.get_rank()} {phase} {type(exc).__name__}: {exc}"
        err_flag = torch.tensor([1 if local_err else 0], dtype=torch.int32, device="cuda")
        dist.all_reduce(err_flag)
        if err_flag.item() > 0:
            if local_err:
                print(f"[DP.finish ERROR] {local_err}", flush=True)
            raise RuntimeError(local_err or "peer rank DP.finish error")
        t_local = torch.tensor(data, dtype=torch.float64, device="cuda")
        t_all = torch.empty((dist.get_world_size(), len(data)), dtype=torch.float64, device="cuda")
        dist.all_gather_into_tensor(t_all, t_local)
        samples = t_all.cpu().tolist()
        # Use the slowest whole step for an additive decomposition and also give component maxima.
        slowest = max(range(len(samples)),key=lambda i:samples[i][-1])
        names = (*CATEGORIES,"rest_of_step","total")
        ms = dict(zip(names,samples[slowest]))
        detail_ms = {}
        detail_calls = {}
        for dk, a, b in step.get("detail_events", []):
            try:
                detail_ms[dk] = detail_ms.get(dk, 0.0) + a.elapsed_time(b)
                detail_calls[dk] = detail_calls.get(dk, 0) + 1
            except Exception:
                pass
        summary[phase] = dict(ms=ms, max_rank_ms=dict(zip(names,map(max,zip(*samples)))),
                              slowest_rank=slowest, calls=count, scheduled_tokens=step["tokens"],
                              shares={k:v/ms["total"] for k,v in ms.items() if k!="total"})
        if detail_ms:
            summary[phase]["detail_ms_rank0"] = {k: round(v, 2) for k, v in detail_ms.items()}
            summary[phase]["detail_calls_rank0"] = detail_calls
    return summary


def install_dcp_profiler():
    global _installed
    if _installed or os.getenv("CERTK_PROFILE") != "1":
        return False
    from vllm import _custom_ops as ops
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.model_executor.layers import sparse_attn_indexer as sai
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    def hook(owner, name, bucket, phase=None):
        original = getattr(owner,name)
        @functools.wraps(original)
        def dispatch(*args, **kwargs):
            global _inside_merge
            if _current is None or (bucket=="candidate_all_gather" and not _inside_merge):
                return original(*args,**kwargs)
            if phase:
                _current["phases"].add(phase)
            before = event()
            previous = _inside_merge
            if bucket == "merge_with_pack":
                _inside_merge = True
            try:
                return original(*args,**kwargs)
            finally:
                _current["events"].append((bucket,before,event()))
                _inside_merge = previous
        setattr(owner,name,dispatch)

    hook(sai,"fp8_fp4_mqa_logits","indexer_scoring","prefill")
    hook(sai,"fp8_fp4_paged_mqa_logits","indexer_scoring","decode")
    hook(ops,"top_k_per_row_prefill","local_topk")
    hook(SparseIndexerTopk,"forward","local_topk")
    hook(sai,"_merge_dcp_topk_global","merge_with_pack")
    hook(GroupCoordinator,"all_gather","candidate_all_gather")
    hook(FlashMLASparseImpl,"forward_mqa","flash_mla")
    if os.getenv("CERTK_PROFILE_DETAIL") == "1":
        def detail_hook(owner, name, dkey):
            orig_fn = getattr(owner, name, None)
            if orig_fn is None:
                return
            @functools.wraps(orig_fn)
            def _wrap(*args, **kwargs):
                if _current is None or _inside_merge:
                    return orig_fn(*args, **kwargs)
                b = event()
                try:
                    return orig_fn(*args, **kwargs)
                finally:
                    _current.setdefault("detail_events", []).append((dkey, b, event()))
            setattr(owner, name, _wrap)
        detail_hook(GroupCoordinator, "all_reduce", "tp_all_reduce")
        detail_hook(GroupCoordinator, "reduce_scatter", "dcp_reduce_scatter")
        detail_hook(GroupCoordinator, "all_to_all", "comm_all_to_all")
        # Also capture non-merge all_gather (e.g. DCP Q-gather or EP allgather)
        orig_ag = GroupCoordinator.all_gather
        @functools.wraps(orig_ag)
        def _ag_detail(*args, **kwargs):
            if _current is None or _inside_merge:
                return orig_ag(*args, **kwargs)
            b = event()
            try:
                return orig_ag(*args, **kwargs)
            finally:
                _current.setdefault("detail_events", []).append(("other_all_gather", b, event()))
        GroupCoordinator.all_gather = _ag_detail

    def save():
        global _current
        if _current is None:
            return
        phases = _current["phases"]
        batch,chunk = _target
        if phases == {"decode"} and _current["tokens"] == batch:
            _steps["decode"] = _current
        if phases == {"prefill"} and _current["tokens"] == chunk:
            _steps["prefill"] = _current
        _current = None

    original_execute = GPUModelRunner.execute_model
    @functools.wraps(original_execute)
    def execute(self,scheduler_output,*args,**kwargs):
        global _current
        if _target:
            tokens = scheduler_output.total_num_scheduled_tokens
            _current = dict(begin=event(),events=[],phases=set(),tokens=tokens) if tokens in _target else None
        out = original_execute(self,scheduler_output,*args,**kwargs)
        if _current is not None:
            _current["end"] = event()
            if out is not None:
                save()
        return out
    GPUModelRunner.execute_model = execute
    original_sample = GPUModelRunner.sample_tokens
    @functools.wraps(original_sample)
    def sample(*args,**kwargs):
        out = original_sample(*args,**kwargs)
        if _current is not None:
            _current["end"] = event()
            save()
        return out
    GPUModelRunner.sample_tokens = sample
    _installed = True
    return True
