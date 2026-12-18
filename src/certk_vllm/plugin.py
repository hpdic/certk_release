# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
"""CertK Two-Round Distributed & Single-GPU Cascade Plugin for vLLM 0.33.0.

Completely inert unless ``CERTK_VLLM=1`` or ``CERTK_PROFILE=1`` is set.

Modes under Decode Context Parallelism (DCP > 1):
  CERTK_DCP_MODE=short (default):
      Full two-round CertK-Short on prefill chunks with shard width > CERTK_DCP_LOCAL_MIN:
        - Round 1 (timed in indexer_scoring): R=4 FP8 compressed scoring, two-level
          radix-histogram lower bounds, m-quorum threshold reduction over the DCP group,
          fused candidate compaction, and exact H-head FP8 sparse rescoring.
        - Local sort (timed in local_topk): register-level 64-bit deterministic sorting
          by (score desc, global_id asc) matching vLLM's CuteDSL merge contract.
        - Round 2 (timed in merge_with_pack + candidate_all_gather): one-round certified
          short-list exchange of ceil(2k/DCP)+1 pairs with exact fallback on uncertified rows.
      Short chunks (width <= CERTK_DCP_LOCAL_MIN) use deployed H-head scoring plus Round-2
      certified short-list exchange when DCP >= 4.
  CERTK_DCP_MODE=dsa_short:
      Deployed H-head scoring + native local top-k + Round-2 certified short-list exchange.
  CERTK_DCP_MODE=legacy:
      Per-shard Stage-1/Stage-2 cascade + stock full all-gather merge.

Environment variables:
  CERTK_VLLM=1              Enable CertK hooks (default: 0 = inert).
  CERTK_PROFILE=1           Enable 6-bucket CUDA-event DCP profiler.
  CERTK_STUDENTS=<dir>      Directory with layer00.pt .. layerNN.pt ({wq, wp, act}).
  CERTK_DCP_MODE=short      short | dsa_short | legacy (default: short).
  CERTK_DCP_LOCAL_MIN=0     Min local shard width to invoke Stage-1 R=4 under DCP (0 = kp).
  CERTK_MULT=2              Stage-1 candidate multiplier k'/k (default: 2 -> k'=4096).
  CERTK_SP_THRESH=131072    Single-GPU switch from single-pass R=4 to matrix-free certk_topk.
  CERTK_MAX_MB=512          Max transient MB per sub-chunk for single-GPU ragged Stage-1.
  CERTK_CAP=0               Override single-GPU matrix-free candidate cap (0 = auto).
  CERTK_VERIFY=1            Check recall against deployed H-head DSA on subsampled rows.
  CERTK_HEADS=0             Optional training-free comparator (e.g. 32 for DSA H'=32).
"""
from __future__ import annotations

import functools
import math
import os
import re
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

_state: dict = {
    "env_q": None,           # (q_env_fp8 [T, R, 128], w_env [T, R], topk_tokens: int)
    "pending": None,         # single-GPU / legacy deferred prefill tuple
    "dcp_rescore": None,     # (marker, rescore_vals, cand_rel, counts, topk_tokens)
    "dcp_short_dense": None, # (logits, row_lens, topk_tokens)
    "dcp_short_ready": None, # (logits_or_marker, loc_sc, loc_id)
    "dcp_scores": None,      # (marker, selected_scores) for legacy DCP mode
    "calls": 0,
    "calls_sp": 0,
    "calls_mf": 0,
    "calls_dcp_short": 0,
    "calls_dcp_dsa_short": 0,
    "rows": 0,
    "overflow_rows": 0,
    "dcp_fallback_rows": 0,
    "dcp_certified_rows": 0,
    "verify_rows": 0,
    "verify_recall_sum": 0.0,
    "patched": False,
}


def enabled() -> bool:
    return os.environ.get("CERTK_VLLM", "0") == "1"


def stats() -> dict:
    skip = {
        "env_q", "pending", "dcp_rescore", "dcp_short_dense",
        "dcp_short_ready", "dcp_scores", "patched",
        "_dcp_world", "_dcp_rank", "_cp_interleave", "_certk_ext", "_fast_ops",
    }
    out = {k: v for k, v in _state.items() if k not in skip}
    if out["verify_rows"] > 0:
        out["verify_mean_recall"] = out["verify_recall_sum"] / out["verify_rows"]
    return out


def reset_stats() -> None:
    for k in (
        "calls", "calls_sp", "calls_mf", "calls_dcp_short", "calls_dcp_dsa_short",
        "rows", "overflow_rows", "dcp_fallback_rows", "dcp_certified_rows",
        "verify_rows",
    ):
        _state[k] = 0
    _state["verify_recall_sum"] = 0.0


def _log():
    from vllm.logger import init_logger
    return init_logger("vllm.certk")


def _dcp_group():
    from vllm.distributed.parallel_state import get_dcp_group
    return get_dcp_group()


def _dcp_world() -> int:
    w = _state.get("_dcp_world")
    if w is None:
        try:
            w = int(_dcp_group().world_size)
            _state["_dcp_world"] = w
        except Exception:
            return 1
    return w


def _dcp_rank() -> int:
    r = _state.get("_dcp_rank")
    if r is None:
        try:
            r = int(_dcp_group().rank_in_group)
            _state["_dcp_rank"] = r
        except Exception:
            return 0
    return r


def _cp_interleave() -> int:
    ci = _state.get("_cp_interleave")
    if ci is None:
        try:
            from vllm.config import get_current_vllm_config
            ci = int(get_current_vllm_config().parallel_config.cp_kv_cache_interleave_size)
            _state["_cp_interleave"] = ci
        except Exception:
            return 64
    return ci


def _fast_ops():
    mod = _state.get("_fast_ops")
    if mod is None:
        if _SRC_DIR not in sys.path:
            sys.path.insert(0, _SRC_DIR)
        import certk_fast_ops as mod
        _state["_fast_ops"] = mod
    return mod


def _certk_ext():
    ext = _state.get("_certk_ext")
    if ext is None:
        if _SRC_DIR not in sys.path:
            sys.path.insert(0, _SRC_DIR)
        import certk
        ext = certk.ext()
        _state["_certk_ext"] = ext
    return ext


def _quorum_ms(world: int) -> list[int]:
    ms = []
    m = 1
    while m <= world:
        ms.append(m)
        m *= 2
    if ms[-1] != world:
        ms.append(world)
    return ms


def _default_cap(n_keys: int, kp: int) -> int:
    env_cap = int(os.environ.get("CERTK_CAP", "0"))
    if env_cap > 0:
        return max(env_cap, kp)
    base = 16384 if n_keys <= 131072 else (24576 if n_keys <= 262144 else 32768)
    return max(base, 4 * kp)


def _interleaved_global_ids(rel: torch.Tensor, dcp_rank: int, dcp_world: int, interleave: int) -> torch.Tensor:
    """Map request-local shard column indices (int32, -1 invalid) to global token IDs."""
    valid = rel >= 0
    safe = rel.clamp(min=0).long()
    gid = (safe // interleave) * (dcp_world * interleave) + dcp_rank * interleave + (safe % interleave)
    return torch.where(valid, gid.to(torch.int32), -1)


# =============================================================================
# Hopper SM90a Triton Kernels (Ragged Stage-1 R=4 FP8 & Ragged Stage-2 H-Head FP8)
# =============================================================================

@triton.jit
def _r4_fp8_ragged_scores_kernel(
    q_ptr,          # [Q, 4, D] float8_e4m3fn, contiguous
    w_ptr,          # [Q, 4] float32, contiguous
    k_ptr,          # [N, D] float8_e4m3fn, contiguous
    ks_ptr,         # [N] float32, contiguous
    row_ks_ptr,     # [Q] int32 (inclusive start per query row)
    row_ke_ptr,     # [Q] int32 (exclusive end per query row)
    out_ptr,        # [Q, N] float32, contiguous
    Q,
    N,
    D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """Single-pass Hopper FP8 Tensor-Core rank-4 signed-ReLU ragged causal scorer."""
    pid_q = tl.program_id(0)
    pid_l = tl.program_id(1)
    q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    q_mask = q_offs < Q
    l_mask = l_offs < N

    r_ks = tl.load(row_ks_ptr + q_offs, mask=q_mask, other=0)
    r_ke = tl.load(row_ke_ptr + q_offs, mask=q_mask, other=0)

    tile_l_start = pid_l * BLOCK_L
    tile_l_end = tile_l_start + BLOCK_L
    max_ke = tl.max(tl.where(q_mask, r_ke, 0), axis=0)
    min_ks = tl.min(tl.where(q_mask, r_ks, N), axis=0)
    optr = out_ptr + q_offs[:, None].to(tl.int64) * N + l_offs[None, :]
    smask = q_mask[:, None] & l_mask[None, :]
    if tile_l_start >= max_ke or tile_l_end <= min_ks:
        tl.store(optr, tl.full((BLOCK_Q, BLOCK_L), float("-inf"), tl.float32), mask=smask)
        return

    offs_d = tl.arange(0, D)
    k_tile = tl.load(
        k_ptr + l_offs[:, None].to(tl.int64) * D + offs_d[None, :],
        mask=l_mask[:, None],
        other=0.0,
    )
    k_tile_t = tl.trans(k_tile)
    k_scale = tl.load(ks_ptr + l_offs, mask=l_mask, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_Q, BLOCK_L), dtype=tl.float32)
    for r in tl.static_range(0, 4):
        q_r = tl.load(
            q_ptr + (q_offs[:, None].to(tl.int64) * 4 + r) * D + offs_d[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        w_r = tl.load(w_ptr + q_offs.to(tl.int64) * 4 + r, mask=q_mask, other=0.0).to(tl.float32)
        dots = tl.dot(q_r, k_tile_t, out_dtype=tl.float32)
        acc += tl.maximum(dots, 0.0) * w_r[:, None]

    acc *= k_scale[None, :]
    valid = (l_offs[None, :] >= r_ks[:, None]) & (l_offs[None, :] < r_ke[:, None])
    acc = tl.where(valid, acc, float("-inf"))
    tl.store(optr, acc, mask=smask)


@triton.jit
def _sparse_dsa_rescore_ragged_fp8_kernel(
    q_ptr,          # [Q, H, D] float8_e4m3fn, contiguous
    w_ptr,          # [Q, H] float32 (q_scale already folded), contiguous
    k_ptr,          # [N, D] float8_e4m3fn, contiguous
    ks_ptr,         # [N] float32, contiguous
    cand_rel_ptr,   # [Q, KP] int32 (relative to row_ks, -1 padded), contiguous
    row_ks_ptr,     # [Q] int32
    row_ke_ptr,     # [Q] int32
    out_ptr,        # [Q, KP] float32, contiguous
    Q,
    KP,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_C: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
):
    """Constant-in-L Stage-2 Hopper FP8 Tensor-Core H-head sparse rescoring kernel."""
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    if pid_q >= Q:
        return

    r_ks = tl.load(row_ks_ptr + pid_q)
    r_ke = tl.load(row_ke_ptr + pid_q)
    row_len = r_ke - r_ks

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)

    q_ptrs = q_ptr + pid_q.to(tl.int64) * (H * D) + offs_h[:, None] * D + offs_d[None, :]
    q_tile_t = tl.trans(tl.load(q_ptrs))  # [D, H] fp8
    w_vec = tl.load(w_ptr + pid_q.to(tl.int64) * H + offs_h).to(tl.float32)

    c_base = pid_b * (BLOCK_C * TILES_PER_CTA)
    for it in tl.static_range(0, TILES_PER_CTA):
        c_offs = c_base + it * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < KP
        rel_idx = tl.load(cand_rel_ptr + pid_q.to(tl.int64) * KP + c_offs, mask=c_mask, other=-1)
        valid = c_mask & (rel_idx >= 0) & (rel_idx < row_len)
        g_col = tl.where(valid, r_ks + rel_idx, 0).to(tl.int64)

        k_tile = tl.load(k_ptr + g_col[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0.0)
        k_sc = tl.load(ks_ptr + g_col, mask=valid, other=0.0).to(tl.float32)

        dots = tl.dot(k_tile, q_tile_t, out_dtype=tl.float32)
        dots = tl.maximum(dots, 0.0)
        sc = tl.sum(dots * w_vec[None, :], axis=1) * k_sc
        sc = tl.where(valid, sc, float("-inf"))
        tl.store(out_ptr + pid_q.to(tl.int64) * KP + c_offs, sc, mask=c_mask)


def _stage1_compressed_r4(
    q_env: torch.Tensor,
    w_env: torch.Tensor,
    kv: torch.Tensor,
    kv_sf: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    max_row_len: int,
) -> torch.Tensor:
    """Compute compressed [Q, max_row_len] FP32 R=4 scores where col j is kv[ks[row]+j]."""
    fast = _fast_ops()
    Q = q_env.shape[0]
    row_lens = (ke - ks).to(torch.int32).contiguous()
    if int(ks[-1].item()) == 0:
        # Single-request contiguous chunk (ks == 0 everywhere): single launch.
        return fast.stage1_prefill(q_env.contiguous(), w_env.contiguous(), kv, kv_sf, row_lens, max_row_len)

    # Multi-request packed chunk: each distinct request shares a constant ks value.
    s1 = torch.full((Q, max_row_len), float("-inf"), dtype=torch.float32, device=q_env.device)
    uniq_ks, seg_counts = torch.unique_consecutive(ks, return_counts=True)
    off = 0
    for k0_t, cnt_t in zip(uniq_ks.tolist(), seg_counts.tolist()):
        k0 = int(k0_t)
        cnt = int(cnt_t)
        sl = slice(off, off + cnt)
        seg_lens = row_lens[sl]
        seg_w = int(seg_lens.max().item())
        if seg_w > 0:
            sub = fast.stage1_prefill(
                q_env[sl].contiguous(),
                w_env[sl].contiguous(),
                kv[k0 : k0 + seg_w],
                kv_sf[k0 : k0 + seg_w],
                seg_lens,
                seg_w,
            )
            s1[sl, :seg_w].copy_(sub)
        off += cnt
    return s1


def _dcp_quorum_bound(samples: torch.Tensor, ms: list[int]) -> torch.Tensor:
    """Reduce per-shard Stage-1 lower bounds across the DCP group into quorum threshold tau_1.

    Uses vLLM's GroupCoordinator.all_gather (pre-initialized PyNcclCommunicator) rather than
    PyTorch's ProcessGroupNCCL so no lazy second communicator is allocated under tight VRAM.
    """
    dcp = _dcp_group()
    world = dcp.world_size
    Q, J = samples.shape
    allv = dcp.all_gather(samples.contiguous(), dim=0).view(world, Q, J)
    if len(ms) == 1:
        return allv[:, :, 0].amax(0)
    return torch.stack([allv[:, :, j].topk(m, dim=0).values[-1] for j, m in enumerate(ms)]).amax(0)


def _rescore_sparse_scores(
    q_full: torch.Tensor,
    w_full: torch.Tensor,
    kv: torch.Tensor,
    kv_sf: torch.Tensor,
    cand_rel: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact H-head FP8 scores on cand_rel [Q, width] -> [Q, width] float32."""
    Q, H, D = q_full.shape
    KP = cand_rel.shape[1]
    assert D == 128 and H in (8, 16, 32, 64), f"CertK Stage-2 unsupported H={H}, D={D}"
    sc = torch.empty((Q, KP), dtype=torch.float32, device=q_full.device)
    block_c, tpc = 64, 8
    grid = (Q, triton.cdiv(KP, block_c * tpc))
    _sparse_dsa_rescore_ragged_fp8_kernel[grid](
        q_full.contiguous(),
        w_full.contiguous(),
        kv,
        kv_sf,
        cand_rel.contiguous(),
        ks.contiguous(),
        ke.contiguous(),
        sc,
        Q,
        KP,
        H=H,
        D=D,
        BLOCK_C=block_c,
        TILES_PER_CTA=tpc,
        num_warps=4,
        num_stages=2,
    )
    return sc


def _stage1_single_pass_ragged(
    q_env: torch.Tensor,
    w_env: torch.Tensor,
    kv: torch.Tensor,
    kv_sf: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    kp: int,
    orig_topk_op,
) -> torch.Tensor:
    """Single-GPU ragged single-pass FP8 R=4 Stage-1 top-k' selection."""
    Q = q_env.shape[0]
    N = kv.shape[0]
    max_mb = int(os.environ.get("CERTK_MAX_MB", "512"))
    q_step = max(64, (max_mb * 1024 * 1024) // max(1, 4 * N))
    q_step = min(Q, (q_step // 64) * 64 if q_step >= 64 else q_step)

    cand = torch.full((Q, kp), -1, dtype=torch.int32, device=q_env.device)
    scores_buf = torch.empty((q_step, N), dtype=torch.float32, device=q_env.device)
    bq, bl = 128, 128

    for a in range(0, Q, q_step):
        b = min(Q, a + q_step)
        nr = b - a
        sc = scores_buf[:nr]
        grid = (triton.cdiv(nr, bq), triton.cdiv(N, bl))
        _r4_fp8_ragged_scores_kernel[grid](
            q_env[a:b].contiguous(),
            w_env[a:b].contiguous(),
            kv,
            kv_sf,
            ks[a:b].contiguous(),
            ke[a:b].contiguous(),
            sc,
            nr,
            N,
            D=128,
            BLOCK_Q=bq,
            BLOCK_L=bl,
            num_warps=8,
            num_stages=3,
        )
        orig_topk_op(
            sc,
            ks[a:b].contiguous(),
            ke[a:b].contiguous(),
            cand[a:b],
            nr,
            sc.stride(0),
            sc.stride(1),
            kp,
        )
    return cand


def _stage1_matrix_free_contiguous(
    q_env: torch.Tensor,
    w_env: torch.Tensor,
    kv: torch.Tensor,
    kv_sf: torch.Tensor,
    ks0: int,
    ke0: int,
    kp: int,
    orig_topk_op,
) -> torch.Tensor:
    """Matrix-free 2-pass group-max exact Stage-1 top-k' on a contiguous causal request."""
    Q = q_env.shape[0]
    ke_end = ke0 + Q - 1
    kv_sub = kv[ks0:ke_end].contiguous()
    ks_sub = kv_sf[ks0:ke_end].contiguous()
    L_sub = kv_sub.shape[0]
    t0 = ke0 - ks0 - 1
    cap = min(L_sub, _default_cap(L_sub, kp))
    ext = _certk_ext()

    cand, _, _, over, _ = ext.certk_topk(
        q_env.contiguous(), kv_sub, ks_sub, t0, kp, cap, w_env.contiguous()
    )
    if bool(over.any()):
        r_idx = over.nonzero().flatten()
        _state["overflow_rows"] += int(r_idx.numel())
        r_ks = torch.zeros(r_idx.numel(), dtype=torch.int32, device=q_env.device)
        r_ke = (t0 + 1 + r_idx.to(torch.int32)).contiguous()
        cand_fb = _stage1_single_pass_ragged(
            q_env.index_select(0, r_idx),
            w_env.index_select(0, r_idx),
            kv_sub,
            ks_sub,
            r_ks,
            r_ke,
            kp,
            orig_topk_op,
        )
        cand.index_copy_(0, r_idx, cand_fb)
    return cand


def _stage2_sparse_rescore(
    q_full: torch.Tensor,
    w_full: torch.Tensor,
    kv: torch.Tensor,
    kv_sf: torch.Tensor,
    cand_rel: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    out_indices: torch.Tensor,
    orig_topk_op,
    return_selected_scores: bool = False,
) -> torch.Tensor | None:
    """Constant-in-L H-head FP8 sparse rescore of k' candidates -> final top-k relative indices."""
    Q = q_full.shape[0]
    KP = cand_rel.shape[1]
    sc = _rescore_sparse_scores(q_full, w_full, kv, kv_sf, cand_rel, ks, ke)

    lo = torch.zeros(Q, dtype=torch.int32, device=sc.device)
    hi = torch.full((Q,), KP, dtype=torch.int32, device=sc.device)
    loc = torch.full((Q, topk), -1, dtype=torch.int32, device=sc.device)
    orig_topk_op(sc, lo, hi, loc, Q, sc.stride(0), sc.stride(1), topk)

    safe_loc = loc.clamp(min=0).long()
    gathered = cand_rel.gather(1, safe_loc)
    sel_sc = sc.gather(1, safe_loc)
    valid = (loc >= 0) & (gathered >= 0) & torch.isfinite(sel_sc)
    out_indices[:Q, :topk].copy_(torch.where(valid, gathered, -1))

    if return_selected_scores:
        return torch.where(valid, sel_sc, float("-inf"))
    return None


def _is_contiguous_causal(ks: torch.Tensor, ke: torch.Tensor) -> tuple[bool, int, int]:
    Q = ks.shape[0]
    if Q <= 1:
        return False, 0, 0
    ks0 = int(ks[0].item())
    ke0 = int(ke[0].item())
    if not bool((ks == ks0).all()):
        return False, 0, 0
    exp_ke = torch.arange(ke0, ke0 + Q, dtype=ke.dtype, device=ke.device)
    if not bool((ke == exp_ke).all()):
        return False, 0, 0
    return True, ks0, ke0


def _verify_against_deployed(
    q_full: torch.Tensor,
    kv: torch.Tensor,
    kv_sf: torch.Tensor,
    w_full: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    got: torch.Tensor,
    topk: int,
    orig_logits_fn,
    orig_topk_op,
    extra_args=(),
    extra_kwargs=None,
):
    """CERTK_VERIFY=1: measure live top-k recall vs deployed H-head DSA on subsampled rows."""
    extra_kwargs = extra_kwargs or {}
    Q = got.shape[0]
    n_chk = min(Q, 64)
    idx_rows = torch.linspace(0, Q - 1, n_chk, dtype=torch.long, device=q_full.device)
    qs = q_full.index_select(0, idx_rows).contiguous()
    ws = w_full.index_select(0, idx_rows).contiguous()
    rks = ks.index_select(0, idx_rows).contiguous()
    rke = ke.index_select(0, idx_rows).contiguous()
    lg = orig_logits_fn((qs, None), (kv, kv_sf), ws, rks, rke, *extra_args, **extra_kwargs)
    row_ends = (rke - rks).to(torch.int32)
    ref = torch.full((n_chk, topk), -1, dtype=torch.int32, device=q_full.device)
    orig_topk_op(lg, torch.zeros_like(row_ends), row_ends, ref, n_chk, lg.stride(0), lg.stride(1), topk)
    got_sub = got.index_select(0, idx_rows)
    rec_sum = 0.0
    for i in range(n_chk):
        a = set(int(x) for x in got_sub[i].tolist() if x >= 0)
        b = set(int(x) for x in ref[i].tolist() if x >= 0)
        rec_sum += (len(a & b) / len(b)) if b else 1.0
    _state["verify_rows"] += n_chk
    _state["verify_recall_sum"] += rec_sum
    if _state["calls"] <= 5 or _state["calls"] % 64 == 0:
        mean_r = _state["verify_recall_sum"] / _state["verify_rows"]
        _log().info(
            "CertK verify: batch recall=%.4f | cumulative=%.4f (%d rows, N=%d, H=%d)",
            rec_sum / n_chk, mean_r, _state["verify_rows"], kv.shape[0], q_full.shape[1],
        )


def _run_certk_prefill_single_gpu(pending, out, num_rows: int, topk: int, orig_topk_op):
    q_full, (kv, kv_sf), w_full, ks, ke, q_env, w_env, orig_logits_fn, extra_args, extra_kwargs, marker = pending
    R = num_rows
    q_full, w_full = q_full[:R], w_full[:R]
    q_env, w_env = q_env[:R], w_env[:R]
    ks, ke = ks[:R].contiguous(), ke[:R].contiguous()
    N = kv.shape[0]
    mult = int(os.environ.get("CERTK_MULT", "2"))
    kp = mult * topk
    dcp = _dcp_world() > 1

    if N <= kp:
        lg = orig_logits_fn((q_full.contiguous(), None), (kv, kv_sf), w_full.contiguous(), ks, ke, *extra_args, **extra_kwargs)
        row_ends = (ke - ks).to(torch.int32)
        orig_topk_op(lg, torch.zeros_like(row_ends), row_ends, out, R, lg.stride(0), lg.stride(1), topk)
        if dcp:
            col = out[:R, :topk].long().clamp(min=0)
            sc = torch.where(out[:R, :topk] >= 0, lg.gather(1, col), float("-inf"))
            _state["dcp_scores"] = (marker, sc)
        return

    sp_thresh = int(os.environ.get("CERTK_SP_THRESH", "131072"))
    use_mf = False
    ks0 = ke0 = 0
    if (not dcp) and (N > sp_thresh):
        use_mf, ks0, ke0 = _is_contiguous_causal(ks, ke)
        if use_mf and (ke0 - ks0) <= 4 * kp:
            use_mf = False

    if use_mf:
        cand_rel = _stage1_matrix_free_contiguous(q_env, w_env, kv, kv_sf, ks0, ke0, kp, orig_topk_op)
        _state["calls_mf"] += 1
    else:
        cand_rel = _stage1_single_pass_ragged(q_env, w_env, kv, kv_sf, ks, ke, kp, orig_topk_op)
        _state["calls_sp"] += 1

    sel_scores = _stage2_sparse_rescore(
        q_full, w_full, kv, kv_sf, cand_rel, ks, ke, topk, out, orig_topk_op, return_selected_scores=dcp
    )
    _state["calls"] += 1
    _state["rows"] += R
    if os.environ.get("CERTK_VERIFY") == "1" and not dcp:
        _verify_against_deployed(
            q_full, kv, kv_sf, w_full, ks, ke, out[:R, :topk], topk, orig_logits_fn, orig_topk_op, extra_args, extra_kwargs
        )
    if dcp:
        _state["dcp_scores"] = (marker, sel_scores)


# =============================================================================
# Model Load & vLLM 0.33.0 Monkey-Patching
# =============================================================================

def _attach_certk_envelopes(model, students_dir: str) -> int:
    """Attach distilled R=4 signed envelope weights onto every Indexer module."""
    attached = 0
    for name, mod in model.named_modules():
        idx = getattr(mod, "indexer", None)
        if idx is None or not hasattr(idx, "wq_b") or not hasattr(idx, "wk_weights_proj"):
            continue
        hit = re.search(r"layers\.(\d+)\.", name + ".")
        if hit is None:
            continue
        li = int(hit.group(1))
        fp = os.path.join(students_dir, f"layer{li:02d}.pt")
        if not os.path.exists(fp):
            continue
        st = torch.load(fp, map_location="cpu", weights_only=False)
        wq = st["wq"]
        wp = st["wp"]
        r = int(wp.shape[0])
        assert r == 4, f"Expected R=4 CertK student in {fp}, got R={r}"
        assert wq.shape[0] == r * idx.head_dim, (fp, wq.shape, idx.head_dim)
        dev = idx.wk_weights_proj.weight.device
        dt = idx.wk_weights_proj.weight.dtype
        idx._certk_wq = wq.to(device=dev, dtype=dt).contiguous()
        idx._certk_wp = wp.to(device=dev, dtype=dt).contiguous()
        idx._certk_r = r
        idx._certk_layer = li
        _wrap_indexer_forward(idx)
        if hasattr(mod, "_sparse_indexer_and_attn"):
            _wrap_v32_attention(mod, idx)
        attached += 1
    return attached


def _apply_fewer_heads(model, target_h: int) -> int:
    """Optional comparator baseline: training-free DSA H'=target_h by weight norm."""
    import torch.nn as nn

    class _Proj(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)

        def forward(self, x):
            return F.linear(x, self.weight), None

    done = 0
    for name, mod in model.named_modules():
        idx = getattr(mod, "indexer", None)
        if idx is None or not hasattr(idx, "wq_b") or not hasattr(idx, "wk_weights_proj"):
            continue
        if idx.n_head <= target_h:
            continue
        D = idx.head_dim
        wk = idx.wk_weights_proj.weight[:D].detach()
        wp = idx.wk_weights_proj.weight[D:].detach()
        order = wp.float().norm(dim=-1).argsort(descending=True)[:target_h]
        wqb = idx.wq_b.weight
        if wqb.dtype == torch.bfloat16:
            wq_full = wqb.view(idx.n_head, D, -1)
        else:
            eye = torch.eye(idx.q_lora_rank, device=wk.device, dtype=wk.dtype)
            wq_full = idx.wq_b(eye)[0].T.contiguous().view(idx.n_head, D, -1)
        wq_new = wq_full[order].reshape(target_h * D, -1).to(wk.device, wk.dtype)
        wp_new = wp[order] * math.sqrt(target_h / idx.n_head)
        idx.wq_b = _Proj(wq_new)
        idx.wk_weights_proj = _Proj(torch.cat([wk, wp_new.to(wk.device, wk.dtype)], dim=0))
        idx.n_head = target_h
        idx.n_head_scale = target_h ** -0.5
        done += 1
    return done


def _wrap_indexer_forward(idx):
    """Wrap Indexer.forward to compute and stash Stage-1 (q_env_fp8, w_env, topk_tokens)."""
    if getattr(idx, "_certk_fwd_wrapped", False):
        return
    orig_fwd = idx.forward
    from vllm.model_executor.layers.sparse_attn_indexer import fused_indexer_q_rope_quant

    @functools.wraps(orig_fwd)
    def wrapped_forward(hidden_states, qr, positions, rotary_emb):
        if not torch.cuda.is_current_stream_capturing():
            q_env = F.linear(qr, idx._certk_wq).view(-1, idx._certk_r, idx.head_dim)
            w_env = F.linear(hidden_states, idx._certk_wp)
            q_env_fp8, w_env_f32 = fused_indexer_q_rope_quant(
                positions,
                q_env,
                rotary_emb.cos_sin_cache,
                w_env,
                idx.softmax_scale,
                idx._certk_r ** -0.5,
                rotary_emb.is_neox_style,
            )
            _state["env_q"] = (q_env_fp8, w_env_f32, int(idx.topk_tokens))
        else:
            _state["env_q"] = None
        try:
            return orig_fwd(hidden_states, qr, positions, rotary_emb)
        finally:
            _state["env_q"] = None

    idx.forward = wrapped_forward
    idx._certk_fwd_wrapped = True


def _wrap_v32_attention(attn_mod, idx):
    """Wrap NVIDIA fused DeepseekV32Attention so Stage-1 (q_env_fp8, w_env) is stashed before sparse_attn_indexer."""
    if getattr(attn_mod, "_certk_v32_wrapped", False):
        return
    orig_fwd = attn_mod.forward
    orig_sia = attn_mod._sparse_indexer_and_attn
    from vllm.model_executor.layers.sparse_attn_indexer import fused_indexer_q_rope_quant

    @functools.wraps(orig_fwd)
    def wrapped_attn_fwd(positions, hidden_states, *args, **kwargs):
        prev_hs = _state.get("_v32_hs")
        _state["_v32_hs"] = hidden_states
        try:
            return orig_fwd(positions, hidden_states, *args, **kwargs)
        finally:
            _state["_v32_hs"] = prev_hs

    @functools.wraps(orig_sia)
    def wrapped_sia(positions, q_c, *args, **kwargs):
        hs = _state.get("_v32_hs")
        if hs is not None and q_c.shape[0] > 1 and not torch.cuda.is_current_stream_capturing():
            rope = attn_mod.indexer_rope_emb
            q_env = F.linear(q_c, idx._certk_wq).view(-1, idx._certk_r, idx.head_dim)
            w_env = F.linear(hs, idx._certk_wp)
            q_env_fp8, w_env_f32 = fused_indexer_q_rope_quant(
                positions,
                q_env,
                rope.cos_sin_cache,
                w_env,
                idx.softmax_scale,
                idx._certk_r ** -0.5,
                rope.is_neox_style,
            )
            _state["env_q"] = (q_env_fp8, w_env_f32, int(idx.topk_tokens))
        else:
            _state["env_q"] = None
        try:
            return orig_sia(positions, q_c, *args, **kwargs)
        finally:
            _state["env_q"] = None

    attn_mod.forward = wrapped_attn_fwd
    attn_mod._sparse_indexer_and_attn = wrapped_sia
    attn_mod._certk_v32_wrapped = True


def _pack_dcp(scores, topk_indices, dcp_rank: int, dcp_world_size: int, cp_interleave: int):
    idx = topk_indices.long()
    valid = idx >= 0
    safe = idx.clamp(min=0)
    gid = (
        (safe // cp_interleave) * (dcp_world_size * cp_interleave)
        + dcp_rank * cp_interleave
        + safe % cp_interleave
    )
    packed = torch.empty((*topk_indices.shape, 2), dtype=torch.float32, device=topk_indices.device)
    packed[..., 0] = torch.where(valid, scores, float("-inf"))
    packed[..., 1] = torch.where(valid, gid, -1).float()
    return packed



@triton.jit
def _pack_short_send_k(
    sc_ptr, id_ptr, out_ptr,
    sc_s0, id_s0, out_s0,
    Q, TAKE: tl.constexpr, HAS_SENT: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= Q:
        return
    base_sc = sc_ptr + row * sc_s0
    base_id = id_ptr + row * id_s0
    base_out = out_ptr + row * out_s0
    for off in range(0, TAKE, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < TAKE
        s = tl.load(base_sc + cols, mask=m, other=-float("inf"))
        i = tl.load(base_id + cols, mask=m, other=-1).to(tl.float32)
        tl.store(base_out + cols * 2, s, mask=m)
        tl.store(base_out + cols * 2 + 1, i, mask=m)
    if HAS_SENT:
        sent_s = tl.load(base_sc + TAKE)
    else:
        sent_s = tl.full((), -float("inf"), dtype=tl.float32)
    tl.store(base_out + TAKE * 2, sent_s)
    tl.store(base_out + TAKE * 2 + 1, tl.full((), -1.0, dtype=tl.float32))


@triton.jit
def _cert_check_copy_k(
    gath_ptr, head_ptr, failed_ptr, fb_cnt_ptr,
    g_s0, h_s0,
    Q, TOPK, DCP_W: tl.constexpr, TAKE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= Q:
        return
    g_base = gath_ptr + row * g_s0
    h_base = head_ptr + row * h_s0
    stride_r = TAKE + 1
    unsent = tl.full((), -float("inf"), dtype=tl.float32)
    for r in range(DCP_W):
        sv = tl.load(g_base + (r * stride_r + TAKE) * 2)
        unsent = tl.maximum(unsent, sv)
    cnt = tl.zeros((), dtype=tl.int32)
    for r in range(DCP_W):
        g_r = g_base + (r * stride_r) * 2
        h_r = h_base + (r * TAKE) * 2
        for off in range(0, TAKE, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            m = cols < TAKE
            s = tl.load(g_r + cols * 2, mask=m, other=-float("inf"))
            i = tl.load(g_r + cols * 2 + 1, mask=m, other=-1.0)
            tl.store(h_r + cols * 2, s, mask=m)
            tl.store(h_r + cols * 2 + 1, i, mask=m)
            valid = m & (s > unsent) & (i >= 0.0)
            cnt += tl.sum(valid.to(tl.int32), axis=0)
    cert = (cnt >= TOPK) | (unsent == -float("inf"))
    fail = ~cert
    tl.store(failed_ptr + row, fail)
    tl.atomic_add(fb_cnt_ptr, fail.to(tl.int32))


def _fused_pack_short_send(loc_sc: torch.Tensor, loc_id: torch.Tensor, take: int) -> torch.Tensor:
    Q, K = loc_sc.shape
    send = torch.empty((Q, take + 1, 2), dtype=torch.float32, device=loc_sc.device)
    _pack_short_send_k[(Q,)](
        loc_sc, loc_id, send,
        loc_sc.stride(0), loc_id.stride(0), send.stride(0),
        Q, TAKE=take, HAS_SENT=(take < K), BLOCK=256, num_warps=4,
    )
    return send


def _fused_cert_check_copy(gathered: torch.Tensor, dcp_w: int, take: int, topk: int):
    Q = gathered.shape[0]
    head_c = torch.empty((Q, dcp_w * take, 2), dtype=torch.float32, device=gathered.device)
    failed = torch.empty((Q,), dtype=torch.bool, device=gathered.device)
    fb_cnt = torch.zeros((1,), dtype=torch.int32, device=gathered.device)
    _cert_check_copy_k[(Q,)](
        gathered, head_c, failed, fb_cnt,
        gathered.stride(0), head_c.stride(0),
        Q, topk, DCP_W=dcp_w, TAKE=take, BLOCK=256, num_warps=4,
    )
    return head_c, failed, fb_cnt

def _split_indexer_prefill_chunks(
    compressed_seq_lens_cpu, prefill_query_lens_cpu, workspace_size, max_logits_bytes, request_offset=0
):
    """Size vLLM prefill sub-chunks for CertK's shard-local transient memory footprint.

    Stock vLLM budgets sub-chunks using global sequence length L even under DCP > 1,
    over-fragmenting 256K-1M prefills into 8-32 sub-chunks per layer. Dividing by
    dcp_world_size (using uniform global lengths so every rank builds identical chunks)
    cuts collective round-trips by up to DCPx while strictly bounding transient memory.
    """
    dcp_w = _dcp_world()
    env_mb = int(os.environ.get("CERTK_MAX_MB", "0"))
    if env_mb > 0:
        budget = env_mb * 1024 * 1024
    elif dcp_w > 1:
        budget = min(max_logits_bytes, 512 * 1024 * 1024)
    else:
        budget = max_logits_bytes
    mult = int(os.environ.get("CERTK_MULT", "2"))
    kp = mult * 2048
    sp_thresh = int(os.environ.get("CERTK_SP_THRESH", "131072"))

    def row_bytes(n: int) -> int:
        if n <= 0:
            return 1
        if dcp_w > 1:
            w = max(1, (n + dcp_w - 1) // dcp_w)
            return 4 * w
        if n > sp_thresh:
            return 8 * _default_cap(n, kp) + 4 * kp
        return 4 * min(n, sp_thresh)

    chunks = []
    n = len(compressed_seq_lens_cpu)
    end = 0
    while end < n:
        start, chunk_m, chunk_n = end, 0, 0
        while end < n:
            q, s = int(prefill_query_lens_cpu[end]), int(compressed_seq_lens_cpu[end])
            new_m, new_n = chunk_m + q, chunk_n + s
            if new_n <= workspace_size and new_m * row_bytes(new_n) <= budget:
                chunk_m, chunk_n = new_m, new_n
                end += 1
            else:
                break
        if end == start:
            chunk_m, chunk_n = int(prefill_query_lens_cpu[end]), int(compressed_seq_lens_cpu[end])
            end += 1
        req_slice = slice(start + request_offset, end + request_offset)
        max_q = max(1, budget // row_bytes(chunk_n)) if chunk_n > 0 else max(1, chunk_m)
        if max_q > 128:
            max_q -= max_q % 128
        for q_off in range(0, chunk_m, max_q):
            chunks.append((req_slice, slice(q_off, q_off + min(max_q, chunk_m - q_off))))
    return chunks


def patch_vllm():
    """vLLM 0.33.0 plugin entry point. Installs CertK hooks BEFORE DCP profiler."""
    if enabled() and not _state["patched"]:
        _install_certk_hooks()
    if os.environ.get("CERTK_PROFILE", "0") == "1":
        from .dcp_profiler import install_dcp_profiler
        install_dcp_profiler()
    return bool(_state["patched"])


def _install_certk_hooks():
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers import sparse_attn_indexer as sai
    from vllm.model_executor.model_loader import base_loader
    from vllm.v1.attention.backends.mla import indexer as mla_indexer

    log = _log()
    students_dir = os.environ.get("CERTK_STUDENTS", "")
    fewer_heads = int(os.environ.get("CERTK_HEADS", "0"))
    dcp_mode = os.environ.get("CERTK_DCP_MODE", "short").lower()
    mult = int(os.environ.get("CERTK_MULT", "2"))
    local_min_env = int(os.environ.get("CERTK_DCP_LOCAL_MIN", "0"))

    # 1. Hook model loading to attach CertK R=4 students (not required for dsa_short)
    orig_post = getattr(
        base_loader.process_weights_after_loading,
        "_certk_original",
        base_loader.process_weights_after_loading,
    )

    @functools.wraps(orig_post)
    def process_weights_after_loading(model, model_config, target_device):
        orig_post(model, model_config, target_device)
        if fewer_heads > 0:
            n = _apply_fewer_heads(model, fewer_heads)
            log.info("CertK comparator DSA H'=%d applied to %d layers", fewer_heads, n)
        elif students_dir:
            n = _attach_certk_envelopes(model, students_dir)
            log.info("CertK R=4 envelopes loaded from %s onto %d layers", students_dir, n)
        elif dcp_mode == "dsa_short":
            log.info("CertK dsa_short mode active (no student envelopes needed)")
        elif dcp_mode == "stock_split":
            log.info("CertK stock_split baseline: stock vLLM selection with shard-aware sub-chunking only")
        else:
            raise RuntimeError("CERTK_VLLM=1 requires CERTK_STUDENTS=<dir>, CERTK_DCP_MODE=dsa_short, or CERTK_HEADS=<H'>")

    process_weights_after_loading._certk_original = orig_post
    base_loader.process_weights_after_loading = process_weights_after_loading

    if fewer_heads > 0:
        _state["patched"] = True
        return

    # Fair-baseline mode: leave vLLM's scoring, local top-k, all-gather, and merge untouched and
    # install only the shard-aware prefill sub-chunking of hook 5 below.
    if dcp_mode == "stock_split":
        B = mla_indexer.DeepseekV32IndexerMetadataBuilder
        if not hasattr(B, "_certk_original_split"):
            B._certk_original_split = B.__dict__["_split_indexer_prefill_chunks"]
            B._split_indexer_prefill_chunks = staticmethod(_split_indexer_prefill_chunks)
        _state["patched"] = True
        log.info("CertK vLLM 0.33.0 plugin enabled (mode=stock_split: shard-aware sub-chunking only)")
        return

    # 2. Hook prefill logits (bucket: indexer_scoring)
    orig_logits = getattr(sai.fp8_fp4_mqa_logits, "_certk_original", sai.fp8_fp4_mqa_logits)

    @functools.wraps(orig_logits)
    def wrapped_mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs):
        qv, qs = q
        if (
            qs is not None
            or qv.dtype != torch.float8_e4m3fn
            or qv.dim() != 3
            or qv.shape[1] not in (32, 64)
            or kv[0].dtype != torch.float8_e4m3fn
            or kv[1].dtype != torch.float32
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs)

        dcp_w = _dcp_world()
        Q = qv.shape[0]
        row_lens = (cu_seqlen_ke - cu_seqlen_ks).to(torch.int32)
        kv_len = int(kv[0].shape[0])
        # Under DCP>1, args[0] is GLOBAL chunk.max_seqlen_k while kv[0].shape[0] is
        # chunk.max_local_total_seq_lens (identical across all DCP ranks).
        if dcp_w > 1:
            max_row_len = kv_len
            # Use global args[0] // dcp_w for collective branch gating so all DCP ranks
            # make the exact same boolean decision even when local shard widths differ by cp_interleave.
            gate_len = (int(args[0]) // dcp_w) if (args and isinstance(args[0], int)) else kv_len
        else:
            max_row_len = min(kv_len, int(args[0])) if (args and isinstance(args[0], int)) else min(kv_len, int(row_lens.max().item()))
            gate_len = max_row_len

        # Distributed DCP > 1 paths (CertK-Short or DSA-Short)
        if dcp_w > 1 and dcp_mode in ("short", "dsa_short"):
            env_q = _state.get("env_q")
            topk = env_q[2] if env_q is not None else 2048
            kp = mult * topk
            local_min = max(kp, local_min_env)

            # Eq. (7) crossover gate: use uniform gate_len (identical on all DCP ranks) so all
            # ranks make the exact same collective branch decision.
            use_r4 = (dcp_mode == "short") and (env_q is not None) and (gate_len > local_min)
            if not use_r4:
                lg = orig_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs)
                if (dcp_mode == "dsa_short" and dcp_w >= 4) or (dcp_mode == "short" and dcp_w >= 8):
                    _state["dcp_short_dense"] = (lg, row_lens, topk)
                return lg

            q_env_full, w_env_full, _ = env_q
            if Q == q_env_full.shape[0]:
                qe_sl, we_sl = q_env_full, w_env_full
            else:
                s0 = qv.stride(0)
                if s0 <= 0 or qv.storage_offset() % s0 != 0:
                    return orig_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs)
                row_start = qv.storage_offset() // s0
                row_end = row_start + Q
                if 0 <= row_start and row_end <= q_env_full.shape[0]:
                    qe_sl, we_sl = q_env_full[row_start:row_end], w_env_full[row_start:row_end]
                else:
                    return orig_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs)

            fast = _fast_ops()
            s1 = _stage1_compressed_r4(qe_sl, we_sl, kv[0], kv[1], cu_seqlen_ks, cu_seqlen_ke, max_row_len)
            ms = _quorum_ms(dcp_w)
            ranks = [math.ceil(kp / m) for m in ms]
            big = s1.numel() >= (1 << 22) or max(ranks) >= 8192
            stats_fn = fast.order_stats_lb if big else fast.order_stats
            tau = _dcp_quorum_bound(stats_fn(s1, ranks), ms)
            # Bound compaction buffer to avoid multi-GiB allocation at 512K-1M under tight KV utilization.
            cap_init = min(max_row_len, max(4 * (kp // dcp_w), 4096))
            compact_fn = fast.compact_par if max_row_len >= 16384 else fast.compact_fused
            idx_all, counts = compact_fn(s1, tau, cap_init)
            cmax = int(counts.max().item())
            if cmax > cap_init:
                idx_all, counts = compact_fn(s1, tau, cmax)
            del s1
            width = max(1, cmax)
            if width > idx_all.shape[1]:
                pad = torch.full((Q, width - idx_all.shape[1]), -1, dtype=torch.int32, device=qv.device)
                cand_rel = torch.cat((idx_all, pad), dim=1)
            elif width < idx_all.shape[1]:
                cand_rel = idx_all[:, :width].contiguous()
            else:
                cand_rel = idx_all
            del idx_all
            rescore_vals = _rescore_sparse_scores(qv, weights, kv[0], kv[1], cand_rel, cu_seqlen_ks, cu_seqlen_ke)

            marker = torch.empty((Q, 0), dtype=torch.float32, device=qv.device)
            _state["dcp_rescore"] = (marker, rescore_vals, cand_rel, counts, topk)
            _state["calls"] += 1
            _state["calls_dcp_short"] += 1
            _state["rows"] += Q
            if _state["calls_dcp_short"] == 1:
                log.info(
                    "CertK-Short vLLM 0.33.0 active: Q=%d, W=%d, H=%d, k'=%d, DCP=%d, mean_cand=%.1f",
                    Q, max_row_len, qv.shape[1], kp, dcp_w, float(counts.float().mean().item()),
                )
            return marker

        # Single-GPU or legacy DCP path
        env_q = _state.get("env_q")
        if env_q is None:
            return orig_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs)
        q_env_full, w_env_full, _ = env_q
        if Q == q_env_full.shape[0]:
            qe_sl, we_sl = q_env_full, w_env_full
        else:
            s0 = qv.stride(0)
            if s0 <= 0 or qv.storage_offset() % s0 != 0:
                return orig_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs)
            row_start = qv.storage_offset() // s0
            row_end = row_start + Q
            if 0 <= row_start and row_end <= q_env_full.shape[0]:
                qe_sl, we_sl = q_env_full[row_start:row_end], w_env_full[row_start:row_end]
            else:
                return orig_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs)
        marker = torch.empty((Q, 0), dtype=torch.float32, device=qv.device)
        _state["pending"] = (
            marker, qv, kv, weights, cu_seqlen_ks, cu_seqlen_ke, qe_sl, we_sl, orig_logits, args, kwargs
        )
        return marker

    wrapped_mqa_logits._certk_original = orig_logits
    sai.fp8_fp4_mqa_logits = wrapped_mqa_logits

    # 3. Hook top_k_per_row_prefill (bucket: local_topk)
    orig_topk = getattr(ops, "_certk_original_top_k_per_row_prefill", ops.top_k_per_row_prefill)

    @functools.wraps(orig_topk)
    def wrapped_topk(logits, cu_seqlen_ks, cu_seqlen_ke, raw_topk_indices, num_rows, stride0, stride1, topk_tokens):
        res = _state.get("dcp_rescore")
        if res is not None and logits is res[0]:
            _state["dcp_rescore"] = None
            _, rescore_vals, cand_rel, counts, _ = res
            fast = _fast_ops()
            gid = _interleaved_global_ids(cand_rel, _dcp_rank(), _dcp_world(), _cp_interleave())
            loc_sc, loc_id = fast.sorted_pairs(rescore_vals, gid, topk_tokens, counts=counts)
            _state["dcp_short_ready"] = (logits, loc_sc, loc_id)
            return

        dense = _state.get("dcp_short_dense")
        if dense is not None and logits is dense[0]:
            _state["dcp_short_dense"] = None
            orig_topk(logits, cu_seqlen_ks, cu_seqlen_ke, raw_topk_indices, num_rows, stride0, stride1, topk_tokens)
            fast = _fast_ops()
            w = logits.shape[1]
            col_rel = torch.arange(w, dtype=torch.int32, device=logits.device)
            colmap = _interleaved_global_ids(col_rel, _dcp_rank(), _dcp_world(), _cp_interleave())
            loc_sc, loc_id = fast.sorted_pairs(
                logits[:num_rows], colmap, topk_tokens, cols=raw_topk_indices[:num_rows, :topk_tokens]
            )
            _state["dcp_short_ready"] = (logits, loc_sc, loc_id)
            _state["calls_dcp_dsa_short"] += 1
            return

        p = _state.get("pending")
        if p is not None and logits is p[0]:
            _state["pending"] = None
            _run_certk_prefill_single_gpu(p[1:] + (p[0],), raw_topk_indices, num_rows, topk_tokens, orig_topk)
            return

        return orig_topk(logits, cu_seqlen_ks, cu_seqlen_ke, raw_topk_indices, num_rows, stride0, stride1, topk_tokens)

    ops._certk_original_top_k_per_row_prefill = orig_topk
    ops.top_k_per_row_prefill = wrapped_topk

    # 4. Hook DCP global merge (bucket: merge_with_pack + candidate_all_gather)
    orig_merge = getattr(sai._merge_dcp_topk_global, "_certk_original", sai._merge_dcp_topk_global)

    @functools.wraps(orig_merge)
    def wrapped_merge(logits, topk_indices, topk_tokens, dcp_rank, dcp_world_size, cp_interleave, row_starts=None):
        sr = _state.get("dcp_short_ready")
        if dcp_world_size > 1 and sr is not None and sr[0] is logits:
            _state["dcp_short_ready"] = None
            _, loc_sc, loc_id = sr
            from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
                stable_topk_from_gathered_candidates_cutedsl,
            )
            dcp_grp = _dcp_group()
            Q = loc_sc.shape[0]
            alpha = float(os.environ.get("CERTK_SHORT_ALPHA", "2.0"))
            take = min(topk_tokens, math.ceil(alpha * topk_tokens / dcp_world_size))
            if take == topk_tokens:
                send = torch.stack((loc_sc, loc_id.float()), dim=-1).contiguous()
                gathered = dcp_grp.all_gather(send, dim=1)
                stable_topk_from_gathered_candidates_cutedsl(gathered.contiguous(), topk_tokens, out=topk_indices)
                _state["dcp_certified_rows"] += Q
                return

            send = _fused_pack_short_send(loc_sc, loc_id, take)
            # GroupCoordinator.all_gather(send, dim=1) -> [Q, dcp_world_size * (take + 1), 2]
            gathered = dcp_grp.all_gather(send, dim=1)
            head_c, failed, fb_cnt = _fused_cert_check_copy(gathered, dcp_world_size, take, topk_tokens)
            n_fb = int(fb_cnt.item())
            stable_topk_from_gathered_candidates_cutedsl(head_c, topk_tokens, out=topk_indices)
            _state["dcp_certified_rows"] += Q - n_fb
            if n_fb > 0:
                _state["dcp_fallback_rows"] += n_fb
                full_send = torch.stack((loc_sc[failed], loc_id[failed].float()), dim=-1).contiguous()
                fb_gathered = dcp_grp.all_gather(full_send, dim=1)
                fb_out = topk_indices.new_empty((n_fb, topk_tokens))
                stable_topk_from_gathered_candidates_cutedsl(fb_gathered.contiguous(), topk_tokens, out=fb_out)
                topk_indices[failed] = fb_out
            return

        st = _state.get("dcp_scores")
        if dcp_world_size <= 1 or st is None or st[0] is not logits:
            return orig_merge(logits, topk_indices, topk_tokens, dcp_rank, dcp_world_size, cp_interleave, row_starts)
        _state["dcp_scores"] = None
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
            stable_topk_from_gathered_candidates_cutedsl,
        )
        packed = _pack_dcp(st[1], topk_indices, dcp_rank, dcp_world_size, cp_interleave)
        gathered = _dcp_group().all_gather(packed, dim=1)
        stable_topk_from_gathered_candidates_cutedsl(gathered, topk_tokens, out=topk_indices)

    wrapped_merge._certk_original = orig_merge
    sai._merge_dcp_topk_global = wrapped_merge

    # 5. Hook shard-aware prefill sub-chunking for legacy and short modes (_dcp_world is queried lazily at build time)
    # CERTK_SPLIT_ALL=1 also gives dsa_short the same sub-chunking (fair DSA-Short baseline).
    split_all = os.environ.get("CERTK_SPLIT_ALL", "0") == "1"
    if os.environ.get("CERTK_SPLIT", "1") != "0" and (dcp_mode in ("legacy", "short") or split_all):
        B = mla_indexer.DeepseekV32IndexerMetadataBuilder
        if not hasattr(B, "_certk_original_split"):
            B._certk_original_split = B.__dict__["_split_indexer_prefill_chunks"]
            B._split_indexer_prefill_chunks = staticmethod(_split_indexer_prefill_chunks)

    _state["patched"] = True
    log.info(
        "CertK vLLM 0.33.0 plugin enabled (mode=%s, students=%s, mult=%d, local_min=%d)",
        dcp_mode, students_dir or "none", mult, local_min_env,
    )
