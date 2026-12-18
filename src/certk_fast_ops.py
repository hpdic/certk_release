# SPDX-FileCopyrightText: Copyright (c) 2026, Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for the local candidate list and the radix order statistics of CertK selection.

Scores and global ids are packed into one int64 key per entry: the high 32 bits are the float
mapped to an order-preserving int32, the low 32 bits are 2^31-1-id. Larger key means larger
score, then smaller id, which is vLLM's DCP merge order. Invalid entries (id < 0 or score -inf)
get the smallest key and unpack to (-inf, -1). Keys are unique per row, so any exact top-k or
sort of them is deterministic and equals a stable sort by (score desc, id asc)."""
import torch
import triton
import triton.language as tl

INVALID_PY = -(1 << 31)
INVALID = tl.constexpr(INVALID_PY)


@triton.jit
def _pack_keys(scores, s_stride, cols, c_stride, colmap, m_stride, keys, width,
               GATHER: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = j < width
    if GATHER:
        c = tl.load(cols + row * c_stride + j, mask=inside, other=-1)
    else:
        c = j
    ok = inside & (c >= 0)
    cc = tl.where(ok, c, 0).to(tl.int64)
    s = tl.load(scores + row * s_stride + cc, mask=ok, other=float("-inf"))
    g = tl.load(colmap + row * m_stride + cc, mask=ok, other=-1)
    ok = ok & (g >= 0) & (s > float("-inf"))
    i = s.to(tl.int32, bitcast=True)
    k32 = tl.where(ok, i ^ ((i >> 31) & 0x7FFFFFFF), INVALID)
    lo = tl.where(ok, 2147483647 - g, 0).to(tl.int64)
    tl.store(keys + row * width + j, (k32.to(tl.int64) << 32) + lo, mask=inside)


@triton.jit
def _unpack_keys(keys, vals, ids, total, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = j < total
    key = tl.load(keys + j, mask=inside, other=0)
    k32 = (key >> 32).to(tl.int32)
    lo = key - (k32.to(tl.int64) << 32)
    valid = k32 != INVALID
    i = k32 ^ ((k32 >> 31) & 0x7FFFFFFF)
    tl.store(vals + j, tl.where(valid, i.to(tl.float32, bitcast=True), float("-inf")), mask=inside)
    tl.store(ids + j, tl.where(valid, (2147483647 - lo).to(tl.int32), -1), mask=inside)


@triton.jit
def _sorted_pairs_small(scores, s_stride, cols, c_stride, colmap, m_stride, vals, ids, width, counts,
                        GATHER: tl.constexpr, W: tl.constexpr, KOUT: tl.constexpr, MODE: tl.constexpr):
    """One program per row: pack, sort descending in registers, unpack; keep the first KOUT (width <= W)."""
    row = tl.program_id(0)
    # MODE 1: only rows with at most W valid leading columns; MODE 2: only rows with more than KOUT.
    if MODE == 1:
        if tl.load(counts + row) > W:
            return
    if MODE == 2:
        if tl.load(counts + row) <= KOUT:
            return
    j = tl.arange(0, W)
    inside = j < width
    if GATHER:
        c = tl.load(cols + row * c_stride + j, mask=inside, other=-1)
    else:
        c = j
    ok = inside & (c >= 0)
    cc = tl.where(ok, c, 0).to(tl.int64)
    s = tl.load(scores + row * s_stride + cc, mask=ok, other=float("-inf"))
    g = tl.load(colmap + row * m_stride + cc, mask=ok, other=-1)
    ok = ok & (g >= 0) & (s > float("-inf"))
    i = s.to(tl.int32, bitcast=True)
    k32 = tl.where(ok, i ^ ((i >> 31) & 0x7FFFFFFF), INVALID)
    lo = tl.where(ok, 2147483647 - g, 0).to(tl.int64)
    key = tl.sort((k32.to(tl.int64) << 32) + lo, descending=True)
    k32 = (key >> 32).to(tl.int32)
    lo = key - (k32.to(tl.int64) << 32)
    valid = k32 != INVALID
    i = k32 ^ ((k32 >> 31) & 0x7FFFFFFF)
    tl.store(vals + row * KOUT + j, tl.where(valid, i.to(tl.float32, bitcast=True), float("-inf")), mask=j < KOUT)
    tl.store(ids + row * KOUT + j, tl.where(valid, (2147483647 - lo).to(tl.int32), -1), mask=j < KOUT)


def sorted_pairs(scores, colmap, k, cols=None, counts=None):
    """Top-k of each row by (score desc, global id asc), as (scores f32, ids int32), padded with (-inf, -1).

    scores [n, W] f32. colmap maps a column to its global id: [W] shared by all rows or [n, W].
    cols [n, C] int32 optionally selects columns first (entries < 0 are ignored)."""
    assert scores.dtype == torch.float32, scores.dtype  # keys use the float32 bit pattern
    n = scores.shape[0]
    width = cols.shape[1] if cols is not None else scores.shape[1]
    if counts is not None and cols is None and k == 2048 and 2048 < width <= 4096:
        # Candidate rows hold `counts` valid leading columns. Rows with <= 2048 sort 2048 wide;
        # only the rest (usually few) sort 4096 wide. Both launches decide per row on the GPU.
        vals = torch.empty((n, k), dtype=torch.float32, device=scores.device)
        ids = torch.empty((n, k), dtype=torch.int32, device=scores.device)
        m_stride = colmap.stride(0) if colmap.dim() == 2 else 0
        for W, mode, warps in ((2048, 1, 8), (4096, 2, 16)):
            _sorted_pairs_small[(n,)](scores, scores.stride(0), scores, 0, colmap, m_stride, vals, ids,
                                      min(width, W), counts, GATHER=False, W=W, KOUT=k, MODE=mode, num_warps=warps)
        return vals, ids
    if width <= 4096 and k <= 4096:
        W = max(k, triton.next_power_of_2(width))
        vals = torch.empty((n, k), dtype=torch.float32, device=scores.device)
        ids = torch.empty((n, k), dtype=torch.int32, device=scores.device)
        _sorted_pairs_small[(n,)](
            scores, scores.stride(0), cols if cols is not None else scores, cols.stride(0) if cols is not None else 0,
            colmap, colmap.stride(0) if colmap.dim() == 2 else 0, vals, ids, width, scores,
            GATHER=cols is not None, W=W, KOUT=k, MODE=0, num_warps=16 if W > 2048 else 8)
        return vals, ids
    keys = torch.empty((n, width), dtype=torch.int64, device=scores.device)
    block = 1024
    _pack_keys[(n, triton.cdiv(width, block))](
        scores, scores.stride(0), cols if cols is not None else scores, cols.stride(0) if cols is not None else 0,
        colmap, colmap.stride(0) if colmap.dim() == 2 else 0, keys, width,
        GATHER=cols is not None, BLOCK=block)
    if width > k:
        top = torch.topk(keys, k, dim=1, sorted=True).values
    else:
        top = keys.sort(dim=1, descending=True).values
        if width < k:
            top = torch.cat((top, top.new_full((n, k - width), INVALID_PY << 32)), 1)
    vals = torch.empty((n, k), dtype=torch.float32, device=scores.device)
    ids = torch.empty((n, k), dtype=torch.int32, device=scores.device)
    top = top.contiguous()
    _unpack_keys[(triton.cdiv(n * k, block),)](top, vals, ids, n * k, BLOCK=block)
    return vals, ids


def order_stats(sc, ranks):
    """r-th largest entry of each row for every r in ranks (-inf if the row is shorter than r).

    One multi-block top-k of the largest rank replaces one single-block kthvalue per rank."""
    w = sc.shape[1]
    top = torch.topk(sc, min(max(ranks), w), dim=1, sorted=True).values
    cols = [top[:, r - 1] if r <= w else sc.new_full((sc.shape[0],), -torch.inf) for r in ranks]
    return torch.stack(cols, 1).contiguous()


# ---------------------------------------------------------------------------------------------
# Round-1 lower bounds by a two-level radix histogram, and a fused threshold compaction.
#
# order_stats_lb(sc, ranks) returns, for every row and rank r, a value lb <= the r-th largest entry
# such that at least r entries are >= lb. Substituting these for the exact order statistics keeps
# the quorum bound valid (each rank still holds >= ceil(k'/m) scores >= its sample), so tau can only
# decrease and the candidate set can only grow. The value is the lower edge of the 22-bit key prefix
# that holds the r-th largest entry (11 + 11 bits of the order-preserving int32 key).

NB = 2048


@triton.jit
def _key32(x):
    i = x.to(tl.int32, bitcast=True)
    return i ^ ((i >> 31) & 0x7FFFFFFF)


@triton.jit
def _hist1(sc, stride, width, hist, per, BLOCK: tl.constexpr, NBINS: tl.constexpr, B1: tl.constexpr):
    # Each program covers `per` consecutive blocks of its row and adds its histogram once.
    row = tl.program_id(0).to(tl.int64)
    kinf = _key32(tl.full((1,), float("-inf"), tl.float32))
    binf = tl.sum((kinf >> (32 - B1)) + (NBINS // 2), 0)
    acc = tl.zeros((NBINS,), dtype=tl.int32)
    for blk in range(tl.program_id(1) * per, tl.program_id(1) * per + per):
        j = blk * BLOCK + tl.arange(0, BLOCK)
        inside = j < width
        k = _key32(tl.load(sc + row * stride + j, mask=inside, other=float("-inf")))
        h = tl.histogram((k >> (32 - B1)) + (NBINS // 2), NBINS)
        # Out-of-range lanes were loaded as -inf; remove them from the bin of -inf.
        pad = tl.sum((~inside).to(tl.int32), 0)
        acc += h - tl.where(tl.arange(0, NBINS) == binf, pad, 0)
    tl.atomic_add(hist + row * NBINS + tl.arange(0, NBINS), acc, sem="relaxed")


@triton.jit
def _find(hist, ranks, sel, need, J: tl.constexpr, NBINS: tl.constexpr):
    row = tl.program_id(0)
    b = tl.arange(0, NBINS)
    h = tl.load(hist + row * NBINS + b)
    total = tl.sum(h, 0)
    above_incl = total - tl.cumsum(h, 0) + h          # entries with bin >= b
    for jj in tl.static_range(J):
        r = tl.load(ranks + jj)
        bj = tl.sum((above_incl >= r).to(tl.int32), 0) - 1
        cnt_ge = tl.sum(tl.where(b == bj, above_incl, 0), 0)
        hb = tl.sum(tl.where(b == bj, h, 0), 0)
        tl.store(sel + row * J + jj, bj)
        tl.store(need + row * J + jj, r - (cnt_ge - hb))  # rank within bin bj, counted from its top


@triton.jit
def _hist2(sc, stride, width, sel, hist, per, pidx, pval, pcnt, pcap, J: tl.constexpr, BLOCK: tl.constexpr,
           NBINS: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr, JP: tl.constexpr,
           PRESEL: tl.constexpr, JMAX: tl.constexpr):
    # One pass over the row's blocks builds all J second-level histograms (was one pass per rank).
    row = tl.program_id(0).to(tl.int64)
    jr = tl.arange(0, JP)
    bsel = tl.load(sel + row * J + jr, mask=jr < J, other=-1)
    acc = tl.zeros((JP, NBINS), dtype=tl.int32)
    for blk in range(tl.program_id(1) * per, tl.program_id(1) * per + per):
        j = blk * BLOCK + tl.arange(0, BLOCK)
        inside = j < width
        x = tl.load(sc + row * stride + j, mask=inside, other=float("-inf"))
        k = _key32(x)
        b = (k >> (32 - B1)) + (1 << (B1 - 1))
        sub = (k >> (32 - B1 - B2)) & (NBINS - 1)
        if PRESEL:
            # Keep every finite entry at or above the first-level bin of the largest rank: the final
            # threshold is never below that bin's lower edge, so this is a superset of the candidates.
            bmax = tl.sum(tl.where(jr == JMAX, bsel, 0), 0)
            keep = inside & (b >= bmax) & (x > float("-inf"))
            nk = tl.sum(keep.to(tl.int32), 0)
            if nk > 0:
                base = tl.atomic_add(pcnt + row, nk, sem="relaxed")
                pos = base + tl.cumsum(keep.to(tl.int32), 0) - 1
                m = keep & (pos < pcap)
                tl.store(pidx + row * pcap + pos, j, mask=m)
                tl.store(pval + row * pcap + pos, x, mask=m)
        for jj in tl.static_range(J):
            bj = tl.sum(tl.where(jr == jj, bsel, 0), 0)
            hit = inside & (b == bj)
            h = tl.histogram(tl.where(hit, sub, 0), NBINS)
            h = h - tl.where(tl.arange(0, NBINS) == 0, tl.sum((~hit).to(tl.int32), 0), 0)
            acc += tl.where(jr[:, None] == jj, h[None, :], 0)
    ptr = hist + (row * J + jr[:, None]) * NBINS + tl.arange(0, NBINS)[None, :]
    tl.atomic_add(ptr, acc, mask=jr[:, None] < J, sem="relaxed")


@triton.jit
def _final(hist, sel, need, out, ranks, width, J: tl.constexpr, NBINS: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, NBINS)
    for jj in tl.static_range(J):
        h = tl.load(hist + (row * J + jj) * NBINS + c)
        above_incl = tl.sum(h, 0) - tl.cumsum(h, 0) + h
        r = tl.load(need + row * J + jj)
        cj = tl.sum((above_incl >= r).to(tl.int32), 0) - 1
        bj = tl.load(sel + row * J + jj)
        k = ((bj - (1 << (B1 - 1))) << (32 - B1)) | (cj << (32 - B1 - B2))
        i = k ^ ((k >> 31) & 0x7FFFFFFF)
        v = i.to(tl.float32, bitcast=True)
        v = tl.where(v == v, v, float("-inf"))  # the prefix below -inf decodes to NaN
        rr = tl.load(ranks + jj)
        tl.store(out + row * J + jj, tl.where(rr <= width, v, float("-inf")))


_I32 = {}


def _cached_i32(values, device):
    """Small int32 constant tensors kept on the device (a host->device copy per call stalls the stream)."""
    key = (values, str(device))
    if key not in _I32:
        _I32[key] = torch.tensor(values, dtype=torch.int32, device=device)
    return _I32[key]


_SMS = {}


def _sm_count(device):
    key = str(device)
    if key not in _SMS:
        _SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[key]


@triton.jit
def _final1(sel, out, ranks, width, J: tl.constexpr, NBINS: tl.constexpr, B1: tl.constexpr):
    """One-level bound: the lower edge of the first-level bin that holds the r-th largest entry."""
    row = tl.program_id(0)
    for jj in tl.static_range(J):
        bj = tl.load(sel + row * J + jj)
        k = (bj - (NBINS // 2)) << (32 - B1)
        i = k ^ ((k >> 31) & 0x7FFFFFFF)
        v = i.to(tl.float32, bitcast=True)
        v = tl.where(v == v, v, float("-inf"))
        rr = tl.load(ranks + jj)
        tl.store(out + row * J + jj, tl.where(rr <= width, v, float("-inf")))


def order_stats_lb(sc, ranks, b1=12, b2=10, block=2048, levels=2, presel_cap=None):
    """Lower bounds on the r-th largest entry of each row (see the section comment); -inf if r > width.
    b1 and b2 are the key bits resolved by the two histogram levels (the bound keeps b1 + b2 bits)."""
    n, w = sc.shape
    NB1, NB2 = 1 << b1, 1 << b2
    J = len(ranks)
    rk = _cached_i32(tuple(min(r, w) for r in ranks), sc.device)
    rk_raw = _cached_i32(tuple(ranks), sc.device)
    h1 = torch.zeros((n, NB1), dtype=torch.int32, device=sc.device)
    nblk = triton.cdiv(w, block)
    splits = min(nblk, max(1, triton.cdiv(2 * _sm_count(sc.device), n)))
    per = triton.cdiv(nblk, splits)
    grid = (n, triton.cdiv(nblk, per))
    _hist1[grid](sc, sc.stride(0), w, h1, per, BLOCK=block, NBINS=NB1, B1=b1)
    sel = torch.empty((n, J), dtype=torch.int32, device=sc.device)
    need = torch.empty((n, J), dtype=torch.int32, device=sc.device)
    _find[(n,)](h1, rk, sel, need, J=J, NBINS=NB1)
    if levels == 1:
        out = torch.empty((n, J), dtype=torch.float32, device=sc.device)
        _final1[(n,)](sel, out, rk_raw, w, J=J, NBINS=NB1, B1=b1)
        return out
    h2 = torch.zeros((n, J, NB2), dtype=torch.int32, device=sc.device)
    if presel_cap:
        pidx = torch.empty((n, presel_cap), dtype=torch.int32, device=sc.device)
        pval = torch.empty((n, presel_cap), dtype=torch.float32, device=sc.device)
        pcnt = torch.zeros(n, dtype=torch.int32, device=sc.device)
    else:
        pidx = pval = pcnt = h2
    _hist2[grid](sc, sc.stride(0), w, sel, h2, per, pidx, pval, pcnt, presel_cap or 0, J=J, BLOCK=block,
                 NBINS=NB2, B1=b1, B2=b2, JP=triton.next_power_of_2(J),
                 PRESEL=bool(presel_cap), JMAX=max(range(J), key=lambda j: ranks[j]))
    out = torch.empty((n, J), dtype=torch.float32, device=sc.device)
    _final[(n,)](h2, sel, need, out, rk_raw, w, J=J, NBINS=NB2, B1=b1, B2=b2)
    if presel_cap:
        return out, (pidx, pval, pcnt, presel_cap)
    return out


@triton.jit
def _filter_presel(pidx, pval, pcnt, pcap, tau, out, out_stride, counts, BLOCK: tl.constexpr):
    """Per row: the preselected entries >= tau, compacted to the front of out; also the count."""
    row = tl.program_id(0)
    t = tl.load(tau + row)
    n = tl.minimum(tl.load(pcnt + row), pcap)
    base = 0
    for start in range(0, n, BLOCK):
        j = start + tl.arange(0, BLOCK)
        m = j < n
        v = tl.load(pval + row * pcap + j, mask=m, other=float("-inf"))
        c = tl.load(pidx + row * pcap + j, mask=m, other=-1)
        keep = m & (v >= t)
        pos = base + tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(out + row * out_stride + pos, c, mask=keep)
        base += tl.sum(keep.to(tl.int32), 0)
    tl.store(counts + row, base)


def filter_presel(pre, tau):
    """Candidates {s >= tau} from the superset kept by order_stats_lb(presel_cap=...): an [n, cap]
    index buffer padded with -1 (order within a row is arbitrary), the counts, and the number of rows
    whose superset overflowed its buffer (those rows must be rebuilt from the full row)."""
    pidx, pval, pcnt, cap = pre
    n = pidx.shape[0]
    out = torch.full((n, cap), -1, dtype=torch.int32, device=pidx.device)
    counts = torch.empty(n, dtype=torch.int32, device=pidx.device)
    _filter_presel[(n,)](pidx, pval, pcnt, cap, tau.contiguous(), out, out.stride(0), counts, BLOCK=1024)
    return out, counts, (pcnt > cap).sum()


@triton.jit
def _compact_fused(sc, stride, width, tau, out, out_stride, cap, counts, BLOCK: tl.constexpr):
    """Per row: column indices with finite score >= tau, in increasing order; also the count."""
    row = tl.program_id(0).to(tl.int64)
    t = tl.load(tau + row)
    base = 0
    for start in range(0, width, BLOCK):
        j = start + tl.arange(0, BLOCK)
        x = tl.load(sc + row * stride + j, mask=j < width, other=float("-inf"))
        keep = (x >= t) & (x > float("-inf"))
        pos = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(out + row * out_stride + base + pos, j, mask=keep & (base + pos < cap))
        base += tl.sum(keep.to(tl.int32), 0)
    tl.store(counts + row, base)


COMPACT_BLOCK, COMPACT_WARPS = 1024, 4


def compact_fused(sc, tau, cap, block=None, warps=None):
    """Indices of entries >= tau per row into an [n, cap] buffer padded with -1, and the counts."""
    n, w = sc.shape
    out = torch.full((n, cap), -1, dtype=torch.int32, device=sc.device)
    counts = torch.empty(n, dtype=torch.int32, device=sc.device)
    _compact_fused[(n,)](sc, sc.stride(0), w, tau.contiguous(), out, out.stride(0), cap, counts,
                         BLOCK=block or (4096 if n <= 256 else COMPACT_BLOCK),
                         num_warps=warps or (8 if n <= 256 else COMPACT_WARPS))
    return out, counts


# fast2: Round 1 and compaction from one vLLM radix top-k' per row.
# The quorum bound tau is at least this rank's own k'-th largest Stage-1 score (its m=1 term), so
# {s >= tau} lies inside the local top-k' unless tau equals the k'-th value (a tie at the boundary);
# such rows fall back to the full compaction.

def topk_candidates(sc, kp, starts, ends):
    """Column indices of the top-k' entries per row (any order, -1 when the row has fewer) and the
    same entries' scores sorted in descending order (-inf padded)."""
    from vllm import _custom_ops as ops
    n, w = sc.shape
    k = min(kp, w)
    if k > RADIX_MAX_K:
        # vLLM's radix kernel rejects k=8192 (cudaErrorInvalidValue): multi-block torch.topk.
        vals, idx = torch.topk(sc, k, dim=1, sorted=False)
        idx = torch.where(torch.isfinite(vals), idx.int(), -1)
        return idx, vals.masked_fill(idx < 0, -torch.inf)
    idx = torch.full((n, k), -1, dtype=torch.int32, device=sc.device)
    ops.top_k_per_row_prefill(sc, starts, ends, idx, n, sc.stride(0), sc.stride(1), k)
    vals = sc.gather(1, idx.long().clamp_min(0)).masked_fill(idx < 0, -torch.inf)
    return idx, vals


RADIX_MAX_K = 4096


def candidates_with_ties(sc, idx_k, vals, sv, tau, kp):
    """Candidate columns {s >= tau}: the top-k' entries >= tau, except rows where tau equals the
    k'-th value (ties may lie outside the top-k'), which are rebuilt from the full row."""
    keep = vals >= tau[:, None]
    idx = torch.where(keep, idx_k, -1)
    counts = keep.sum(1, dtype=torch.int32)
    tie = (sv[:, -1] == tau) & torch.isfinite(tau) if sv.shape[1] >= kp else torch.zeros_like(tau, dtype=torch.bool)
    rows = tie.nonzero().flatten()
    if rows.numel():
        sub, sub_counts = compact_fused(sc[rows], tau[rows], sc.shape[1])
        width = max(idx.shape[1], int(sub_counts.max().item()))
        if width > idx.shape[1]:
            idx = torch.cat((idx, idx.new_full((idx.shape[0], width - idx.shape[1]), -1)), 1)
        idx[rows] = sub[:, :width] if sub.shape[1] >= width else torch.cat((sub, sub.new_full((sub.shape[0], width - sub.shape[1]), -1)), 1)
        counts[rows] = sub_counts
    return idx, counts, int(rows.numel())


def stats_from_sorted(sv, ranks):
    w = sv.shape[1]
    cols = [sv[:, r - 1] if r <= w else sv.new_full((sv.shape[0],), -torch.inf) for r in ranks]
    return torch.stack(cols, 1).contiguous()


# Prefill Stage 1 with the per-row length mask inside the kernel (the bench applied it afterwards
# with a separate masked_fill_ pass over the whole score matrix). Tiles entirely beyond every row's
# length store -inf without computing. Same arithmetic as the single-GPU R=4 FP8 screening kernel.

@triton.jit
def _r4_scores_lens(q_ptr, w_ptr, k_ptr, ks_ptr, lens_ptr, out_ptr, Q, L,
                    D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_q = tl.program_id(0)
    pid_l = tl.program_id(1)
    q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    q_mask = q_offs < Q
    l_mask = l_offs < L
    lens = tl.load(lens_ptr + q_offs, mask=q_mask, other=0)
    optr = out_ptr + q_offs[:, None].to(tl.int64) * L + l_offs[None, :]
    smask = q_mask[:, None] & l_mask[None, :]
    if pid_l * BLOCK_L >= tl.max(lens, 0):
        tl.store(optr, tl.full((BLOCK_Q, BLOCK_L), float("-inf"), tl.float32), mask=smask)
        return
    offs_d = tl.arange(0, D)
    k_tile = tl.load(k_ptr + l_offs[:, None].to(tl.int64) * D + offs_d[None, :], mask=l_mask[:, None], other=0.0)
    k_tile_t = tl.trans(k_tile)
    ks_vec = tl.load(ks_ptr + l_offs, mask=l_mask, other=0.0)
    acc = tl.zeros((BLOCK_Q, BLOCK_L), dtype=tl.float32)
    for r in tl.static_range(0, 4):
        q_r = tl.load(q_ptr + (q_offs[:, None].to(tl.int64) * 4 + r) * D + offs_d[None, :], mask=q_mask[:, None], other=0.0)
        w_r = tl.load(w_ptr + q_offs.to(tl.int64) * 4 + r, mask=q_mask, other=0.0)
        dots = tl.dot(q_r, k_tile_t, out_dtype=tl.float32)
        acc += tl.maximum(dots, 0.0) * w_r[:, None]
    acc *= ks_vec[None, :]
    acc = tl.where(l_offs[None, :] < lens[:, None], acc, float("-inf"))
    tl.store(optr, acc, mask=smask)


def stage1_prefill(q4, w4, keys, scales, lens, width):
    out = torch.empty((q4.shape[0], width), dtype=torch.float32, device=q4.device)
    _r4_scores_lens[(triton.cdiv(q4.shape[0], 64), triton.cdiv(width, 128))](
        q4, w4, keys, scales, lens, out, q4.shape[0], width, D=128, BLOCK_Q=64, BLOCK_L=128, num_warps=4)
    return out


# Parallel compaction: blocks of a row run in parallel and reserve output slots with one atomic add
# per block on the row's counter. Indices within a row come out in no particular order; everything
# downstream (rescoring, the (score, id) sort, the exchange) is order independent.

@triton.jit
def _compact_par(sc, stride, width, tau, out, out_stride, cap, counts, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    t = tl.load(tau + row)
    x = tl.load(sc + row * stride + j, mask=j < width, other=float("-inf"))
    keep = (x >= t) & (x > float("-inf"))
    n = tl.sum(keep.to(tl.int32), 0)
    if n > 0:
        base = tl.atomic_add(counts + row, n, sem="relaxed")
        pos = base + tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(out + row * out_stride + pos, j, mask=keep & (pos < cap))


def compact_par(sc, tau, cap, block=2048):
    """Like compact_fused, but the indices of a row are unordered."""
    n, w = sc.shape
    out = torch.full((n, cap), -1, dtype=torch.int32, device=sc.device)
    counts = torch.zeros(n, dtype=torch.int32, device=sc.device)
    _compact_par[(n, triton.cdiv(w, block))](sc, sc.stride(0), w, tau.contiguous(), out, out.stride(0), cap, counts,
                                              BLOCK=block, num_warps=4)
    return out, counts
