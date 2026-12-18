# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Exact causal top-k of an inner-product indexer by certified exclusion (CUDA, src/cuda/certk.cu).

Tests against the scores of the same tiles and times against writing all scores and torch.topk, on the
real keys of a DeepSeek-V3.2 layer (dumps from v32_stream.py) with the 64 heads collapsed into u.
"""
import argparse
import os

import torch
from torch.utils.cpp_extension import load

_ext = {}
_mqa_ext = None


def _fast_load(name, cu_path, bdir, extra_cuda_cflags, extra_include_paths=None, extra_ldflags=None):
    import importlib.util
    os.makedirs(bdir, exist_ok=True)
    so_path = os.path.join(bdir, f"{name}.so")
    if os.path.exists(so_path) and os.path.getmtime(so_path) >= os.path.getmtime(cu_path):
        spec = importlib.util.spec_from_file_location(name, so_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return load(name, [cu_path],
                build_directory=bdir,
                extra_include_paths=extra_include_paths or [],
                extra_cuda_cflags=extra_cuda_cflags,
                extra_ldflags=extra_ldflags or [],
                verbose=False)


def ext(wgmma=None):
    """The extension; auto-selects Hopper warpgroup MMA (sm_90a) on >=SM90 and sm_80 MMA on Ampere."""
    if wgmma is None:
        wgmma = torch.cuda.get_device_capability()[0] >= 9
    key = "wg" if wgmma else f"sm{torch.cuda.get_device_capability()[0]}0"
    if key not in _ext:
        here = os.path.dirname(os.path.abspath(__file__))
        arch = "90a" if wgmma else f"{torch.cuda.get_device_capability()[0]}0"
        flags = ["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + (["-DCERTK_WGMMA"] if wgmma else [])
        name = f"certk_{key}"
        repo_default = os.path.dirname(here)
        bdir = os.path.join(os.environ.get("CERTK_EXT_BUILD", os.path.join(os.environ.get("CERTK_REPO", repo_default), "build")), name)
        _ext[key] = _fast_load(name, os.path.join(here, "cuda", "certk.cu"), bdir, flags)
    return _ext[key]


def mqa_ext():
    """Hopper TMA + WGMMA single-pass fused FP8 MQA top-k extension (sm_90a)."""
    global _mqa_ext
    if _mqa_ext is None:
        import deep_gemm
        here = os.path.dirname(os.path.abspath(__file__))
        dg_inc = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
        bdir = os.path.join(os.environ.get("CERTK_EXT_BUILD", os.path.join(os.environ.get("CERTK_REPO", os.path.dirname(here)), "build")), "mqa_fused")
        _mqa_ext = _fast_load(
            "certk_mqa_fused",
            os.path.join(here, "cuda", "mqa_topk_fused.cu"),
            bdir,
            ["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a",
             "--ptxas-options=--register-usage-level=10"],
            extra_include_paths=[dg_inc],
            extra_ldflags=["-lcuda"],
        )
    return _mqa_ext


def certk_topk(u, k, t0, topk=2048, cap=None, ks=None, scores=False, W=None):
    """u [Q, 128] or [Q, R, 128] queries at positions t0.., k [N, 128] keys (both bf16 or both fp8 e4m3),
    ks [N] optional fp32 key scales, W [Q, R] optional fp32 signed-ReLU weights -> top-k key indices [Q, topk]."""
    e = ext()
    idx, cnt, tau, over, sc = e.certk_topk(u, k, ks, t0, topk, cap or 4 * topk, W)
    if over.any():
        r_idx = over.nonzero().flatten()
        wr = W.index_select(0, r_idx).contiguous() if W is not None else None
        S_sub = e.full_scores(u.index_select(0, r_idx).contiguous(), k, ks, int(k.shape[0]), wr)
        col_idx = torch.arange(k.shape[0], device=u.device)[None, :]
        S_sub.masked_fill_(col_idx > (t0 + r_idx)[:, None], float("-inf"))
        vals, sub_i = S_sub.topk(topk, dim=-1)
        idx.index_copy_(0, r_idx, sub_i.int())
        sc.index_copy_(0, r_idx, vals)
    return (idx, cnt, tau, sc) if scores else (idx, cnt, tau)


def certk_topk_max(u, k, t0, topk=2048, ks=None):
    """Exact top-k for the maximum of 4 inner products, u [Q, 4, 128]."""
    return certk_topk(u.contiguous(), k, t0, topk, ks=ks)[0]


def certk_topk_relu(q, w, k, t0, topk=2048, cap=16384, ks=None):
    """Exact top-k for a low-rank signed-ReLU envelope sum_r w[t,r] * ReLU(q[t,r] . k[s]), R in {1, 2, 4, 8}."""
    return certk_topk(q.contiguous(), k, t0, topk, cap=cap, ks=ks, W=w.float().contiguous())


__version__ = "0.1.0"
__author__ = "Dongfang Zhao"
__email__ = "dzhao@cs.washington.edu"

PCA_ENERGY_THRESHOLD = 0.96


def validate_envelope_inputs(u, k, topk=2048, W=None):
    """Validate query envelope and key tensor shapes before dispatching to CUDA kernels."""
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if u.dim() not in (2, 3):
        raise ValueError(f"query envelope u must be 2D [Q, d] or 3D [Q, R, d], got shape {tuple(u.shape)}")
    if k.dim() != 2:
        raise ValueError(f"keys k must be 2D [L, d], got shape {tuple(k.shape)}")
    if u.size(-1) != k.size(-1):
        raise ValueError(f"query dim {u.size(-1)} does not match key dim {k.size(-1)}")
    if W is not None:
        r_exp = 1 if u.dim() == 2 else u.size(1)
        if W.shape != (u.size(0), r_exp):
            raise ValueError(f"weights W shape {tuple(W.shape)} does not match expected {(u.size(0), r_exp)}")


def decode_topk(u, cache, table, lens, pool, topk=2048, cap=None, W=None):
    """Exact decode top-k over a paged FP8 key cache using a temporal-pool certified threshold."""
    return ext().decode_topk(u, cache, table, lens, pool, topk, cap or 16 * topk, W)


def decode_prefix_topk(u, cache_pre, cache_suf, table, lens, pool, topk=2048, cap=None, W=None):
    """Zero-retraining orthogonal prefix Cauchy-Schwarz pruned decode top-k over split 64B/64B paged FP8 cache."""
    return ext().decode_prefix_topk(u, cache_pre, cache_suf, table, lens, pool, topk, cap or 16 * topk, W)


def decode_adaptive_pca_topk(u, cache_pre, cache_suf, cache_std, table_split, table_std,
                             lens, pool, pca_energy64, topk=2048, cap=None, W=None,
                             energy_thresh=PCA_ENERGY_THRESHOLD, max_split_batch=16):
    """Zero-retraining layer-adaptive exact decode top-k:
    Dispatches spectrally concentrated layers (offline pca_energy64 >= energy_thresh) at low/medium batch
    and long context to split 64B/64B Cauchy-Schwarz prefix pruning, and spectrally dispersed layers
    (or high-batch streaming regimes) to contiguous 128B temporal-pool certified decode_topk."""
    max_len_cap = int(table_std.size(1)) * 64
    use_split = (
        cache_pre is not None
        and pca_energy64 >= energy_thresh
        and max_len_cap >= 65536
        and (u.size(0) <= max_split_batch or (max_len_cap <= 65536 and pca_energy64 >= 0.985))
    )
    if use_split:
        idx, cnt, tau, over, suf = decode_prefix_topk(
            u, cache_pre, cache_suf, table_split, lens, pool, topk=topk, cap=cap, W=W
        )
        return idx, cnt, tau, over, suf, "split_pca_64_64"
    idx, cnt, tau, over = decode_topk(
        u, cache_std, table_std, lens, pool, topk=topk, cap=cap, W=W
    )
    return idx, cnt, tau, over, lens, "contiguous_128" 


def mqa_topk_fused(q_fp8, k_fp8, k_scale, weights, cu_ks, cu_ke, topk=2048, cap=16384, out=None):
    """Single-pass Hopper TMA + wgmma matrix-free multi-head FP8 MQA top-k selection (zero retraining)."""
    mf = mqa_ext()
    sel, cnt, any_over, over_rows = mf.fp8_mqa_topk_fused(
        q_fp8, k_fp8, k_scale, weights, cu_ks, cu_ke, topk, cap, out
    )
    if int(any_over.item()) != 0:
        import deep_gemm
        bad = over_rows.nonzero().flatten().tolist()
        for r in bad:
            hi_r = int(cu_ke[r].item())
            lo_r = int(cu_ks[r].item())
            lg = deep_gemm.fp8_fp4_mqa_logits(
                q=(q_fp8[r:r + 1].contiguous(), None),
                kv=(k_fp8, k_scale),
                weights=weights[r:r + 1].contiguous(),
                cu_seq_len_k_start=cu_ks[r:r + 1].contiguous(),
                cu_seq_len_k_end=cu_ke[r:r + 1].contiguous(),
                max_seqlen_k=hi_r,
            ).float()
            n_vis = max(0, hi_r - lo_r)
            if n_vis <= topk:
                row_out = torch.full((topk,), -1, dtype=torch.int32, device=q_fp8.device)
                if n_vis > 0:
                    row_out[:n_vis] = torch.arange(n_vis, dtype=torch.int32, device=q_fp8.device)
                sel[r] = row_out
            else:
                cols = lg[0, lo_r:hi_r].topk(topk, dim=-1).indices.to(torch.int32)
                sel[r] = cols
    return sel, cnt


def indexer_topk(u, k_cache, k_scale=None, t0=0, k=2048):
    """Matrix-free fused scoring and top-k selection for single-vector or 4-vector indexers."""
    if u.dim() == 3 and u.size(1) == 4:
        return certk_topk_max(u, k_cache, t0, k, ks=k_scale)
    return certk_topk(u, k_cache, t0, k, ks=k_scale)[0]


def bench(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def main():
    ap = argparse.ArgumentParser()
    _work_root = os.environ.get("CERTK_WORK_ROOT", os.path.expanduser("~/certk_work"))
    _data_root = os.environ.get("CERTK_DATA_ROOT", os.path.join(_work_root, "data", "certk"))
    ap.add_argument("--dump", default=os.path.join(_data_root, "dumps/pg19_b14_L131072/layer30.pt"))
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--lens", default="32768,65536,131072")
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--fp8", action="store_true", help="the deployed FP8 key cache with per-token key scales")
    ap.add_argument("--json", help="write the timings and candidate counts here")
    ap.add_argument("--vectors", type=int, default=1, choices=[1, 4],
                    help="4: the maximum of four vectors, one per group of 16 heads (strided)")
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)
    d = torch.load(args.dump)
    kf = d["k"].float() * d["k_s"][:, None]
    here = os.path.dirname(os.path.abspath(__file__))
    vt = load("vllm_topk", [os.path.join(here, "cuda", "baselines", "vllm_topk.cu")],
              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])   # the top-k that vLLM runs
    rows = []
    for L in map(int, args.lens.split(",")):
        t0 = L - args.rows
        q = d["q"][t0:L].float() * d["q_s"][t0:L, :, None]
        w = d["w"][t0:L].float()
        if args.vectors == 1:
            u = torch.einsum("thd,th->td", q, w)
        else:
            u = torch.stack([torch.einsum("thd,th->td", q[:, j::4], w[:, j::4]) for j in range(4)], 1)
        if args.fp8:
            ub = (u / u.abs().amax(tuple(range(1, u.dim())), keepdim=True) * 448).to(torch.float8_e4m3fn).to(dev).contiguous()
            kb = d["k"][:L].to(dev).contiguous()
            ks = d["k_s"][:L].float().to(dev).contiguous()
        else:
            ub = (u / u.abs().max()).to(torch.bfloat16).to(dev).contiguous()
            kb = (kf[:L] / kf[:L].abs().max()).to(torch.bfloat16).to(dev).contiguous()
            ks = None
        idx, cnt, tau = certk_topk(ub, kb, t0, args.topk, ks=ks)
        S = ext().full_scores(ub, kb, ks, t0)
        R = torch.einsum("q...d,nd->qn...", ub.float(), kb.float())
        R = (R.amax(-1) if R.dim() == 3 else R) * (ks[None] if ks is not None else 1)
        vis = ~(torch.arange(L, device=dev)[None] > torch.arange(t0, L, device=dev)[:, None])
        err = ((S - R).abs()[vis].max() / R.abs()[vis].max()).item()  # scores against an fp32 product
        assert err < 1e-3, err
        del R
        ref = S.topk(args.topk, -1).values
        got = S.gather(1, idx.long()).sort(-1, descending=True).values
        exact = torch.equal(got, ref)
        causal = torch.arange(L, device=dev)[None] > torch.arange(t0, L, device=dev)[:, None]
        one = torch.ones((), device=dev)

        def baseline():
            if ub.dim() == 3:
                s = ext().full_scores(ub, kb, ks, t0)
            elif args.fp8:
                s = torch._scaled_mm(ub, kb.T, scale_a=one, scale_b=one, out_dtype=torch.float32) * ks[None]
            else:
                s = (ub @ kb.T).float()
            return s.masked_fill_(causal, float("-inf")).topk(args.topk, -1).indices

        t_ours = bench(lambda: certk_topk(ub, kb, t0, args.topk, ks=ks))
        t_base = bench(baseline)
        t_full = bench(lambda: ext().full_scores(ub, kb, ks, t0))
        t_rsel = bench(lambda: ext().row_topk(ext().full_scores(ub, kb, ks, t0), t0, args.topk))
        lo = torch.zeros(args.rows, dtype=torch.int32, device=dev)
        hi = torch.arange(t0 + 1, L + 1, dtype=torch.int32, device=dev)
        iv = torch.empty(args.rows, args.topk, dtype=torch.int32, device=dev)
        t_vllm = bench(lambda: vt.top_k_per_row_prefill(ext().full_scores(ub, kb, ks, t0), lo, hi, iv, args.topk))
        vt.top_k_per_row_prefill(S, lo, hi, iv, args.topk)
        assert torch.equal(S.gather(1, iv.long()).sort(-1, descending=True).values, ref)
        r = ext().row_topk(S, t0, args.topk)
        assert torch.equal(S.gather(1, r.long()).sort(-1, descending=True).values, ref)
        rows.append(dict(L=L, rows=args.rows, topk=args.topk, fp8=args.fp8, vectors=args.vectors, exact=exact, cand_mean=cnt.float().mean().item(),
                         cand_max=cnt.max().item(), certk_ms=t_ours, scores_torch_topk_ms=t_base,
                         scores_radix_ms=t_rsel, scores_vllm_topk_ms=t_vllm, scores_ms=t_full))
        print(f"L {L:6d}  rows {args.rows}  candidates mean {cnt.float().mean():7.0f} max {cnt.max().item():6d}  "
              f"exact {exact}  certk {t_ours:6.2f} ms  scores+torch.topk {t_base:6.2f} ms  "
              f"scores+radix select {t_rsel:6.2f} ms  scores+vLLM top-k {t_vllm:6.2f} ms  (scores alone {t_full:5.2f} ms)",
              flush=True)


    if args.json:
        import json
        json.dump(rows, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()


__all__ = [
    "PCA_ENERGY_THRESHOLD",
    "__author__",
    "__email__",
    "__version__",
    "bench",
    "certk_topk",
    "certk_topk_max",
    "certk_topk_relu",
    "decode_adaptive_pca_topk",
    "decode_prefix_topk",
    "decode_topk",
    "ext",
    "indexer_topk",
    "mqa_ext",
    "mqa_topk_fused",
    "validate_envelope_inputs",
]
