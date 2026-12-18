# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Smoke and exactness test of CertK kernels on Hopper (H200/H100) and Ampere (A100):
1. certk_topk (matrix-free prefill, FP8 + key scales on SM90 / BF16 on SM80, 1-vector, 4-vector & signed-ReLU);
2. decode_topk, decode_prefix_topk & decode_adaptive_pca_topk (R=1 linear & R=4 signed-ReLU);
3. fp8_mqa_topk_fused (zero-retraining single-pass Hopper TMA + WGMMA fused MQA top-k on SM90);
4. serving.CertKMatrixFreeIndexer envelope & ragged MQA wrappers.
Usage: source env.sh && python tests/test_certk.py [gpu]
"""
import os
import sys
import types

import torch
from torch.utils.cpp_extension import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import certk  # noqa: E402
import serving  # noqa: E402


def main(gpu_id=0):
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    cap_major = torch.cuda.get_device_capability(dev)[0]
    is_sm90 = cap_major >= 9
    print(torch.cuda.get_device_name(dev), "| torch", torch.__version__, "cuda", torch.version.cuda, flush=True)
    e = certk.ext()
    D, K = 128, 2048

    # 1. Matrix-free certk_topk (FP8 + scales on SM90, BF16 on SM80, R=1, R=4 max, R=4 signed-ReLU)
    Q, N = 2048, 32768
    t0 = N - Q
    if is_sm90:
        kb = (torch.randn(N, D, device=dev) * 0.5).to(torch.float8_e4m3fn).contiguous()
        ks = (torch.rand(N, device=dev, dtype=torch.float32) + 0.5).contiguous()
    else:
        kb = (torch.randn(N, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        ks = None
    for R in (1, 4):
        shape = (Q, D) if R == 1 else (Q, 4, D)
        ub = (torch.randn(*shape, device=dev) * 0.5).to(kb.dtype).contiguous()
        idx = certk.indexer_topk(ub, kb, ks, t0, K)
        S = e.full_scores(ub, kb, ks, t0)
        ref = S.topk(K, -1).values
        got = S.gather(1, idx.long()).sort(-1, descending=True).values
        assert torch.equal(got, ref), f"certk_topk mismatch for R={R}"
        print(f"[PASS] certk_topk exact (R={R}, dtype={kb.dtype}, Q={Q}, N={N})", flush=True)

    ub4 = (torch.randn(Q, 4, D, device=dev) * 0.5).to(kb.dtype).contiguous()
    w4 = (torch.randn(Q, 4, device=dev, dtype=torch.float32) * 0.5).contiguous()
    idx_relu, _, _ = certk.certk_topk_relu(ub4, w4, kb, t0, K, ks=ks)
    S_relu = e.full_scores(ub4, kb, ks, t0, w4)
    assert torch.equal(S_relu.gather(1, idx_relu.long()).sort(-1, descending=True).values, S_relu.topk(K, -1).values)
    print(f"[PASS] certk_topk_relu exact with negative veto weights (R=4, Q={Q}, N={N})", flush=True)

    # 2. Paged FP8 decode_topk & decode_adaptive_pca_topk (R=1 linear & R=4 signed-ReLU)
    PG, B, L = 64, 16, 65536
    T = (L + PG - 1) // PG
    kf_raw = torch.randn(L, D, device=dev) * 0.5
    sc_f = kf_raw.abs().amax(-1).clamp_min(1e-6) / 448.0
    if is_sm90:
        fp8_k = (kf_raw / sc_f[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        kf_deq = fp8_k.float() * sc_f[:, None]
        vals = fp8_k.view(torch.uint8).contiguous()
    else:
        fp8_cpu = (kf_raw / sc_f[:, None]).clamp(-448, 448).cpu().to(torch.float8_e4m3fn)
        kf_deq = fp8_cpu.float().to(dev) * sc_f[:, None]
        vals = fp8_cpu.view(torch.uint8).to(dev).contiguous()

    sc_bytes = sc_f.contiguous().view(torch.uint8).view(T, PG * 4)
    cache = torch.cat([vals.view(T, PG * D), sc_bytes], 1).repeat(B, 1).contiguous()
    eta = (kf_deq[:, 64:].norm(dim=-1) * 1.0001).contiguous()
    meta = torch.stack([sc_f, eta], dim=-1).contiguous().view(torch.uint8).view(T, PG * 8)
    c_pre = torch.cat([vals[:, :64].contiguous().view(T, PG * 64), meta], 1).repeat(B, 1).contiguous()
    c_suf = vals[:, 64:].contiguous().view(T, PG * 64).repeat(B, 1).contiguous()
    table = torch.arange(B * T, dtype=torch.int32, device=dev).view(B, T).contiguous()
    lens = torch.full((B,), L, dtype=torch.int32, device=dev)

    u = torch.randn(B, D, device=dev, dtype=torch.float32).contiguous()
    S_dec = e.decode_full_scores(u, cache, table, lens, T * PG)
    pool = torch.randint(0, L, (B, 4 * K), dtype=torch.int32, device=dev).contiguous()
    idx_dec, cnt_dec, _, over_dec = certk.decode_topk(u, cache, table, lens, pool, K, 32 * K)
    assert int(over_dec.sum()) == 0
    assert torch.equal(S_dec.gather(1, idx_dec.long()).sort(-1, descending=True).values, S_dec.topk(K, -1).values)

    for e64 in (0.99, 0.91):
        idx_ad, _, _, over_ad, _, rname = certk.decode_adaptive_pca_topk(
            u, c_pre, c_suf, cache, table, table, lens, pool, e64, K, 32 * K
        )
        assert int(over_ad.sum()) == 0
        assert torch.allclose(
            S_dec.gather(1, idx_ad.long()).sort(-1, descending=True).values, S_dec.topk(K, -1).values, rtol=1e-5, atol=1e-5
        )
        print(f"[PASS] decode_adaptive_pca_topk exact (pca_energy64={e64} -> {rname})", flush=True)

    u4_dec = torch.randn(B, 4, D, device=dev, dtype=torch.float32).contiguous()
    w4_dec = torch.randn(B, 4, device=dev, dtype=torch.float32).contiguous()
    S_dec4 = e.decode_full_scores(u4_dec, cache, table, lens, T * PG, w4_dec)
    idx_dec4, _, _, over_dec4 = certk.decode_topk(u4_dec, cache, table, lens, pool, K, 32 * K, W=w4_dec)
    assert int(over_dec4.sum()) == 0
    assert torch.equal(S_dec4.gather(1, idx_dec4.long()).sort(-1, descending=True).values, S_dec4.topk(K, -1).values)
    print(f"[PASS] decode_topk R=4 signed-ReLU exact (B={B}, L={L}, mean_cand={cnt_dec.float().mean():.0f})", flush=True)

    # 3. Single-pass Hopper TMA + WGMMA fused FP8 MQA top-k (SM90)
    if is_sm90:
        import deep_gemm
        from bench_v32_layer import to_mqa_weights
        me = certk.mqa_ext()
        M_q, N_kv = 256, 32768
        ks_lo = torch.zeros(M_q, dtype=torch.int32, device=dev)
        ks_hi = torch.arange(N_kv - M_q + 1, N_kv + 1, dtype=torch.int32, device=dev)
        kv_f8 = (torch.randn(N_kv, D, device=dev) * 0.4).to(torch.float8_e4m3fn).contiguous()
        kv_sc = (torch.rand(N_kv, device=dev, dtype=torch.float32) * 0.5 + 0.2).contiguous()
        causal_mqa = torch.arange(N_kv, device=dev)[None] >= ks_hi[:, None]
        for H in (8, 16, 32, 64):
            q_f8 = (torch.randn(M_q, H, D, device=dev) * 0.4).to(torch.float8_e4m3fn).contiguous()
            w_h = to_mqa_weights((torch.rand(M_q, H, device=dev, dtype=torch.float32) * 0.5 + 0.05).contiguous())
            logits_dg = deep_gemm.fp8_fp4_mqa_logits(
                q=(q_f8, None), kv=(kv_f8, kv_sc), weights=w_h,
                cu_seq_len_k_start=ks_lo, cu_seq_len_k_end=ks_hi, max_seqlen_k=N_kv
            ).float().masked_fill(causal_mqa, float("-inf"))
            out_idx, cnt_f, any_ov, _ = me.fp8_mqa_topk_fused(q_f8, kv_f8, kv_sc, w_h, ks_lo, ks_hi, K, 16384)
            assert int(any_ov.item()) == 0, f"fp8_mqa_topk_fused overflow at H={H}"
            got_f = logits_dg.gather(1, out_idx.long()).sort(-1, descending=True).values
            ref_f = logits_dg.topk(K, -1).values
            assert torch.equal(got_f, ref_f), f"fp8_mqa_topk_fused mismatch at H={H}"
            print(f"[PASS] fp8_mqa_topk_fused 100% bitwise exact vs DeepGEMM (H={H}, max_cand={cnt_f.max().item()})", flush=True)

    # 4. Matrix-free serving adapter (CertKMatrixFreeIndexer)
    adapter = serving.CertKMatrixFreeIndexer(topk=K, pca_energy64=0.99)
    idx_env = adapter.prefill_envelope(ub4, kb, k_scale=ks, t0=t0, weights=w4)
    assert torch.equal(S_relu.gather(1, idx_env.long()).sort(-1, descending=True).values, S_relu.topk(K, -1).values)
    idx_dec_srv = adapter.decode(u, cache, table, lens, pool, cache_pre=c_pre, cache_suf=c_suf, table_split=table, cap=32 * K)
    assert torch.allclose(
        S_dec.gather(1, idx_dec_srv.long()).sort(-1, descending=True).values,
        S_dec.topk(K, -1).values, rtol=1e-5, atol=1e-5
    )
    if is_sm90:
        offsets = torch.arange(M_q, dtype=torch.int32, device=dev) * 100
        ks_short = ks_hi.clone()
        ks_short[:8] = 64  # test ragged rows shorter than K (-1 padding)
        sel_rag = adapter.prefill_mqa(q_f8, kv_f8, kv_sc, w_h, ks_lo, ks_short, topk_indices_offset=offsets)
        assert (sel_rag[:8, 64:] == -1).all()
        assert (sel_rag[:8, :64] >= offsets[:8, None]).all()
    print("[PASS] serving.CertKMatrixFreeIndexer envelope, ragged MQA & adaptive decode exact", flush=True)
    print("ALL PASS", flush=True)


try:
    import pytest

    @pytest.mark.gpu
    def test_certk_exactness():
        if not torch.cuda.is_available():
            pytest.skip("CUDA GPU not available")
        main(0)
except ImportError:
    pass


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else 0)
