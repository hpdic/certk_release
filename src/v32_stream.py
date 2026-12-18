# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Layer-streaming prefill of DeepSeek-V3.2 on one GPU.

The 690 GB FP8 checkpoint does not fit in GPU memory, so each layer is loaded,
dequantized to bf16, applied to the whole sequence, and dropped. Attention follows
the DSA prefill path: the lightning indexer scores every causal key, the top-2048
keys per query are kept, and MLA runs over those keys only.

For every layer the indexer operands are dumped as FP8 codes plus scales:
  q  [L, 64, 128] fp8, q_s [L, 64] fp32   (per-head query, after RoPE + Hadamard)
  k  [L, 128] fp8,     k_s [L] fp32       (one key per token, shared by all heads)
  w  [L, 64] fp32                          (signed head weights, softmax scale folded in)
so that index_score[t, s] = sum_h w[t, h] * relu(q[t, h] . k[s]) with dequantized q, k.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

_WORK_ROOT = os.environ.get("CERTK_WORK_ROOT", os.path.expanduser("~/certk_work"))
_DATA_ROOT = os.environ.get("CERTK_DATA_ROOT", os.path.join(_WORK_ROOT, "data", "certk"))
_MODEL_ROOT = os.environ.get("CERTK_MODEL_ROOT", os.path.join(_WORK_ROOT, "models"))
CKPT = os.path.join(_MODEL_ROOT, "DeepSeek-V3.2")
BLOCK = 128
DIM, N_HEADS, Q_RANK, KV_RANK = 7168, 128, 1536, 512
NOPE, ROPE, VDIM = 128, 64, 128
IDX_HEADS, IDX_DIM, TOPK = 64, 128, 2048
N_LAYERS, N_DENSE = 61, 3
N_EXPERTS, N_ACT, N_GROUPS, TOPK_GROUPS, ROUTE_SCALE = 256, 8, 8, 4, 2.5
EPS = 1e-6
NORM_EPS = 1e-6                       # residual-stream RMSNorms
ROPE_THETA, YARN = 10000.0, True
IDX_ROPE_INTERLEAVED, IDX_FP8 = False, True  # indexer RoPE layout; FP8 + Hadamard indexer as deployed
KV_FP8 = True
OUT = os.path.join(_DATA_ROOT, "dumps")


def use_model(name):
    """Switch the module constants to another DSA checkpoint (GLM-5.1 follows the transformers reference)."""
    g = globals()
    if name == "glm51":
        g.update(CKPT=os.path.join(_MODEL_ROOT, "GLM-5.1-FP8"), DIM=6144, N_HEADS=64, Q_RANK=2048, KV_RANK=512,
                 NOPE=192, ROPE=64, VDIM=256, IDX_HEADS=32, N_LAYERS=78, N_DENSE=3, N_GROUPS=1, TOPK_GROUPS=1,
                 NORM_EPS=1e-5, ROPE_THETA=1e6, YARN=False, IDX_ROPE_INTERLEAVED=True, IDX_FP8=False,
                 KV_FP8=False, OUT=os.path.join(_DATA_ROOT, "glm51"))


# ---------------------------------------------------------------- weights
class LayerLoader:
    def __init__(self, dev):
        self.dev = dev
        self.wmap = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]

    def load(self, prefix, exclude=None):
        names = [n for n in self.wmap if n.startswith(prefix) and (exclude is None or not n[len(prefix):].startswith(exclude))]
        by_file = {}
        for n in names:
            by_file.setdefault(self.wmap[n], []).append(n)
        out = {}
        for fn, ns in by_file.items():
            with safe_open(f"{CKPT}/{fn}", framework="pt", device=str(self.dev)) as f:
                for n in ns:
                    out[n[len(prefix):]] = f.get_tensor(n)
        return out


_FP8_LUT = {}


def fp8_to_float(t):
    if not t.is_cuda or torch.cuda.get_device_capability(t.device)[0] >= 9:
        return t.float()
    dev = t.device
    if dev not in _FP8_LUT:
        _FP8_LUT[dev] = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(dev)
    return _FP8_LUT[dev][t.view(torch.uint8).int()]


def dequant(w, s):
    if w.dtype != torch.float8_e4m3fn:
        return w.to(torch.bfloat16)
    o, i = w.shape
    if o % BLOCK == 0 and i % BLOCK == 0 and s.shape == (o // BLOCK, i // BLOCK):
        return (fp8_to_float(w).view(o // BLOCK, BLOCK, i // BLOCK, BLOCK) * s[:, None, :, None]).reshape(o, i).to(torch.bfloat16)
    s = s.repeat_interleave(BLOCK, 0)[:o].repeat_interleave(BLOCK, 1)[:, :i]
    return (fp8_to_float(w) * s).to(torch.bfloat16)


def W(sd, name):
    return dequant(sd[name + ".weight"], sd.get(name + ".weight_scale_inv"))


# ---------------------------------------------------------------- numerics (as in inference/model.py)
def rms_norm(x, w, eps=None):
    eps = EPS if eps is None else eps
    wf = w.float()
    if x.shape[0] <= 16384:
        xf = x.float()
        return (wf * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(torch.bfloat16)
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for a in range(0, x.shape[0], 16384):
        xf = x[a : a + 16384].float()
        out[a : a + 16384] = (wf * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(torch.bfloat16)
    return out


def act_quant(x):
    """Block-128 FP8 e4m3 quantization with power-of-two (ue8m0) scales."""
    shp = x.shape
    xb = x.float().reshape(-1, BLOCK)
    amax = xb.abs().amax(-1).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    val = (xb / s[:, None]).clamp(-448, 448)
    if not val.is_cuda or torch.cuda.get_device_capability(val.device)[0] >= 9:
        q = val.to(torch.float8_e4m3fn)
    else:
        parts = [ val[i : i + 262144].cpu().to(torch.float8_e4m3fn).to(val.device)
                  for i in range(0, val.shape[0], 262144) ]
        q = torch.cat(parts, dim=0)
    return q.reshape(shp), s.reshape(*shp[:-1], shp[-1] // BLOCK)


def fp8_dequant(q, s):
    shp = q.shape
    if shp[0] <= 16384:
        qf = fp8_to_float(q) if q.dtype == torch.float8_e4m3fn else q.float()
        return (qf.reshape(-1, BLOCK) * s.reshape(-1, 1)).reshape(shp)
    out = torch.empty(shp, dtype=torch.float32, device=q.device)
    for a in range(0, shp[0], 16384):
        qa = q[a : a + 16384]
        sa = s[a : a + 16384]
        qf = fp8_to_float(qa) if qa.dtype == torch.float8_e4m3fn else qa.float()
        out[a : a + 16384] = (qf.reshape(-1, BLOCK) * sa.reshape(-1, 1)).reshape(qa.shape)
    return out


def precompute_freqs_cis(seqlen, dim=64, base=None, factor=40, original=4096, beta_fast=32, beta_slow=1):
    base = ROPE_THETA if base is None else base
    if not YARN:
        freqs = torch.outer(torch.arange(seqlen), 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)))
        return torch.polar(torch.ones_like(freqs), freqs)
    def corr_dim(rot):
        return dim * math.log(original / (rot * 2 * math.pi)) / (2 * math.log(base))
    low = max(math.floor(corr_dim(beta_fast)), 0)
    high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    smooth = 1 - ramp
    freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x, freqs_cis, interleaved=True):
    """x: [L, H, d]."""
    dtype, shape = x.dtype, x.shape
    if not interleaved:
        x = x.view(*shape[:-1], 2, -1).transpose(-1, -2).contiguous()
    x = torch.view_as_complex(x.float().reshape(*shape[:-1], -1, 2))
    y = torch.view_as_real(x * freqs_cis.view(shape[0], 1, -1)).flatten(-2)
    if not interleaved:
        y = torch.cat([y[..., 0::2], y[..., 1::2]], dim=-1)
    return y.to(dtype)


_HAD = {}


def hadamard(x):
    n = x.shape[-1]
    if n not in _HAD:
        h = torch.ones(1, 1)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HAD[n] = h.to(x.device) * n ** -0.5
    return (x.float() @ _HAD[n]).to(torch.bfloat16)


def idx_quant(x):
    """Indexer operands as codes + scales: FP8 after Hadamard (V3.2), or plain fp32 with unit scales."""
    if IDX_FP8:
        if x.shape[0] <= 16384:
            return act_quant(hadamard(x))
        qs, ss = [], []
        for a in range(0, x.shape[0], 16384):
            qa, sa = act_quant(hadamard(x[a : a + 16384]))
            qs.append(qa)
            ss.append(sa)
        return torch.cat(qs, dim=0), torch.cat(ss, dim=0)
    return x.float(), torch.ones(*x.shape[:-1], 1, device=x.device)


# ---------------------------------------------------------------- layer pieces
_PREV_SET = {}  # query row -> the previous layer's selected keys (for the cross-layer threshold)
# DSA selection of V3.2 through DeepGEMM's FP8 logits (the served path) instead of the fp32 reference; CERTK_DSA_DEEPGEMM=0
# restores the reference
DSA_DEEPGEMM = os.environ.get("CERTK_DSA_DEEPGEMM", "1") != "0"


def selection_coverage(q_nope, q_pe, kv_lat, k_pe, wk_b, scale, iqf, ikf, iw, n_rows=64, linear=False, mx=False):
    """For sampled query rows, the share of the main attention probability that each top-k set covers.
    p is the attention summed over the 128 heads and L1-normalized (the indexer's warm-up target)."""
    L = kv_lat.shape[0]
    rows = torch.linspace(L // 8, L - 1, n_rows, device=kv_lat.device).long().tolist()
    out = {m: [] for m in ("dsa", "linear", "local", "oracle")}
    out.update(head_dsa=[], head_linear=[], head_local=[], head_oracle=[], rows=rows, cand=[])
    for t in rows:
        q_abs = torch.einsum("hd,hdr->hr", q_nope[t], wk_b)
        att = (q_abs @ kv_lat[: t + 1].T + q_pe[t] @ k_pe[: t + 1].T).float() * scale
        ph = att.softmax(-1)                                         # [H, t+1]
        p = ph.sum(0) / ph.shape[0]
        sets = {
            "dsa": ((ikf[: t + 1] @ iqf[t].T) * iw[t]).amax(-1) if mx else
                   ((ikf[: t + 1] @ iqf[t].T) if linear else torch.relu(ikf[: t + 1] @ iqf[t].T)) @ iw[t],
            "linear": ikf[: t + 1] @ (iw[t] @ iqf[t]),
            "oracle": p,
        }
        # Cross-layer threshold: any key set C rescored with this layer's indexer has a k-th largest score
        # that cannot exceed this layer's true k-th score. C = the previous layer's top-2k keys plus the
        # last 1024 positions. Keys below that score are certified out; the share of keys at or above it
        # is what an exact fused top-k must keep.
        own = sets["dsa"]
        if t in _PREV_SET:
            c = torch.cat([_PREV_SET[t], torch.arange(max(t - 1023, 0), t + 1, device=own.device)]).unique()
            out["cand"].append((own >= own[c].topk(TOPK).values[-1]).float().mean().item())
        _PREV_SET[t] = own.topk(min(2 * TOPK, t + 1)).indices
        sets = {m: s.topk(TOPK).indices for m, s in sets.items()}
        sets["local"] = torch.arange(t + 1 - TOPK, t + 1, device=p.device)
        for m, idx in sets.items():
            out[m].append(p[idx].sum().item())
            out["head_" + m].append(ph[:, idx].sum(1).mean().item())
    return out


def distill_targets(rows, q_nope, q_pe, kv_lat, k_pe, wk_b, scale, top=8192):
    """Main-attention target for indexer training: head-averaged softmax p_t, kept as its top entries."""
    idx, val = [], []
    pos = torch.arange(kv_lat.shape[0], device=kv_lat.device)
    for a in range(0, rows.numel(), 8):
        rb = rows[a : a + 8]
        tmax = int(rb[-1].item()) + 1
        q_abs = torch.einsum("bhd,hdr->bhr", q_nope[rb], wk_b)
        att = (torch.einsum("bhr,sr->bhs", q_abs, kv_lat[:tmax]).float()
               + torch.einsum("bhr,sr->bhs", q_pe[rb], k_pe[:tmax]).float()) * scale
        att.masked_fill_(pos[:tmax][None, None, :] > rb[:, None, None], float("-inf"))
        pb = att.softmax(-1).mean(1)
        del att, q_abs
        for j, t in enumerate(rb.tolist()):
            v, i = pb[j, : t + 1].topk(min(top, t + 1))
            idx.append(torch.nn.functional.pad(i, (0, top - i.numel()), value=-1).int())
            val.append(torch.nn.functional.pad(v, (0, top - v.numel())))
        del pb
    return torch.stack(idx), torch.stack(val)


def deployed_indexer(sd, x, iq, freqs, n_idx):
    """The deployed indexer's (or a fewer-head student's) FP8 queries and keys, head weights, and their fp32 copies."""
    iq_pe, iq_nope = iq.split([ROPE, IDX_DIM - ROPE], -1)
    iq = torch.cat([apply_rotary_emb(iq_pe, freqs, IDX_ROPE_INTERLEAVED), iq_nope], -1)
    ik = x @ W(sd, "self_attn.indexer.wk").T
    ik = F.layer_norm(ik.float(), (IDX_DIM,), sd["self_attn.indexer.k_norm.weight"].float(),
                      sd["self_attn.indexer.k_norm.bias"].float(), EPS).to(torch.bfloat16)
    ik_pe, ik_nope = ik.split([ROPE, IDX_DIM - ROPE], -1)
    ik = torch.cat([apply_rotary_emb(ik_pe.unsqueeze(1), freqs, IDX_ROPE_INTERLEAVED).squeeze(1), ik_nope], -1)
    iq8, iq_s = idx_quant(iq)
    ik8, ik_s = idx_quant(ik)
    wp = sd["student.wp"] if "student.wq" in sd else sd["self_attn.indexer.weights_proj.weight"]
    iw = (x.float() @ wp.float().T) * n_idx ** -0.5 * IDX_DIM ** -0.5
    iqf = fp8_dequant(iq8, iq_s)            # [L, 64, 128] fp32
    ikf = fp8_dequant(ik8, ik_s)            # [L, 128] fp32
    return iqf, ikf, iw, iq8, ik8, iq_s, ik_s


def mla_dsa(sd, x, freqs, mscale2, chunk, dump, mode="dsa", probe=None, distill=None):
    """x: [L, DIM] bf16 (normed). Returns [L, DIM] bf16."""
    L = x.shape[0]
    qr = rms_norm(x @ W(sd, "self_attn.q_a_proj").T, sd["self_attn.q_a_layernorm.weight"])
    q = (qr @ W(sd, "self_attn.q_b_proj").T).view(L, N_HEADS, NOPE + ROPE)
    q_nope = q[..., :NOPE].contiguous()
    q_pe_in = q[..., NOPE:].contiguous()
    del q
    q_pe = apply_rotary_emb(q_pe_in, freqs)
    del q_pe_in
    kv = x @ W(sd, "self_attn.kv_a_proj_with_mqa").T
    kv_lat, k_pe = kv.split([KV_RANK, ROPE], -1)
    kv_lat = rms_norm(kv_lat, sd["self_attn.kv_a_layernorm.weight"])
    if KV_FP8:
        kv_lat = fp8_dequant(*act_quant(kv_lat)).to(torch.bfloat16)  # fp8 KV cache as deployed
    k_pe = apply_rotary_emb(k_pe.unsqueeze(1), freqs).squeeze(1)

    # lightning indexer
    if "student.wq" in sd:  # re-trained indexer with fewer heads (train_indexer.py); keys unchanged
        n_idx = sd["student.wp"].shape[0]
        iq = (qr @ sd["student.wq"].T).view(L, n_idx, IDX_DIM)
    else:
        n_idx = IDX_HEADS
        iq = (qr @ W(sd, "self_attn.indexer.wq_b").T).view(L, IDX_HEADS, IDX_DIM)
    iqf, ikf, iw, iq8, ik8, iq_s, ik_s = deployed_indexer(sd, x, iq, freqs, n_idx)
    if dump is not None:
        dump.update(q=iq8.cpu(), q_s=iq_s.squeeze(-1).cpu(), k=ik8.cpu(), k_s=ik_s.squeeze(-1).cpu(), w=iw.cpu())

    kv_b = W(sd, "self_attn.kv_b_proj").view(N_HEADS, NOPE + VDIM, KV_RANK)
    wk_b, wv_b = kv_b[:, :NOPE], kv_b[:, NOPE:]
    wo = W(sd, "self_attn.o_proj")
    scale = (NOPE + ROPE) ** -0.5 * mscale2
    if probe is not None:
        probe.append(selection_coverage(q_nope, q_pe, kv_lat, k_pe, wk_b, scale, iqf, ikf, iw,
                                        linear=sd.get("student.linear", False), mx=sd.get("student.max", False)))
    if distill is not None:
        rows = distill["rows"].to(x.device)
        p_idx, p_val = distill_targets(rows, q_nope, q_pe, kv_lat, k_pe, wk_b, scale)
        distill["layer"] = dict(rows=rows.cpu(), qr=qr[rows].cpu(), x=x[rows].cpu(), k=ik8.cpu(), k_s=ik_s.squeeze(-1).cpu(),
                                q=iq8[rows].cpu(), q_s=iq_s[rows].squeeze(-1).cpu(), w=iw[rows].cpu(),
                                p_idx=p_idx.cpu(), p_val=p_val.half().cpu())
    out = torch.empty(L, DIM, dtype=torch.bfloat16, device=x.device)
    pos = torch.arange(L, device=x.device)
    for a in range(0, L, chunk):
        b = min(a + chunk, L)
        if mode == "dense":
            q_abs = torch.einsum("chd,hdr->chr", q_nope[a:b], wk_b)
            att = (torch.einsum("chr,sr->chs", q_abs, kv_lat[:b]).float()
                   + torch.einsum("chr,sr->chs", q_pe[a:b], k_pe[:b]).float()) * scale
            att.masked_fill_((pos[None, :b] > pos[a:b, None])[:, None, :], float("-inf"))
            o = torch.einsum("chs,sr->chr", att.softmax(-1).to(torch.bfloat16), kv_lat[:b])
            out[a:b] = torch.einsum("chr,hdr->chd", o, wv_b).flatten(1) @ wo.T
            continue
        if mode == "local":
            idx = (pos[a:b, None] - torch.arange(min(TOPK, L), device=x.device)[None, :]).clamp_min(0)
        else:
            if mode == "linear":
                u = torch.einsum("chd,ch->cd", iqf[a:b], iw[a:b])          # one MIPS vector per query
                sc = u @ ikf.T
                sc.masked_fill_(pos[None, :] > pos[a:b, None], float("-inf"))
                idx = sc.topk(min(TOPK, L), dim=-1).indices
                del sc
            elif DSA_DEEPGEMM and torch.cuda.get_device_capability(x.device)[0] >= 9 and IDX_FP8 and mode == "dsa" and "student.wq" not in sd:
                # the deployed path: DeepGEMM FP8 logits of the rectified heads (per-head query scales folded into
                # the head weights, per-key scales applied by the kernel), as vLLM serves DSA
                import deep_gemm
                lo = torch.zeros(b - a, dtype=torch.int32, device=x.device)
                hi = (pos[a:b] + 1).to(torch.int32)
                lg = deep_gemm.fp8_fp4_mqa_logits(
                    q=(iq8[a:b].contiguous(), None), kv=(ik8.contiguous(), ik_s.reshape(-1).float().contiguous()),
                    weights=(iw[a:b] * iq_s[a:b].reshape(b - a, -1)).float().contiguous(), cu_seq_len_k_start=lo,
                    cu_seq_len_k_end=hi, max_seqlen_k=b)
                sc = torch.full((b - a, L), float("-inf"), device=x.device)
                sc[:, :b] = lg[:, :b].float()
                sc.masked_fill_(pos[None, :] > pos[a:b, None], float("-inf"))
                idx = sc.topk(min(TOPK, L), dim=-1).indices
                del sc
            else:
                s_lim = L if mode == "linear" else min(L, max(b, TOPK))
                if sd.get("student.max", False):                       # best of r weighted vectors
                    sc = (torch.einsum("chd,sd->chs", iqf[a:b], ikf[:s_lim]) * iw[a:b, :, None]).amax(1)
                elif sd.get("student.linear", False):
                    sc = torch.einsum("cd,sd->cs", torch.einsum("chd,ch->cd", iqf[a:b], iw[a:b]), ikf[:s_lim])
                elif iqf.shape[1] <= 8:
                    sc = torch.einsum("chs,ch->cs", torch.einsum("chd,sd->chs", iqf[a:b], ikf[:s_lim]).clamp_min_(0), iw[a:b])
                else:
                    sc = torch.zeros((b - a, s_lim), dtype=torch.float32, device=x.device)
                    for h0 in range(0, iqf.shape[1], 8):
                        h1 = min(h0 + 8, iqf.shape[1])
                        dots = torch.einsum("chd,sd->chs", iqf[a:b, h0:h1], ikf[:s_lim]).clamp_min_(0)
                        sc.add_(torch.einsum("chs,ch->cs", dots, iw[a:b, h0:h1]))
                        del dots
                sc.masked_fill_(pos[:s_lim][None, :] > pos[a:b, None], float("-inf"))
                idx = sc.topk(min(TOPK, L), dim=-1).indices            # [c, K]
                del sc
        valid = idx <= pos[a:b, None]
        if mode == "local":
            valid &= torch.arange(idx.shape[1], device=x.device)[None, :] <= pos[a:b, None]
        q_abs = torch.einsum("chd,hdr->chr", q_nope[a:b], wk_b)          # [c, H, 512]
        kg, pg = kv_lat[idx], k_pe[idx]                                 # [c, K, 512], [c, K, 64]
        att = (torch.einsum("chr,ckr->chk", q_abs, kg).float()
               + torch.einsum("chr,ckr->chk", q_pe[a:b], pg).float()) * scale
        att.masked_fill_(~valid[:, None, :], float("-inf"))
        att = att.softmax(-1).to(torch.bfloat16)
        o = torch.einsum("chk,ckr->chr", att, kg)
        o = torch.einsum("chr,hdr->chd", o, wv_b)
        out[a:b] = o.flatten(1) @ wo.T
    return out


def mlp(x, w1, w3, w2):
    if x.shape[0] <= 16384:
        return (F.silu((x @ w1.T).float()) * (x @ w3.T).float()).to(torch.bfloat16) @ w2.T
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for a in range(0, x.shape[0], 16384):
        xa = x[a : a + 16384]
        out[a : a + 16384] = (F.silu((xa @ w1.T).float()) * (xa @ w3.T).float()).to(torch.bfloat16) @ w2.T
    return out


def moe(sd, x):
    scores = (x.float() @ sd["mlp.gate.weight"].float().T).sigmoid()
    orig = scores
    scores = scores + sd["mlp.gate.e_score_correction_bias"].float()
    g = scores.view(-1, N_GROUPS, N_EXPERTS // N_GROUPS)
    gi = g.topk(2, -1)[0].sum(-1).topk(TOPK_GROUPS, -1)[1]
    gmask = torch.ones(x.shape[0], N_GROUPS, dtype=torch.bool, device=x.device).scatter_(1, gi, False)
    scores = g.masked_fill(gmask.unsqueeze(-1), float("-inf")).flatten(1)
    ind = scores.topk(N_ACT, -1)[1]
    wts = orig.gather(1, ind)
    wts = wts / wts.sum(-1, keepdim=True) * ROUTE_SCALE
    y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    counts = torch.bincount(ind.flatten(), minlength=N_EXPERTS).tolist()
    for e in range(N_EXPERTS):
        if counts[e] == 0:
            continue
        p = f"mlp.experts.{e}."
        r, c = torch.where(ind == e)
        y[r] += mlp(x[r], W(sd, p + "gate_proj"), W(sd, p + "up_proj"), W(sd, p + "down_proj")).float() * wts[r, c, None]
    y += mlp(x, W(sd, "mlp.shared_experts.gate_proj"), W(sd, "mlp.shared_experts.up_proj"),
             W(sd, "mlp.shared_experts.down_proj")).float()
    return y.to(torch.bfloat16)


# ---------------------------------------------------------------- driver
@torch.inference_mode()
def run(tokens, dev, out_dir, chunk, dump_layers, mode="dsa", probe=None, distill_rows=None, student_dir=None,
        option_at=None):
    """option_at = (position, token ids): also return the logits of these tokens as the prediction of that position."""
    torch.cuda.set_device(dev)   # DeepGEMM launches on the current device
    ld = LayerLoader(dev)
    L = tokens.numel()
    freqs = precompute_freqs_cis(L).to(dev)
    mscale2 = (0.1 * 1.0 * math.log(40) + 1.0) ** 2 if YARN else 1.0
    emb = ld.load("model.embed_tokens.")["weight"]
    h = emb[tokens.to(dev)].float()
    del emb
    for i in range(N_LAYERS):
        t0 = time.time()
        sd = ld.load(f"model.layers.{i}.", exclude="mlp.")
        st = torch.load(f"{student_dir}/layer{i:02d}.pt", map_location=dev) if student_dir else None
        if st is not None and not st.get("deployed", False):   # an allocation may keep the deployed indexer
            sd["student.wq"], sd["student.wp"] = st["wq"], st["wp"]
            sd["student.linear"] = st.get("act") == "linear"
            sd["student.max"] = st.get("act") == "max"
        t1 = time.time()
        dump = {} if i in dump_layers else None
        distill = None if distill_rows is None else {"rows": distill_rows}
        h = h + mla_dsa(sd, rms_norm(h, sd["input_layernorm.weight"], NORM_EPS), freqs, mscale2, chunk, dump, mode, probe, distill).float()
        if distill is not None:
            torch.save(distill["layer"], f"{out_dir}/distill{i:02d}.pt")
            del distill
        post_ln_w = sd["post_attention_layernorm.weight"]
        del sd
        x = rms_norm(h, post_ln_w, NORM_EPS)
        del post_ln_w
        tl0 = time.time()
        sd_mlp = ld.load(f"model.layers.{i}.", exclude="self_attn.")
        t1 += time.time() - tl0
        if i < N_DENSE:
            h = h + mlp(x, W(sd_mlp, "mlp.gate_proj"), W(sd_mlp, "mlp.up_proj"), W(sd_mlp, "mlp.down_proj")).float()
        else:
            h = h + moe(sd_mlp, x).float()
        del sd_mlp, x
        if dump is not None:
            torch.save(dump, f"{out_dir}/layer{i:02d}.pt")
        torch.cuda.synchronize(dev)
        print(f"layer {i:2d} load {t1 - t0:5.1f}s compute {time.time() - t1:5.1f}s |h| {h.norm(dim=-1).mean():.1f}", flush=True)
    sd = ld.load("model.norm.")
    hn = rms_norm(h, sd["weight"], NORM_EPS)
    head = ld.load("lm_head.")["weight"]
    tok = tokens.to(dev)
    nll, hit = [], []
    for a in range(0, L - 1, 2048):
        b = min(a + 2048, L - 1)
        logits = (hn[a:b] @ head.T).float()
        nll.append(F.cross_entropy(logits, tok[a + 1:b + 1], reduction="none"))
        hit.append(logits.argmax(-1) == tok[a + 1:b + 1])
        if option_at is not None and a <= option_at[0] - 1 < b:
            opt = logits[option_at[0] - 1 - a, option_at[1]].cpu()
    if option_at is not None:
        return torch.cat(nll).cpu(), torch.cat(hit).cpu(), opt
    return torch.cat(nll).cpu(), torch.cat(hit).cpu()


def plant_chains(ids, L, n, hops, tok, n_bos=1, seed=1):
    """Variable tracking: n chains 'VAR a = 12345.', 'VAR b = VAR a.', ... scattered at increasing random depths;
    at the end, the value of every chain's last variable is asked. Returns token ids and answer positions."""
    import random
    import string
    rng = random.Random(seed)
    names = set()
    while len(names) < n * hops:
        names.add("".join(rng.choice(string.ascii_uppercase) for _ in range(5)))
    names = sorted(names)
    rng.shuffle(names)
    stmts, chains = [], []
    for c in range(n):
        vs = names[c * hops:(c + 1) * hops]
        val = str(rng.randint(10000, 99999))
        depths = sorted(rng.uniform(0.02, 0.98) for _ in range(hops))
        stmts.append((depths[0], f" VAR {vs[0]} = {val}. "))
        for j in range(1, hops):
            stmts.append((depths[j], f" VAR {vs[j]} = VAR {vs[j - 1]}. "))
        chains.append((vs[-1], val))
    stmts.sort()
    stmts = [(d, tok.encode(t).ids) for d, t in stmts]
    rng.shuffle(chains)
    head = tok.encode("\n\nAnswer each question using the VAR assignments in the text above.").ids
    recall, answer_rel = [], []
    for v, val in chains:
        recall += tok.encode(f" The value of VAR {v} is").ids
        code = tok.encode(f" {val}").ids
        answer_rel += list(range(len(recall), len(recall) + len(code)))
        recall += code + tok.encode(".").ids
    tail = head + recall
    hay = ids[n_bos:L - len(tail) - sum(len(t) for _, t in stmts)]
    out, prev = ids[:n_bos], 0
    for d, t in stmts:
        cut = int(len(hay) * d)
        out += hay[prev:cut] + t
        prev = cut
    out += hay[prev:]
    base = len(out) + len(head)
    out += tail
    assert len(out) == L, (len(out), L)
    return out, [base + r for r in answer_rel]


def plant_needles(ids, L, n, tok, n_bos=1):
    """Hide n 'door -> passkey' sentences at evenly spaced depths and recall them all at the end.
    Returns the token ids and the positions of the passkey tokens in the recall section."""
    import random
    rng = random.Random(0)
    names = ["amber", "basil", "cedar", "dahlia", "ember", "fennel", "garnet", "hazel",
             "indigo", "juniper", "kestrel", "lilac", "maple", "nutmeg", "onyx", "poppy"]
    doors = (names + [f"{a} {b}" for a in ["north", "south", "east", "west"] for b in names])[:n]
    codes = [str(rng.randint(10000, 99999)) for _ in doors]
    needle = [tok.encode(f" The passkey for the {d} door is {c}. ").ids for d, c in zip(doors, codes)]
    order = list(range(n))
    rng.shuffle(order)
    head = tok.encode("\n\nRecall every passkey hidden in the text above.").ids
    recall, answer_rel = [], []
    for i in order:
        pre = tok.encode(f" The passkey for the {doors[i]} door is").ids
        code = tok.encode(f" {codes[i]}").ids
        recall += pre
        answer_rel += list(range(len(recall), len(recall) + len(code)))
        recall += code + tok.encode(".").ids
    tail = head + recall
    hay = ids[n_bos:L - len(tail) - sum(map(len, needle))]
    out = ids[:n_bos]
    cuts = [int(len(hay) * (j + 1) / (n + 1)) for j in range(n)]
    prev = 0
    for j, cut in enumerate(cuts):
        out += hay[prev:cut] + needle[j]
        prev = cut
    out += hay[prev:]
    base = len(out) + len(head)
    out += tail
    assert len(out) == L, (len(out), L)
    return out, [base + r for r in answer_rel]


def ruler_sample(rec, tok, bos):
    """Token ids of a RULER sample (input, answer prefix, reference answer) and the token positions of every
    reference item, so that greedy decoding returns the reference exactly when every listed token is the argmax.
    RULER's prompts end with the answer prefix, so this teacher-forced check equals greedy generation of the
    reference in the listed order."""
    if "answer" in rec:   # chat-formatted sample: the prompt holds the template, the answer follows it directly
        prompt = bos + tok.encode(rec["prompt"]).ids
        ans = tok.encode(rec["answer"]).ids
        return prompt + ans, [list(range(len(prompt), len(prompt) + len(ans)))]
    items = rec["outputs"][:1] if rec.get("task", "").startswith("qa") else rec["outputs"]
    prompt = bos + tok.encode(rec["input"] + rec["answer_prefix"].rstrip()).ids
    cont = " " + ", ".join(items)
    enc = tok.encode(cont)
    spans, c = [], 1
    for it in items:
        spans.append((c, c + len(it)))
        c += len(it) + 2
    pos = [[len(prompt) + t for t, (a, b) in enumerate(enc.offsets) if a < e and b > s0 and enc.ids[t] is not None]
           for s0, e in spans]
    return prompt + enc.ids, pos


def run_ruler(args):
    import glob
    import json
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{CKPT}/tokenizer.json")
    bos = [0] if args.model == "v32" else [tok.token_to_id("[gMASK]"), tok.token_to_id("<sop>")]
    tasks = args.tasks.split(",") if args.tasks else sorted(os.path.basename(os.path.dirname(f))
                                                            for f in glob.glob(f"{args.ruler}/*/validation.jsonl"))
    a, b = map(int, args.indices.split("-"))
    tag = os.path.basename(args.student.rstrip("/")) if args.student else args.mode
    done = set()
    if os.path.exists(args.results):
        done = {(r["task"], r["index"]) for r in map(json.loads, open(args.results))}
    dev = torch.device(f"cuda:{args.gpu}")
    out_dir = f"{args.out}/ruler_tmp_{tag}_gpu{args.gpu}"
    os.makedirs(out_dir, exist_ok=True)
    for i in range(a, b + 1):  # sample-major, so that a partial run covers every task
        for task in tasks:
            if (task, i) in done:
                continue
            recs = open(f"{args.ruler}/{task}/validation.jsonl").readlines()
            if i >= len(recs):
                continue
            rec = json.loads(recs[i])
            rec["task"] = task
            ids, pos = ruler_sample(rec, tok, bos)
            opts = [tok.encode(o).ids[0] for o in rec["options"]] if "options" in rec else None
            res = run(torch.tensor(ids), dev, out_dir, args.chunk, set(), args.mode, None, None, args.student,
                      (pos[0][0], opts) if opts else None)
            nll, hit = res[:2]
            item_hit = [bool(all(hit[p - 1] for p in ps)) for ps in pos]
            flat = [p - 1 for ps in pos for p in ps]
            row = {"task": task, "index": i, "indexer": tag, "len": len(ids), "items": item_hit,
                   "score": sum(item_hit) / len(item_hit), "token_acc": hit[flat].float().mean().item(),
                   "answer_nll": nll[flat].mean().item()}
            if opts:   # multiple choice by the likelihood of the option letters at the answer position
                row["choice"] = rec["options"][int(res[2].argmax())]
                row["choice_correct"] = row["choice"] == rec["answer"]
            print(json.dumps(row), flush=True)
            with open(args.results, "a") as f:
                f.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", type=int, default=None, help="row index in the PG-19 test parquet")
    ap.add_argument("--tokens", default="", help="token file (torch tensor) to run instead of a book")
    ap.add_argument("--len", type=int, default=32768)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--model", default="v32", choices=["v32", "glm51"])
    ap.add_argument("--out", default="")
    ap.add_argument("--layers", default="all", help="layers to dump: all, none, or a comma list")
    ap.add_argument("--mode", default="dsa", choices=["dsa", "linear", "dense", "local"])
    ap.add_argument("--needles", type=int, default=0, help="hide this many door/passkey pairs and recall them at the end")
    ap.add_argument("--chains", type=int, default=0, help="variable-tracking chains (with --hops links each)")
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1, help="placement and values of the chains")
    ap.add_argument("--probe", action="store_true", help="per layer, measure the attention mass each top-k set covers")
    ap.add_argument("--distill", type=int, default=0, help="per layer, save indexer-training data for this many query rows")
    ap.add_argument("--distill-tail", type=int, default=0, help="with --distill: take the last this many rows instead")
    ap.add_argument("--student", default="", help="directory of re-trained indexers (layerNN.pt with wq, wp)")
    ap.add_argument("--ruler", default="", help="RULER data of this model (task/validation.jsonl), instead of a book")
    ap.add_argument("--tasks", default="", help="comma list of RULER tasks (default: all in --ruler)")
    ap.add_argument("--indices", default="0-19", help="sample range a-b (inclusive) of every task")
    ap.add_argument("--results", default="", help="jsonl that collects one line per RULER sample (resumable)")
    args = ap.parse_args()
    use_model(args.model)
    args.out = args.out or OUT
    if args.ruler:
        return run_ruler(args)

    import glob
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{CKPT}/tokenizer.json")
    bos = [0] if args.model == "v32" else [tok.token_to_id("[gMASK]"), tok.token_to_id("<sop>")]
    if args.tokens:   # a prepared token file, e.g. scripts/doc_prepare.py, named by its file name
        ids = torch.load(args.tokens).tolist()
        name = os.path.splitext(os.path.basename(args.tokens))[0]
        args.book = int(name[-2:])
        tag = f"doc_{name}" if name.startswith("doc") else name   # document, or a document named by its file
    else:
        tag = f"pg19_b{args.book}"
        text = pq.read_table(glob.glob(os.path.join(_WORK_ROOT, "data", "pg19", "data", "*.parquet"))[0]).column("text")[args.book].as_py()
        ids = bos + tok.encode(text).ids
    assert len(ids) >= args.len, f"book {args.book} has {len(ids)} tokens"
    answer = []
    if args.needles:
        ids, answer = plant_needles(ids, args.len, args.needles, tok, len(bos))
    if args.chains:
        ids, answer = plant_chains(ids, args.len, args.chains, args.hops, tok, len(bos), args.seed)
    tokens = torch.tensor(ids[:args.len])
    out_dir = f"{args.out}/{tag}_L{args.len}" + ("" if args.mode == "dsa" else f"_{args.mode}") \
        + (f"_needles{args.needles}" if args.needles else "") \
        + (f"_chains{args.chains}x{args.hops}" + (f"s{args.seed}" if args.seed != 1 else "") if args.chains else "") \
        + (f"_{os.path.basename(args.student.rstrip('/'))}" if args.student else "")
    os.makedirs(out_dir, exist_ok=True)
    dump_layers = set(range(N_LAYERS)) if args.layers == "all" else set() if args.layers == "none" else {int(s) for s in args.layers.split(",")}
    torch.save(tokens, f"{out_dir}/tokens.pt")
    dev = torch.device(f"cuda:{args.gpu}")
    probe = [] if args.probe else None
    distill_rows = None
    if args.distill:
        g = torch.Generator().manual_seed(args.book)
        distill_rows = torch.randint(4096, args.len, (args.distill,), generator=g).sort().values
        if args.distill_tail:   # the last rows instead: the question, options, and answer at the end of a prompt
            distill_rows, tag = torch.arange(args.len - args.distill_tail, args.len), f"{tag}_tail"
        out_dir = f"{args.out}/distill/{tag}_L{args.len}"
        os.makedirs(out_dir, exist_ok=True)
    nll, hit = run(tokens, dev, out_dir, args.chunk, dump_layers, args.mode, probe, distill_rows, args.student)
    if probe is not None:
        torch.save(probe, f"{out_dir}/probe.pt")
    torch.save({"nll": nll, "hit": hit, "answer": answer}, f"{out_dir}/nll.pt")
    if answer:
        ans = torch.tensor(answer) - 1  # nll[i] predicts token i + 1
        print(f"needles: answer-token accuracy {hit[ans].float().mean():.3f} nll {nll[ans].mean():.3f} over {len(answer)} tokens")
    q = len(nll) // 4
    print(f"loss all {nll.mean():.3f} | by quarter " + " ".join(f"{nll[j * q:(j + 1) * q].mean():.3f}" for j in range(4)))


if __name__ == "__main__":
    main()
