# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Amortized multi-sequence layer-streaming prefill of 671B DeepSeek-V3.2 on one GPU.

Loads each layer's 690 GB FP8 checkpoint weights ONCE and advances K sequences/students
through the exact same mla_dsa / mlp / moe / lm_head functions from v32_stream.py
(100% bitwise identical to running v32_stream.py K times, with Kx fewer disk/dequant passes).

Spec format (--specs semicolon-separated):
  distill:<book>:<n_rows>               -> saves <out>/distill/pg19_b<book>_L<len>/distill00..60.pt + nll.pt
  book:<book>:<student_dir_or_dsa>      -> saves <out>/pg19_b<book>_L<len>[_<student>]/nll.pt
  chain:<book>:<chains>:<hops>:<seed>:<student_dir_or_dsa>
                                        -> saves <out>/pg19_b<book>_L<len>_chains<c>x<h>[s<seed>][_<student>]/nll.pt
"""
import argparse
import glob
import math
import os
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import v32_stream as M


def pre_dequant_inplace(sd):
    """Dequantize FP8 weight matrices once in-place (exact no-op inside M.W thereafter)."""
    for k in list(sd.keys()):
        if k.endswith(".weight") and sd[k].dtype == torch.float8_e4m3fn:
            sk = k[:-7] + ".weight_scale_inv"
            if sk in sd:
                sd[k] = M.dequant(sd[k], sd.pop(sk))


def parse_jobs(specs_str, seq_len, out_root, tok, pq_col):
    bos = [0]
    book_cache = {}

    def get_book_ids(b):
        if b not in book_cache:
            text = pq_col[b].as_py()
            ids = bos + tok.encode(text).ids
            assert len(ids) >= seq_len, f"book {b} only has {len(ids)} tokens < {seq_len}"
            book_cache[b] = ids
        return list(book_cache[b])

    jobs = []
    for raw in [s.strip() for s in specs_str.split(";") if s.strip()]:
        parts = raw.split(":")
        kind = parts[0]
        if kind == "distill":
            book, n_rows = int(parts[1]), int(parts[2])
            out_dir = f"{out_root}/distill/pg19_b{book}_L{seq_len}"
            if os.path.exists(f"{out_dir}/distill60.pt") and os.path.exists(f"{out_dir}/nll.pt"):
                print(f"[SKIP] already complete: {out_dir}", flush=True)
                continue
            os.makedirs(out_dir, exist_ok=True)
            ids = get_book_ids(book)
            tokens = torch.tensor(ids[:seq_len], dtype=torch.long)
            torch.save(tokens, f"{out_dir}/tokens.pt")
            g = torch.Generator().manual_seed(book)
            d_rows = torch.randint(4096, seq_len, (n_rows,), generator=g).sort().values
            jobs.append(dict(
                name=f"distill_b{book}", tokens=tokens, answer=[], out_dir=out_dir,
                distill_rows=d_rows, student_dir="",
            ))
        elif kind == "book":
            book = int(parts[1])
            st_dir = "" if parts[2] in ("", "dsa", "none") else parts[2]
            st_suf = f"_{os.path.basename(st_dir.rstrip('/'))}" if st_dir else ""
            out_dir = f"{out_root}/pg19_b{book}_L{seq_len}{st_suf}"
            if os.path.exists(f"{out_dir}/nll.pt"):
                print(f"[SKIP] already complete: {out_dir}", flush=True)
                continue
            os.makedirs(out_dir, exist_ok=True)
            ids = get_book_ids(book)
            tokens = torch.tensor(ids[:seq_len], dtype=torch.long)
            torch.save(tokens, f"{out_dir}/tokens.pt")
            jobs.append(dict(
                name=f"b{book}{st_suf}", tokens=tokens, answer=[], out_dir=out_dir,
                distill_rows=None, student_dir=st_dir,
            ))
        elif kind == "chain":
            book, n_c, hops, seed = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            st_dir = "" if parts[5] in ("", "dsa", "none") else parts[5]
            st_suf = f"_{os.path.basename(st_dir.rstrip('/'))}" if st_dir else ""
            seed_suf = f"s{seed}" if seed != 1 else ""
            out_dir = f"{out_root}/pg19_b{book}_L{seq_len}_chains{n_c}x{hops}{seed_suf}{st_suf}"
            if os.path.exists(f"{out_dir}/nll.pt"):
                print(f"[SKIP] already complete: {out_dir}", flush=True)
                continue
            os.makedirs(out_dir, exist_ok=True)
            ids, answer = M.plant_chains(get_book_ids(book), seq_len, n_c, hops, tok, len(bos), seed)
            tokens = torch.tensor(ids[:seq_len], dtype=torch.long)
            torch.save(tokens, f"{out_dir}/tokens.pt")
            jobs.append(dict(
                name=f"c{book}_s{seed}{st_suf}", tokens=tokens, answer=answer, out_dir=out_dir,
                distill_rows=None, student_dir=st_dir,
            ))
        else:
            raise ValueError(f"Unknown spec kind: {raw}")
    return jobs


@torch.inference_mode()
def run_multi(jobs, dev, seq_len, chunk):
    if not jobs:
        print("No pending jobs to run.", flush=True)
        return
    torch.cuda.set_device(dev)
    can_pre_dequant = len(jobs) > 1 and torch.cuda.get_device_properties(dev).total_memory >= 70 * (1024 ** 3)
    print(f"Running {len(jobs)} sequences on {torch.cuda.get_device_name(dev)} "
          f"(pre_dequant={can_pre_dequant}): {[j['name'] for j in jobs]}", flush=True)

    ld = M.LayerLoader(dev)
    freqs = M.precompute_freqs_cis(seq_len).to(dev)
    mscale2 = (0.1 * 1.0 * math.log(40) + 1.0) ** 2 if M.YARN else 1.0

    emb = ld.load("model.embed_tokens.")["weight"]
    h_cpu = []
    for jb in jobs:
        h_init = emb[jb["tokens"].to(dev)].float().cpu()
        if len(jobs) <= 3:
            try:
                h_init = h_init.pin_memory()
            except RuntimeError:
                pass
        h_cpu.append(h_init)
    del emb
    torch.cuda.empty_cache()

    for i in range(M.N_LAYERS):
        t0 = time.time()
        sd_attn = ld.load(f"model.layers.{i}.", exclude="mlp.")
        if can_pre_dequant:
            pre_dequant_inplace(sd_attn)
        t_load = time.time() - t0

        tc0 = time.time()
        st_cache = {}
        for j, jb in enumerate(jobs):
            sd = dict(sd_attn)
            sdir = jb["student_dir"]
            if sdir:
                if sdir not in st_cache:
                    st_cache[sdir] = torch.load(f"{sdir}/layer{i:02d}.pt", map_location=dev)
                st = st_cache[sdir]
                if not st.get("deployed", False):
                    sd["student.wq"], sd["student.wp"] = st["wq"], st["wp"]
                    sd["student.linear"] = st.get("act") == "linear"
                    sd["student.max"] = st.get("act") == "max"
            nb = h_cpu[j].is_pinned()
            h = h_cpu[j].to(dev, non_blocking=nb)
            dist_pt = f"{jb['out_dir']}/distill{i:02d}.pt"
            need_dist = (jb["distill_rows"] is not None) and not (os.path.exists(dist_pt) and os.path.getsize(dist_pt) > 100_000)
            distill = {"rows": jb["distill_rows"]} if need_dist else None
            h = h + M.mla_dsa(
                sd, M.rms_norm(h, sd["input_layernorm.weight"], M.NORM_EPS),
                freqs, mscale2, chunk, None, "dsa", None, distill
            ).float()
            if distill is not None:
                tmp_pt = f"{dist_pt}.tmp.{os.getpid()}"
                torch.save(distill["layer"], tmp_pt)
                os.replace(tmp_pt, dist_pt)
                del distill
            h_cpu[j].copy_(h, non_blocking=nb)
            torch.cuda.synchronize(dev)
            del h, sd
        del st_cache

        post_ln_w = sd_attn["post_attention_layernorm.weight"]
        del sd_attn

        tl1 = time.time()
        sd_mlp = ld.load(f"model.layers.{i}.", exclude="self_attn.")
        if can_pre_dequant:
            pre_dequant_inplace(sd_mlp)
        t_load += time.time() - tl1

        for j in range(len(jobs)):
            nb = h_cpu[j].is_pinned()
            h = h_cpu[j].to(dev, non_blocking=nb)
            x = M.rms_norm(h, post_ln_w, M.NORM_EPS)
            if i < M.N_DENSE:
                h = h + M.mlp(x, M.W(sd_mlp, "mlp.gate_proj"), M.W(sd_mlp, "mlp.up_proj"), M.W(sd_mlp, "mlp.down_proj")).float()
            else:
                h = h + M.moe(sd_mlp, x).float()
            h_cpu[j].copy_(h, non_blocking=nb)
            torch.cuda.synchronize(dev)
            del x, h
        del sd_mlp, post_ln_w
        t_comp = time.time() - tc0 - (time.time() - tl1 if False else 0.0)
        print(f"layer {i:2d}/{M.N_LAYERS - 1} | K={len(jobs)} | load+deq {t_load:5.1f}s | total {time.time() - t0:5.1f}s", flush=True)

    sd_norm_w = ld.load("model.norm.")["weight"]
    head = ld.load("lm_head.")["weight"]
    for j, jb in enumerate(jobs):
        h = h_cpu[j].to(dev)
        hn = M.rms_norm(h, sd_norm_w, M.NORM_EPS)
        del h
        tok_gpu = jb["tokens"].to(dev)
        nll_parts, hit_parts = [], []
        for a in range(0, seq_len - 1, 2048):
            b = min(a + 2048, seq_len - 1)
            logits = (hn[a:b] @ head.T).float()
            nll_parts.append(F.cross_entropy(logits, tok_gpu[a + 1:b + 1], reduction="none"))
            hit_parts.append(logits.argmax(-1) == tok_gpu[a + 1:b + 1])
        nll = torch.cat(nll_parts).cpu()
        hit = torch.cat(hit_parts).cpu()
        nll_pt = f"{jb['out_dir']}/nll.pt"
        tmp_nll = f"{nll_pt}.tmp.{os.getpid()}"
        torch.save({"nll": nll, "hit": hit, "answer": jb["answer"]}, tmp_nll)
        os.replace(tmp_nll, nll_pt)
        msg = f"[DONE] {jb['name']} -> mean_nll={nll.mean():.4f}"
        if jb["answer"]:
            ans = torch.tensor(jb["answer"], dtype=torch.long) - 1
            msg += f" | chain_acc={hit[ans].float().mean():.4f} ({ans.numel()} toks)"
        print(msg, flush=True)
        del hn, tok_gpu


def main():
    work_root = os.environ.get("CERTK_WORK_ROOT", os.path.expanduser("~/certk_work"))
    data_root = os.environ.get("CERTK_DATA_ROOT", os.path.join(work_root, "data", "certk"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True, help="semicolon-separated job specs")
    ap.add_argument("--len", type=int, default=131072)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(data_root, "dumps"))
    args = ap.parse_args()

    M.use_model("v32")
    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer.from_file(f"{M.CKPT}/tokenizer.json")
    pq_col = pq.read_table(glob.glob(os.path.join(work_root, "data", "pg19", "data", "*.parquet"))[0]).column("text")
    jobs = parse_jobs(args.specs, args.len, args.out, tok, pq_col)
    run_multi(jobs, torch.device(f"cuda:{args.gpu}"), args.len, args.chunk)


if __name__ == "__main__":
    main()
