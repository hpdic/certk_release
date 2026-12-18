# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Train a lightning indexer with fewer heads against the main attention (DSA's warm-up objective).

The key side (wk, k_norm, the FP8 key cache) stays as deployed; only the query projection wq_b and
the head-weight projection weights_proj are re-learned with r heads instead of 64. The target for
query t is p_t, the main attention averaged over its 128 heads, and the loss is KL(p_t || softmax(I_t))
over all causal keys, as in the dense warm-up of DeepSeek-V3.2. Data come from v32_stream.py --distill.

Validation reports, for held-out query rows, the share of p_t covered by each indexer's top-2048:
the student, the deployed 64-head indexer, the head-collapsed u.k, and the oracle (top-2048 of p_t).
"""
import argparse
import json
import os

import torch
import torch.nn as nn

import v32_stream as M
from v32_stream import IDX_DIM, ROPE, TOPK, LayerLoader, W, act_quant, apply_rotary_emb, fp8_dequant, precompute_freqs_cis


def hadamard_matrix(n, dev):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h.to(dev) * n ** -0.5


class Student(nn.Module):
    def __init__(self, wq, wp, had):
        super().__init__()
        self.wq, self.wp, self.had = nn.Parameter(wq.float()), nn.Parameter(wp.float()), had

    def forward(self, qr, x, freqs, quant=False):
        r = self.wp.shape[0]
        q = (qr.float() @ self.wq.T).view(-1, r, IDX_DIM)
        q_pe, q_nope = q.split([ROPE, IDX_DIM - ROPE], -1)
        q = torch.cat([apply_rotary_emb(q_pe, freqs, M.IDX_ROPE_INTERLEAVED), q_nope], -1)
        if M.IDX_FP8:
            q = q @ self.had
            if quant:
                q = fp8_dequant(*act_quant(q))
        w = (x.float() @ self.wp.T) * r ** -0.5 * IDX_DIM ** -0.5
        return q, w


def index_scores(q, w, k, act="relu"):
    """q [B, r, D], w [B, r], k [L, D] -> [B, L]."""
    if act == "linear":  # sum_j w_j (q_j . k) = (sum_j w_j q_j) . k: one MIPS vector per query
        return torch.einsum("brd,br->bd", q, w) @ k.T
    s = torch.einsum("brd,ld->brl", q, k)
    if act == "max":  # max_j w_j (q_j . k): still an inner-product search, over r vectors
        return (s * w[..., None]).amax(1)
    return torch.einsum("brl,br->bl", torch.relu(s), w)


def causal(s, rows):
    return s.masked_fill(torch.arange(s.shape[1], device=s.device)[None, :] > rows[:, None], float("-inf"))


def load_book(book, layer, dev):
    name = f"pg19_b{book}" if str(book).isdigit() else book   # a PG-19 book or a named document, e.g. heldout_doc00
    dump_root = os.environ.get("CERTK_DUMP_DIR", M.OUT)
    p = f"{dump_root}/distill/{name}_L131072/distill{layer:02d}.pt"
    if not os.path.exists(p):
        p = f"{M.OUT}/distill/{name}_L131072/distill{layer:02d}.pt"
    d = torch.load(p, map_location="cpu")
    d["kf"] = fp8_dequant(d["k"].to(dev), d["k_s"].to(dev))
    for n in ("rows", "qr", "x", "w", "p_idx", "p_val"):
        d[n] = d[n].to(dev)
    d["p_val"] = d["p_val"].float()
    d["teacher_q"] = fp8_dequant(d["q"].to(dev), d["q_s"].to(dev))
    return d


def coverage(scores, rows, p_idx, p_val):
    """Share of p covered by the top-k of each row's causal scores."""
    top = causal(scores, rows).topk(TOPK, -1).indices
    dense = torch.zeros_like(scores).scatter_add_(1, p_idx.clamp_min(0).long(), p_val * (p_idx >= 0))
    return dense.gather(1, top).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="v32", choices=["v32", "glm51"])
    ap.add_argument("--layers", default="all")
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--train-books", default="21,44,55")
    ap.add_argument("--val-book", default="61")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--act", default="relu", choices=["relu", "linear", "max"], help="linear with r = 1 is plain MIPS; max takes the best of r vectors")
    ap.add_argument("--target", default="attn", choices=["attn", "teacher"])
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--nested", default="", help="ReLU only: comma list of head counts, ending at r, whose leading heads "
                    "each form a student of their own, trained jointly (e.g. 2,4,8,16,32)")
    args = ap.parse_args()
    nest = [int(m) for m in args.nested.split(",")] if args.nested else [args.r]
    assert nest[-1] == args.r and (len(nest) == 1 or args.act == "relu")
    M.use_model(args.model)
    work_root = os.environ.get("CERTK_WORK_ROOT", os.path.expanduser("~/certk_work"))
    data_root = os.environ.get("CERTK_DATA_ROOT", os.path.join(work_root, "data", "certk"))
    default_root = os.path.join(data_root, "students" if args.model == "v32" else "glm51_students")
    students = os.environ.get("CERTK_STUDENTS", default_root)
    dev = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(0)
    had = hadamard_matrix(IDX_DIM, dev)
    freqs_all = precompute_freqs_cis(131072).to(dev)
    n_layers, n_teacher = M.N_LAYERS, M.IDX_HEADS
    ld = LayerLoader(dev)
    out = f"{students}/r{args.r}" + ("" if args.act == "relu" else f"_{args.act}") + args.tag
    os.makedirs(out, exist_ok=True)
    layers = range(n_layers) if args.layers == "all" else [int(s) for s in args.layers.split(",")]
    for li in layers:
        books = [load_book(b, li, dev) for b in args.train_books.split(",")]
        val = load_book(args.val_book, li, dev)
        sd = ld.load(f"model.layers.{li}.self_attn.indexer.")
        wq_t, wp_t = W(sd, "wq_b").view(n_teacher, IDX_DIM, -1), sd["weights_proj.weight"].float()
        # start from the r teacher heads with the largest mean |w_h| ||q_h|| on the training rows
        imp = sum((b["w"].abs() * b["teacher_q"].norm(dim=-1)).mean(0) for b in books)
        heads = imp.topk(args.r).indices
        model = Student(wq_t[heads].flatten(0, 1), wp_t[heads] * (args.r / n_teacher) ** 0.5, had)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / args.steps)
        for step in range(args.steps):
            b = books[step % len(books)]
            i = torch.randint(0, b["rows"].numel(), (args.batch,), device=dev)
            rows = b["rows"][i]
            q, w = model(b["qr"][i], b["x"][i], freqs_all[rows])
            if len(nest) > 1:   # the score of every leading group of heads, as one student each
                cs = (torch.relu(torch.einsum("brd,ld->brl", q, b["kf"])) * w[..., None]).cumsum(1)
                pi, pv = b["p_idx"][i], b["p_val"][i] * (b["p_idx"][i] >= 0)
                pv = pv / pv.sum(-1, keepdim=True)
                loss = 0
                for m in nest:
                    s = causal(cs[:, m - 1], rows)
                    loss = loss + -(pv * (s.gather(1, pi.clamp_min(0).long()) - s.logsumexp(-1, keepdim=True))).sum(-1).mean()
                loss = loss / len(nest)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                continue
            s = causal(index_scores(q, w, b["kf"], args.act), rows)
            lse = s.logsumexp(-1, keepdim=True)
            if args.target == "attn":
                pi, pv = b["p_idx"][i], b["p_val"][i] * (b["p_idx"][i] >= 0)
                pv = pv / pv.sum(-1, keepdim=True)
                loss = -(pv * (s.gather(1, pi.clamp_min(0).long()) - lse)).sum(-1).mean()
            else:  # the deployed indexer's own distribution, which the main model was sparse-trained on
                with torch.no_grad():
                    pt = causal(index_scores(b["teacher_q"][i], b["w"][i], b["kf"]), rows).softmax(-1)
                loss = -(pt * (s - lse).clamp_min(-1e4)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        res = {"layer": li, "r": args.r, "act": args.act, "target": args.target, "loss": loss.item()}
        with torch.no_grad():
            cov = {m: [] for m in ("student", "dsa", "linear", "oracle")}
            for a in range(0, val["rows"].numel(), 32):
                sl = slice(a, a + 32)
                rows, pi, pv = val["rows"][sl], val["p_idx"][sl], val["p_val"][sl]
                q, w = model(val["qr"][sl], val["x"][sl], freqs_all[rows], quant=True)
                tq, tw = val["teacher_q"][sl], val["w"][sl]
                cov["student"].append(coverage(index_scores(q, w, val["kf"], args.act), rows, pi, pv))
                if len(nest) > 1:
                    cs = (torch.relu(torch.einsum("brd,ld->brl", q, val["kf"])) * w[..., None]).cumsum(1)
                    for m in nest[:-1]:
                        cov.setdefault(f"student{m}", []).append(coverage(cs[:, m - 1], rows, pi, pv))
                cov["dsa"].append(coverage(index_scores(tq, tw, val["kf"]), rows, pi, pv))
                cov["linear"].append(coverage(torch.einsum("bhd,bh->bd", tq, tw) @ val["kf"].T, rows, pi, pv))
                cov["oracle"].append(pv[:, :TOPK].sum(1))
            res.update({m: torch.cat(v).mean().item() for m, v in cov.items()})
        torch.save({"wq": model.wq.detach().bfloat16().cpu(), "wp": model.wp.detach().bfloat16().cpu(), "act": args.act},
                   f"{out}/layer{li:02d}.pt")
        for m in nest[:-1]:   # the leading m heads, rescaled to the m ** -0.5 of inference
            os.makedirs(f"{out}_{m}", exist_ok=True)
            torch.save({"wq": model.wq.detach()[:m * IDX_DIM].bfloat16().cpu(),
                        "wp": (model.wp.detach()[:m] * (m / args.r) ** 0.5).bfloat16().cpu(), "act": "relu"},
                       f"{out}_{m}/layer{li:02d}.pt")
        print(json.dumps(res), flush=True)
        del books, val, sd, model, opt


if __name__ == "__main__":
    main()
