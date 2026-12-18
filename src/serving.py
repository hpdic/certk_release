# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Matrix-free serving-engine wrappers (vLLM and SGLang) for CertK prefill and paged decode."""
import torch

from certk import (
    certk_topk_relu,
    decode_adaptive_pca_topk,
    decode_topk,
    indexer_topk,
    mqa_topk_fused,
)


def mqa_ragged_prefill_topk(q_fp8, k_fp8, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke,
                            topk=2048, cap=16384, topk_indices_offset=None, out=None):
    """Zero-retraining matrix-free multi-head FP8 MQA prefill selection for vLLM / SGLang ragged batches."""
    ks = cu_seqlen_ks.to(torch.int32).contiguous()
    ke = cu_seqlen_ke.to(torch.int32).contiguous()
    sel, _ = mqa_topk_fused(q_fp8, k_fp8, k_scale, weights, ks, ke, topk=topk, cap=cap, out=out)
    if topk_indices_offset is not None:
        off = topk_indices_offset.to(torch.int32)[:, None]
        sel = torch.where(sel >= 0, sel + off, sel)
    return sel


class CertKMatrixFreeIndexer:
    """Drop-in matrix-free sparse-attention indexer adapter for compact envelopes or un-retrained FP8 MQA."""

    def __init__(self, topk=2048, pca_energy64=0.0):
        self.topk = topk
        self.pca_energy64 = pca_energy64

    def prefill_envelope(self, q_env, k_cache, k_scale=None, t0=0, weights=None):
        if weights is not None:
            return certk_topk_relu(q_env, weights, k_cache, t0, topk=self.topk, ks=k_scale)[0]
        return indexer_topk(q_env, k_cache, k_scale=k_scale, t0=t0, k=self.topk)

    def prefill_mqa(self, q_fp8, k_fp8, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke,
                    cap=16384, topk_indices_offset=None, out=None):
        return mqa_ragged_prefill_topk(
            q_fp8, k_fp8, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke,
            topk=self.topk, cap=cap, topk_indices_offset=topk_indices_offset, out=out
        )

    def decode(self, q_env, cache_std, table_std, lens, pool,
               cache_pre=None, cache_suf=None, table_split=None, weights=None, cap=None):
        tbl_sp = table_split if table_split is not None else table_std
        idx, _, _, _, _, _ = decode_adaptive_pca_topk(
            q_env, cache_pre, cache_suf, cache_std, tbl_sp, table_std,
            lens, pool, self.pca_energy64, topk=self.topk, cap=cap, W=weights
        )
        return idx


class CertKSGLangIndexer(CertKMatrixFreeIndexer):
    """Drop-in ragged prefill and paged decode indexer adapter following SGLang offset conventions."""

    def forward_ragged(self, q_fp8, k_fp8, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke,
                       topk_indices_offset=None, cap=16384, out=None):
        return self.prefill_mqa(
            q_fp8, k_fp8, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke,
            cap=cap, topk_indices_offset=topk_indices_offset, out=out
        )


__all__ = [
    "CertKMatrixFreeIndexer",
    "CertKSGLangIndexer",
    "certk_topk_relu",
    "decode_adaptive_pca_topk",
    "decode_topk",
    "indexer_topk",
    "mqa_ragged_prefill_topk",
    "mqa_topk_fused",
]
