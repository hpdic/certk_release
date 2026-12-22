# CertK: Distributed Certified Indexing for Sharded Sparse Attention in Long-Context Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.31652-b31b1b.svg)](https://arxiv.org/abs/2612.31652)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Sparse attention in models such as DeepSeek-V3.2 and GLM-5.1 runs an indexer over the key cache and keeps the k
highest-scoring keys for each query. CertK speeds up that selection in two stages.

- **Local screening.** A scorer with four heads replaces the full indexer on every cached key. The full indexer
  rescores only the k' = 2k keys that the scorer ranks highest.
- **Distributed selection.** Under decode context parallelism (DCP), each GPU holds a shard of the key cache, and vLLM
  gathers k candidates from every GPU. CertK-Short sends only the top ceil(2k/N)+1 candidates of each of the N GPUs
  together with the highest score that each GPU holds back. If every merged candidate outscores all held-back scores,
  the merge is certified exact; otherwise the GPUs fall back to the full exchange. Distributed selection therefore
  preserves the exact top k among the screened candidates.

This repository contains the CUDA and Triton kernels, a plugin for vLLM 0.33.0, and the scripts that train the
screening scorer.

## Repository layout

| Path | Contents |
|---|---|
| `src/certk.py` | Python API of the CUDA selection kernels: prefill, paged decode, and fused FP8 multi-head top-k |
| `src/serving.py` | Adapters for ragged prefill and paged decode batches of vLLM and SGLang |
| `src/certk_fast_ops.py` | Triton kernels for the local candidate list and radix order statistics |
| `src/certk_vllm/` | vLLM 0.33.0 plugin (CertK-Short under DCP and the single-GPU cascade) and a CUDA-event profiler |
| `src/cuda/certk.cu` | CUDA kernels of certified selection for sm_80 and sm_90a |
| `src/cuda/mqa_topk_fused.cu` | Fused FP8 MQA scoring and top-k with TMA and WGMMA (sm_90a) |
| `src/cuda/baselines/` | The vLLM top-k kernel, unchanged, for comparison |
| `src/v32_stream.py`, `src/v32_multibook.py` | Layer-streaming prefill of DeepSeek-V3.2 on one GPU, which records the indexer inputs and attention targets for training |
| `src/train_indexer.py` | Training of the four-head screening scorer |
| `patches/` | A DeepGEMM patch for Hopper builds |
| `tests/` | Interface tests without a GPU and exactness tests on a GPU |

## Requirements

- Linux and an NVIDIA GPU: Hopper (H100, H200, GH200; sm_90a) or Ampere (A100; sm_80). The fused FP8 MQA kernel
  needs Hopper.
- Python 3.10 or newer, PyTorch 2.4 or newer with Triton, and a CUDA toolkit whose `nvcc` matches the CUDA version of
  PyTorch. The CUDA extensions compile on first use through `torch.utils.cpp_extension`.
- For `certk.mqa_topk_fused`: the `deep_gemm` Python package, whose include directory provides the CUTLASS and CuTe
  headers that the kernel compiles against.
- For the vLLM plugin: vLLM 0.33.0. The plugin patches internal functions of that version and does not support others.
- For training: `safetensors`, `tokenizers`, `pyarrow`, the DeepSeek-V3.2 FP8 checkpoint, and the PG-19 test split
  in Parquet format.

## Installation

```bash
git clone https://github.com/hpdic/certk_release.git
cd certk_release
pip install -e .             # kernels, adapters, and the vLLM plugin entry point
pip install -e ".[train]"    # dependencies of the training scripts
source env.sh                # optional: build, cache, model, and data directories under $CERTK_WORK_ROOT
```

`env.sh` places all generated files under `CERTK_WORK_ROOT` (default `~/certk_work`): models in
`$CERTK_WORK_ROOT/models`, data in `$CERTK_WORK_ROOT/data/certk`, and compiled extensions in
`$CERTK_WORK_ROOT/build/certk_ext`. It targets sm_90a by default; set `TORCH_CUDA_ARCH_LIST=8.0` on A100.

## Exact top-k selection

`certk_topk_relu` returns the exact top-k keys of the score sum_r w_r * relu(q_r . k) for causal queries.

```python
import torch
import certk

dev, D, K = "cuda", 128, 2048
Q, N = 2048, 32768
t0 = N - Q   # query i sits at position t0 + i and sees keys 0 .. t0 + i
k = (torch.randn(N, D, device=dev) * 0.5).to(torch.float8_e4m3fn)   # FP8 keys on Hopper; use bfloat16 on Ampere
ks = torch.rand(N, device=dev) + 0.5                                  # per-key FP8 scales (None for bfloat16 keys)
q = (torch.randn(Q, 4, D, device=dev) * 0.5).to(k.dtype)            # four query vectors per token
w = torch.randn(Q, 4, device=dev) * 0.5                               # signed head weights
idx, _, _ = certk.certk_topk_relu(q, w, k, t0, K, ks=ks)             # [Q, K] key indices
```

`certk.ext().full_scores(q, k, ks, t0, w)` computes all scores densely for comparison. `tests/test_certk.py` checks
the kernels against such dense references, including the paged decode kernels and `certk.mqa_topk_fused`.

## vLLM plugin

The plugin hooks the sparse-attention indexer of DeepSeek-V3.2 in vLLM 0.33.0. It stays inert unless `CERTK_VLLM=1`
is set. `pip install` registers it under the `vllm.general_plugins` entry point; a process can also call
`certk_vllm.patch_vllm()` before it constructs `vllm.LLM`. We ran the plugin with one process per GPU
(`distributed_executor_backend="external_launcher"` and `VLLM_ENABLE_V1_MULTIPROCESSING=0`), each calling
`patch_vllm()`.

| Variable | Default | Meaning |
|---|---|---|
| `CERTK_VLLM` | `0` | `1` enables the hooks |
| `CERTK_STUDENTS` | unset | Directory of the trained scorer (`layer00.pt` to `layer60.pt`) |
| `CERTK_DCP_MODE` | `short` | `short`: screening and CertK-Short; `dsa_short`: full indexer and CertK-Short; `legacy`: screening on each shard and the full vLLM exchange; `stock_split`: vLLM selection with CertK sub-chunk sizing only |
| `CERTK_DCP_LOCAL_MIN` | `0` (k') | Smallest local shard width that uses screening under DCP |
| `CERTK_MULT` | `2` | Candidate multiplier k'/k |
| `CERTK_PROFILE` | `0` | `1` records CUDA-event times of the indexer, local top-k, gather, merge, and attention |
| `CERTK_VERIFY` | `0` | `1` checks recall against the full indexer on sampled rows (one GPU, no DCP) |

```python
import os
os.environ.update(CERTK_VLLM="1", CERTK_STUDENTS="/path/to/students/r4", CERTK_DCP_LOCAL_MIN="16384")

import certk_vllm
certk_vllm.patch_vllm()

from vllm import LLM
TP, DCP = 8, 8   # tensor and decode context parallel sizes
llm = LLM(model="/path/to/DeepSeek-V3.2", tensor_parallel_size=TP, decode_context_parallel_size=DCP,
          kv_cache_dtype="fp8_ds_mla", attention_config={"backend": "FLASHMLA_SPARSE"},
          max_num_batched_tokens=4096, trust_remote_code=True)
print(certk_vllm.stats())   # calls of each selection path, certified and fallback rows
```

## Training the screening scorer

The scorer learns a query projection and head weights with four heads; the key side of the deployed indexer stays
unchanged. Training data come from a layer-streaming prefill of DeepSeek-V3.2 on one GPU, which loads, applies, and
drops one layer at a time.

```bash
source env.sh
# Model in $CERTK_MODEL_ROOT/DeepSeek-V3.2; PG-19 test split in $CERTK_WORK_ROOT/data/pg19/data/*.parquet.
# 1. Record the indexer inputs and the attention target of 1,024 query rows per layer for four 128K-token books.
python src/v32_multibook.py --specs "distill:21:1024;distill:44:1024;distill:55:1024;distill:61:1024"
# 2. Train the four-head scorer of every layer on books 21, 44, and 55, and validate on book 61.
python src/train_indexer.py --r 4 --train-books 21,44,55 --val-book 61
# The scorer is written to $CERTK_DATA_ROOT/students/r4/layer00.pt .. layer60.pt ($CERTK_STUDENTS/r4 if set).
```

## Tests

```bash
pytest -m "not gpu"            # interfaces and input validation, no GPU needed
python tests/test_certk.py 0   # exactness of every kernel on GPU 0
```

## Citation

```bibtex
@article{zhao2026certk,
  title   = {CertK: Distributed Certified Indexing for Sharded Sparse Attention in Long-Context Language Models},
  author  = {Zhao, Dongfang},
  journal = {arXiv preprint arXiv:2612.31652},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.31652}
}
```

## License

CertK is released under the Apache License 2.0 (see `LICENSE`). `NOTICE` lists third-party code and headers.

## Contact

Dongfang Zhao, dzhao@cs.washington.edu
