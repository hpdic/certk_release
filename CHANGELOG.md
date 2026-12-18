# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-18

Initial release.

- CUDA kernels for exact top-k selection by certified exclusion in prefill and paged decode, for sm_80 and sm_90a.
- Fused FP8 MQA scoring and top-k for Hopper with TMA and WGMMA.
- Triton kernels for the local candidate list and radix order statistics.
- vLLM 0.33.0 plugin with CertK-Short under decode context parallelism, the single-GPU screening cascade, and a
  CUDA-event profiler.
- Scripts that record DeepSeek-V3.2 indexer inputs by layer-streaming prefill and train the four-head screening scorer.
