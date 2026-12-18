# Copyright 2026 Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.33.0 general plugin for CertK two-round distributed & single-GPU indexing."""

from .plugin import enabled, patch_vllm, reset_stats, stats

__all__ = ["enabled", "patch_vllm", "reset_stats", "stats"]
