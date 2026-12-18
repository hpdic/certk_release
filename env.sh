# SPDX-FileCopyrightText: Copyright (c) 2026, Dongfang Zhao <dzhao@cs.washington.edu>
# SPDX-License-Identifier: Apache-2.0
# Environment configuration for CertK (Hopper sm_90a & Ampere sm_80/sm_86).
# Usage: source /path/to/certk/env.sh
export CERTK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CERTK_WORK_ROOT="${CERTK_WORK_ROOT:-${HOME}/certk_work}"
export CERTK_DATA_ROOT="${CERTK_DATA_ROOT:-${CERTK_WORK_ROOT}/data/certk}"
export CERTK_MODEL_ROOT="${CERTK_MODEL_ROOT:-${CERTK_WORK_ROOT}/models}"
export CERTK_EXT_BUILD="${CERTK_EXT_BUILD:-${CERTK_WORK_ROOT}/build/certk_ext}"
export VENV="${VENV:-${CERTK_WORK_ROOT}/venvs/certk}"
export CUDA_HOME="$(cat "${CERTK_EXT_BUILD}/cuda_home" 2>/dev/null || echo "${CUDA_HOME:-/usr/local/cuda}")"
export PATH="${CUDA_HOME}/bin:${VENV}/bin:${CERTK_EXT_BUILD}/tools:${PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0a}"
export TMPDIR="${TMPDIR:-${CERTK_WORK_ROOT}/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CERTK_WORK_ROOT}/.cache}"
export UV_CACHE_DIR="${XDG_CACHE_HOME}/uv"
export UV_PYTHON_INSTALL_DIR="${CERTK_EXT_BUILD}/python"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export DG_JIT_CACHE_DIR="${XDG_CACHE_HOME}/deep_gemm"
export PYTHONPYCACHEPREFIX="${XDG_CACHE_HOME}/pycache"
export PYTHONPATH="${CERTK_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
