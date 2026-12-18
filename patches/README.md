# Patches

`deepgemm_sm90_fmul2.patch` lets DeepGEMM compile for Hopper. In `deep_gemm/include/deep_gemm/common/math.cuh`,
`fast_exp_ftz` calls `__fmul2_rn`, which CUDA provides only for compute capability 10.0 and newer, so kernels that
include this header fail to compile for sm_90a. The patch keeps `__fmul2_rn` on sm_100 and newer and uses two scalar
`__fmul_rn` calls on older GPUs. Apply it in the directory that contains the `deep_gemm` package (a DeepGEMM source
tree or the installed `site-packages`):

```bash
patch -p1 < /path/to/certk_release/patches/deepgemm_sm90_fmul2.patch
```

The patch modifies DeepGEMM (https://github.com/deepseek-ai/DeepGEMM), which is licensed under the MIT License.
