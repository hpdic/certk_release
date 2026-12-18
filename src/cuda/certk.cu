/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Dongfang Zhao <dzhao@cs.washington.edu>
 * SPDX-License-Identifier: Apache-2.0
 */

// Exact causal top-k of an inner-product indexer without writing the full score rows.
//
// Pass 1 scores tiles of (query, key) pairs on tensor cores and keeps only the maximum of every group of
// G consecutive keys. The k-th largest group maximum of a row is a certified lower bound tau on the row's
// k-th largest score, since k distinct groups each hold a key at least that large. Pass 2 rescores with
// the same code, so that every score is bitwise identical, and writes only keys with score >= tau.
// A block-wide radix select over the candidates finishes the exact top-k.
//
// Both passes run the same sweep: every warp keeps 16 MT query rows as mma.sync A fragments in registers,
// key tiles stream through shared memory with cp.async double buffering, and the epilogue works on the
// accumulator registers (an m16n8 accumulator holds exactly one group of G = 8 keys per row).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int D = 128;          // indexer key width
#ifndef CERTK_G
#define CERTK_G 8
#endif
constexpr int G = CERTK_G;      // keys per group in pass 1 (default 8 = one n8 accumulator tile)
#ifndef CERTK_CAND_MINB
#define CERTK_CAND_MINB 1  // minimum resident blocks per SM for the candidate pass
#endif
#ifndef CERTK_EXP
#define CERTK_EXP 0  // timing experiment: 1 = no candidate stores
#endif
#ifndef CERTK_MT
#define CERTK_MT 1
#endif
#ifdef CERTK_WGMMA
constexpr bool WG = true;       // FP8 scoring by Hopper warpgroup MMA (wgmma m64n128k32, A in registers)
#else
constexpr bool WG = false;
#endif
constexpr int MT = WG ? 1 : CERTK_MT;  // m16 tiles per warp: every B fragment from shared memory feeds MT mma
constexpr int WARPS = 8 / MT;
constexpr int RW = 16 * MT;     // query rows per warp
constexpr int BQ = WARPS * RW;  // query rows per block
constexpr int BN = WG ? 128 : 64;  // keys per tile
constexpr int NJ = BN / 8;      // n8 accumulator tiles per key tile
// Rows are addressed in bytes so that bf16 (m16n8k16) and fp8 e4m3 (m16n8k32) share one code path: one mma
// consumes 32 bytes of a row in both cases, with identical fragment byte layouts.
template <bool F8> constexpr int ROWB = F8 ? D : 2 * D;   // bytes per query or key row
template <bool F8> constexpr int LDB = ROWB<F8> + 16;     // padded row in shared memory: conflict-free ldmatrix
template <bool F8> constexpr bool USE_WG = F8 && WG;
// wgmma reads unpadded 128-byte key rows in the 128-byte swizzle layout, with tiles aligned to 1024 bytes
template <bool F8> constexpr size_t SMEM = USE_WG<F8> ? 2ull * BN * ROWB<F8> + 1024 : 2ull * BN * LDB<F8>;

template <bool F8>
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    if constexpr (F8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* p) {
    unsigned s = __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}


// D[64 x 128] (+)= A[64 x 32] B[32 x 128] over one warpgroup; A from registers (the mma.sync m16n8k32 layout per
// warp), B from a shared-memory descriptor. d holds the accumulators in the m16n8 layout of 16 n8 tiles.
__device__ __forceinline__ void wgmma_fp8(float* d, const uint32_t* a, uint64_t desc, int accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
#endif
}

__device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

// Descriptor of a K-major tile of 128-byte rows in the 128-byte swizzle layout: 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t sw128_desc(const void* p) {
    uint64_t a = __cvta_generic_to_shared(p);
    return ((a & 0x3ffff) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

template <bool F8>
__device__ __forceinline__ void load_tile_async(char* dst, const char* K, int n0, int N) {
    // BN key rows into shared memory; rows past N are zero-filled
    constexpr int C = ROWB<F8> / 16;
    for (int i = threadIdx.x; i < BN * C; i += blockDim.x) {
        int r = i / C, c = (i % C) * 16, n = n0 + r;
        const char* src = K + (size_t)min(n, N - 1) * ROWB<F8> + c;
        // padded rows for ldmatrix; for wgmma, 16-byte chunk q of row r lands at chunk q ^ (r % 8)
        int off = USE_WG<F8> ? r * ROWB<F8> + ((c >> 4) ^ (r & 7)) * 16 : r * LDB<F8> + c;
        unsigned s = __cvta_generic_to_shared(dst + off);
        int bytes = n < N ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(bytes));
    }
    asm volatile("cp.async.commit_group;\n");
}

// Query row of accumulator entry (m, h) of this thread: rows rw + 16 m + g + 8 h, g = lane / 4.
__device__ __forceinline__ int acc_row(int m, int h) {
    return blockIdx.x * BQ + (threadIdx.x / 32) * RW + m * 16 + (threadIdx.x % 32) / 4 + h * 8;
}

// Runs epi(n0, c) for every key tile n0 that some row of the warp can see, where c[m][j][2 h + e] is the
// score of row acc_row(m, h) for key n0 + 8 j + 2 t + e, t = lane % 4, multiplied by the key scale ks
// when ks is given (the per-token scale of an FP8 key cache, positive). With R > 1 every query row holds R
// vectors (U [Q, R, D]): if W == nullptr, the score is the convex maximum of their R inner products; if W != nullptr
// (W [Q, R] fp32), the score is the signed-ReLU envelope sum_v W[r, v] * ReLU(q[r, v] . k[n]).
template <bool F8, int R, class Epi>
__device__ __forceinline__ void sweep(const char* U, const char* K, const float* ks, const float* W, int Q, int N,
                                      int t0, Epi&& epi) {
    extern __shared__ __align__(16) char smem_raw[];
    char* smem = USE_WG<F8> ? reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023))
                            : smem_raw;
    constexpr int TILE = USE_WG<F8> ? BN * ROWB<F8> : BN * LDB<F8>;  // bytes per key tile in shared memory
    constexpr int KS = ROWB<F8> / 32;  // mma steps along a row
    int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int q0 = blockIdx.x * BQ, rw = q0 + w * RW;
    constexpr int REG_R = R <= 4 ? R : (USE_WG<F8> ? 4 : 1);
    uint32_t a[REG_R][MT][KS][4];
    auto fetch_a = [&](int v, uint32_t (&av)[MT][KS][4]) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int kk = 0; kk < KS; ++kk)
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    int r = rw + m * 16 + g + (h & 1) * 8, col = kk * 32 + t * 4 + (h >> 1) * 16;
                    av[m][kk][h] =
                        r < Q ? __ldg(reinterpret_cast<const uint32_t*>(U + ((size_t)r * R + v) * ROWB<F8> + col)) : 0u;
                }
    };
    if constexpr (R <= 4 || USE_WG<F8>) {
#pragma unroll
        for (int v = 0; v < REG_R; ++v) fetch_a(v, a[v]);
    }
    constexpr int WV_R = (R <= 4 || USE_WG<F8>) ? R : 1;
    float wv[WV_R][MT][2];
    if constexpr (R <= 4 || USE_WG<F8>) {
        if (W) {
#pragma unroll
            for (int v = 0; v < WV_R; ++v)
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        int r = acc_row(m, h);
                        wv[v][m][h] = r < Q ? W[(size_t)r * R + v] : 0.f;
                    }
        }
    }
    int last = min(N - 1, t0 + min(q0 + BQ, Q) - 1);   // largest key that any row of the block sees
    int wlast = min(N - 1, t0 + min(rw + RW, Q) - 1);  // ... that any row of the warp sees
    int rg = q0 + (w / 4) * 64;                        // first row of the warpgroup (wgmma is per warpgroup)
    if constexpr (USE_WG<F8>) wlast = min(N - 1, t0 + min(rg + 64, Q) - 1);
    int step = gridDim.y * BN;
    int n0 = blockIdx.y * BN;
    if (n0 > last) return;
    // ldmatrix.x4 address of this lane: matrix lane / 8 = (mma step offset, half), row lane % 8
    int mi = lane / 8, lrow = lane % 8, lcol = (mi >> 1) * 32 + (mi & 1) * 16;
    load_tile_async<F8>(smem, K, n0, N);
    for (int buf = 0; n0 <= last; n0 += step, buf ^= 1) {
        if (n0 + step <= last) {
            load_tile_async<F8>(smem + (buf ^ 1) * TILE, K, n0 + step, N);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        if constexpr (USE_WG<F8>) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if constexpr (USE_WG<F8>) {
            if (n0 <= wlast && rg < Q) {
                float c[MT][NJ][4];
                float* d = &c[0][0][0];
                uint64_t desc = sw128_desc(smem + buf * TILE);
                auto product = [&](float* acc, int v) {
                    uint32_t av_tmp[MT][KS][4];
                    if constexpr (R > REG_R) {
                        if (v >= REG_R) fetch_a(v, av_tmp);
                    }
                    const auto& av = (v < REG_R) ? a[v < REG_R ? v : 0] : av_tmp;
                    fence_acc(acc);
                    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
                    for (int kk = 0; kk < KS; ++kk) wgmma_fp8(acc, av[0][kk], desc + (kk * 32 >> 4), kk > 0);
                    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
                    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
                    fence_acc(acc);
                };
                product(d, 0);
                if (W) {
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        c[0][j][0] = wv[0][0][0] * fmaxf(c[0][j][0], 0.f);
                        c[0][j][1] = wv[0][0][0] * fmaxf(c[0][j][1], 0.f);
                        c[0][j][2] = wv[0][0][1] * fmaxf(c[0][j][2], 0.f);
                        c[0][j][3] = wv[0][0][1] * fmaxf(c[0][j][3], 0.f);
                    }
                    if constexpr (R > 1) {
                        float e[NJ][4];
#pragma unroll
                        for (int v = 1; v < R; ++v) {
                            product(&e[0][0], v);
#pragma unroll
                            for (int j = 0; j < NJ; ++j) {
                                c[0][j][0] = fmaf(wv[v][0][0], fmaxf(e[j][0], 0.f), c[0][j][0]);
                                c[0][j][1] = fmaf(wv[v][0][0], fmaxf(e[j][1], 0.f), c[0][j][1]);
                                c[0][j][2] = fmaf(wv[v][0][1], fmaxf(e[j][2], 0.f), c[0][j][2]);
                                c[0][j][3] = fmaf(wv[v][0][1], fmaxf(e[j][3], 0.f), c[0][j][3]);
                            }
                        }
                    }
                } else if constexpr (R > 1) {
                    float e[MT * NJ * 4];
#pragma unroll
                    for (int v = 1; v < R; ++v) {
                        product(e, v);
#pragma unroll
                        for (int i = 0; i < MT * NJ * 4; ++i) d[i] = fmaxf(d[i], e[i]);
                    }
                }
                if (ks) {
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        int n = n0 + j * 8 + t * 2;
                        float s0 = __ldg(ks + min(n, N - 1)), s1 = __ldg(ks + min(n + 1, N - 1));
                        c[0][j][0] *= s0, c[0][j][1] *= s1, c[0][j][2] *= s0, c[0][j][3] *= s1;
                    }
                }
                epi(n0, c);
            }
        } else if (n0 <= wlast && rw < Q) {
            const char* s = smem + buf * TILE;
            float c[MT][NJ][4] = {};
            if constexpr (R > 4) {
                constexpr int VBLK = 2;
                static_assert(R % VBLK == 0, "R > 4 must be even");
#pragma unroll 1
                for (int v0 = 0; v0 < R; v0 += VBLK) {
                    uint32_t av[VBLK][MT][KS][4];
#pragma unroll
                    for (int dv = 0; dv < VBLK; ++dv) fetch_a(v0 + dv, av[dv]);
                    float wv_c[VBLK][MT][2];
                    if (W) {
#pragma unroll
                        for (int dv = 0; dv < VBLK; ++dv)
#pragma unroll
                            for (int m = 0; m < MT; ++m)
#pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    int r = acc_row(m, h);
                                    wv_c[dv][m][h] = r < Q ? __ldg(W + (size_t)r * R + v0 + dv) : 0.f;
                                }
                    }
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        float e[VBLK][MT][4] = {};
#pragma unroll
                        for (int kk = 0; kk < KS; kk += 2) {
                            uint32_t b[4];
                            ldmatrix_x4(b, s + (j * 8 + lrow) * LDB<F8> + kk * 32 + lcol);
#pragma unroll
                            for (int dv = 0; dv < VBLK; ++dv)
#pragma unroll
                                for (int m = 0; m < MT; ++m) {
                                    mma<F8>(e[dv][m], av[dv][m][kk], b[0], b[1]);
                                    mma<F8>(e[dv][m], av[dv][m][kk + 1], b[2], b[3]);
                                }
                        }
                        if (W) {
#pragma unroll
                            for (int m = 0; m < MT; ++m)
#pragma unroll
                                for (int h = 0; h < 2; ++h)
#pragma unroll
                                    for (int ei = 0; ei < 2; ++ei) {
                                        float acc_s = (v0 == 0) ? 0.f : c[m][j][2 * h + ei];
#pragma unroll
                                        for (int dv = 0; dv < VBLK; ++dv)
                                            acc_s = fmaf(wv_c[dv][m][h], fmaxf(e[dv][m][2 * h + ei], 0.f), acc_s);
                                        c[m][j][2 * h + ei] = acc_s;
                                    }
                        } else {
#pragma unroll
                            for (int m = 0; m < MT; ++m)
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    float acc_m = (v0 == 0) ? e[0][m][i] : fmaxf(c[m][j][i], e[0][m][i]);
#pragma unroll
                                    for (int dv = 1; dv < VBLK; ++dv) acc_m = fmaxf(acc_m, e[dv][m][i]);
                                    c[m][j][i] = acc_m;
                                }
                        }
                    }
                }
                if (ks) {
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        int n = n0 + j * 8 + t * 2;
                        float s0 = __ldg(ks + min(n, N - 1)), s1 = __ldg(ks + min(n + 1, N - 1));
#pragma unroll
                        for (int m = 0; m < MT; ++m) c[m][j][0] *= s0, c[m][j][1] *= s1, c[m][j][2] *= s0, c[m][j][3] *= s1;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    float e[R][MT][4] = {};
#pragma unroll
                    for (int kk = 0; kk < KS; kk += 2) {
                        uint32_t b[4];
                        ldmatrix_x4(b, s + (j * 8 + lrow) * LDB<F8> + kk * 32 + lcol);
#pragma unroll
                        for (int v = 0; v < R; ++v)
#pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                mma<F8>(e[v][m], a[v][m][kk], b[0], b[1]);
                                mma<F8>(e[v][m], a[v][m][kk + 1], b[2], b[3]);
                            }
                    }
                    if (W) {
#pragma unroll
                        for (int m = 0; m < MT; ++m)
#pragma unroll
                            for (int h = 0; h < 2; ++h)
#pragma unroll
                                for (int ei = 0; ei < 2; ++ei) {
                                    float acc_s = wv[0][m][h] * fmaxf(e[0][m][2 * h + ei], 0.f);
#pragma unroll
                                    for (int v = 1; v < R; ++v)
                                        acc_s = fmaf(wv[v][m][h], fmaxf(e[v][m][2 * h + ei], 0.f), acc_s);
                                    c[m][j][2 * h + ei] = acc_s;
                                }
                    } else {
#pragma unroll
                        for (int m = 0; m < MT; ++m)
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                c[m][j][i] = e[0][m][i];
#pragma unroll
                                for (int v = 1; v < R; ++v) c[m][j][i] = fmaxf(c[m][j][i], e[v][m][i]);
                            }
                    }
                    if (ks) {
                        int n = n0 + j * 8 + t * 2;
                        float s0 = __ldg(ks + min(n, N - 1)), s1 = __ldg(ks + min(n + 1, N - 1));
#pragma unroll
                        for (int m = 0; m < MT; ++m) c[m][j][0] *= s0, c[m][j][1] *= s1, c[m][j][2] *= s0, c[m][j][3] *= s1;
                    }
                }
            }
            epi(n0, c);
        }
        __syncthreads();  // the buffer is refilled by the next iteration
    }
}

template <bool F8, int R>
__global__ void __launch_bounds__(WARPS * 32) group_max_kernel(const char* U, const char* K, const float* ks,
                                                               const float* W, float* gm, int Q, int N, int t0, int NG) {
    // NG is the row stride, padded to whole tiles: the 4 lanes of a row write its NJ group maxima as float4
    static_assert(NJ % 4 == 0, "float4 stores of NJ / 4 groups per lane");
    int t = threadIdx.x % 4;
    sweep<F8, R>(U, K, ks, W, Q, N, t0, [&](int n0, float (*c)[NJ][4]) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int r = acc_row(m, h), p = t0 + r;
                float v[NJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    int n = n0 + j * 8 + t * 2;
                    v[j] = -INFINITY;
                    if (n < N && n <= p) v[j] = c[m][j][2 * h];
                    if (n + 1 < N && n + 1 <= p) v[j] = fmaxf(v[j], c[m][j][2 * h + 1]);
                    v[j] = fmaxf(v[j], __shfl_xor_sync(0xffffffffu, v[j], 1));
                    v[j] = fmaxf(v[j], __shfl_xor_sync(0xffffffffu, v[j], 2));
                }
                if constexpr (G == 8) {
                    // every lane of the row now holds all NJ maxima; lane t stores groups t NJ/4 .. (t+1) NJ/4 - 1
                    constexpr int PER = NJ / 4;
                    if constexpr (PER == 2) {
                        float o0 = v[0], o1 = v[1];
#pragma unroll
                        for (int tt = 1; tt < 4; ++tt)
                            if (t == tt) {
                                o0 = v[tt * 2];
                                o1 = v[tt * 2 + 1];
                            }
                        if (r < Q)
                            *reinterpret_cast<float2*>(gm + (size_t)r * NG + n0 / G + t * 2) = make_float2(o0, o1);
                    } else {
#pragma unroll
                        for (int b = 0; b < PER; b += 4) {
                            float o[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                o[i] = v[b + i];
#pragma unroll
                                for (int tt = 1; tt < 4; ++tt)
                                    if (t == tt) o[i] = v[tt * PER + b + i];
                            }
                            if (r < Q)
                                *reinterpret_cast<float4*>(gm + (size_t)r * NG + n0 / G + t * PER + b) =
                                    make_float4(o[0], o[1], o[2], o[3]);
                        }
                    }
                } else if constexpr (G == 4) {
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        int n = n0 + j * 8 + t * 2;
                        float loc = -INFINITY;
                        if (n < N && n <= p) loc = c[m][j][2 * h];
                        if (n + 1 < N && n + 1 <= p) loc = fmaxf(loc, c[m][j][2 * h + 1]);
                        loc = fmaxf(loc, __shfl_xor_sync(0xffffffffu, loc, 1));
                        int g_idx = n0 / 4 + j * 2 + (t >> 1);
                        if (r < Q && (t & 1) == 0 && g_idx < NG)
                            gm[(size_t)r * NG + g_idx] = loc;
                    }
                } else {
                    static_assert(G == 4 || (G % 8 == 0 && G <= BN), "G must be 4 or a multiple of 8 up to BN");
                    constexpr int MERGE = G >= 8 ? G / 8 : 1;
                    constexpr int OUTG = NJ / MERGE;
                    for (int g_idx = t; g_idx < OUTG; g_idx += 4) {
                        float mx = -INFINITY;
#pragma unroll
                        for (int u = 0; u < MERGE; ++u) mx = fmaxf(mx, v[g_idx * MERGE + u]);
                        int out_col = n0 / G + g_idx;
                        if (r < Q && out_col < NG)
                            gm[(size_t)r * NG + out_col] = mx;
                    }
                }
            }
    });
}

// Candidates of row r found by key block y = blockIdx.y go to their own segment cand[r][y][0..seg): only one
// warp of one block writes a segment, so a register counter replaces global atomics. A segment that
// overflows keeps counting, and the selection reports its row for the exact fallback.
template <bool F8, int R>
__global__ void __launch_bounds__(WARPS * 32, CERTK_CAND_MINB) candidate_kernel(const char* U, const char* K, const float* ks,
                                                               const float* W, const float* tau, int* cnt, int2* cand,
                                                               int Q, int N, int t0, int seg) {
    int t = threadIdx.x % 4, y = blockIdx.y, ny = gridDim.y;
    float th[MT][2];
    int run[MT][2] = {};
    for (int m = 0; m < MT; ++m)
        for (int h = 0; h < 2; ++h) th[m][h] = acc_row(m, h) < Q ? tau[acc_row(m, h)] : INFINITY;
    sweep<F8, R>(U, K, ks, W, Q, N, t0, [&](int n0, float (*c)[NJ][4]) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int r = acc_row(m, h), p = t0 + r;
                unsigned keep = 0;  // bit 2 j + e
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        int n = n0 + j * 8 + t * 2 + e;
                        if (n < N && n <= p && c[m][j][2 * h + e] >= th[m][h]) keep |= 1u << (2 * j + e);
                    }
                // total and exclusive prefix over the 4 lanes that share the row
                int own = __popc(keep), x = own;
                for (int o = 1; o < 4; o <<= 1) {
                    int z = __shfl_up_sync(0xffffffffu, x, o, 4);
                    if (t >= o) x += z;
                }
                int tot = __shfl_sync(0xffffffffu, x, 3, 4);
                int base = run[m][h] + x - own;
                run[m][h] += tot;
                if (!keep) continue;  // per lane: no shuffles follow
                int2* out = cand + ((size_t)r * ny + y) * seg;
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        if (keep >> (2 * j + e) & 1u) {
                            if (CERTK_EXP == 0 && base < seg)
                                out[base] = make_int2(n0 + j * 8 + t * 2 + e, __float_as_int(c[m][j][2 * h + e]));
                            ++base;
                        }
            }
    });
    if (t == 0)
        for (int m = 0; m < MT; ++m)
            for (int h = 0; h < 2; ++h)
                if (acc_row(m, h) < Q) cnt[(size_t)acc_row(m, h) * ny + y] = run[m][h];
}

template <bool F8, int R>
__global__ void __launch_bounds__(WARPS * 32) sweep_floor_kernel(const char* U, const char* K, const float* ks,
                                                                 float* out, int Q, int N, int t0) {
    // timing floor of a sweep: scoring only, one value per thread written at the end
    float acc = 0.f;
    sweep<F8, R>(U, K, ks, nullptr, Q, N, t0, [&](int, float (*c)[NJ][4]) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < NJ; ++j) acc = fmaxf(acc, fmaxf(fmaxf(c[m][j][0], c[m][j][1]), fmaxf(c[m][j][2], c[m][j][3])));
    });
    out[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x] = acc;
}

template <bool F8, int R>
__global__ void __launch_bounds__(WARPS * 32) full_scores_kernel(const char* U, const char* K, const float* ks,
                                                                 const float* W, float* S, int Q, int N, int t0) {
    // reference: the same sweep writing every visible score; the caller fills S with -inf
    int t = threadIdx.x % 4;
    sweep<F8, R>(U, K, ks, W, Q, N, t0, [&](int n0, float (*c)[NJ][4]) {
        for (int m = 0; m < MT; ++m)
            for (int h = 0; h < 2; ++h) {
                int r = acc_row(m, h);
                for (int j = 0; j < NJ; ++j)
                    for (int e = 0; e < 2; ++e) {
                        int n = n0 + j * 8 + t * 2 + e;
                        if (n < N && r < Q && n <= t0 + r) S[(size_t)r * N + n] = c[m][j][2 * h + e];
                    }
            }
    });
}

__device__ __forceinline__ unsigned order_key(float f) {
    unsigned b = __float_as_uint(f);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

__device__ __forceinline__ float key_float(unsigned u) {
    return __uint_as_float(u & 0x80000000u ? u & 0x7fffffffu : ~u);
}

// Radix select over the order keys of the scores of a source (nseg segments of count(s) scores each) with digits of 11, 11, and 10 bits, highest first. Returns
// the order key of the k-th largest value, or, with approx, the smallest key that shares its top 22 bits,
// which is a lower bound on the k-th largest value. Every thread of the block returns the same value.
// Requires 1 <= k <= the number of scores and blockDim.x = 512; hist holds 2048 counters and word 18.
template <class Src>
__device__ unsigned block_select(const Src& a, int k, bool approx, unsigned* hist, unsigned* word) {
    const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
    unsigned prefix = 0, mask = 0;
    int lane = threadIdx.x % 32;
    for (int p = 0; p < (approx ? 2 : 3); ++p) {
        int sh = shifts[p], nb = 1 << widths[p];
        for (int i = threadIdx.x; i < nb; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int sg = 0; sg < a.nseg(); ++sg)
        for (int base = 0, n = a.count(sg); base < n; base += blockDim.x) {
            int i = base + threadIdx.x;
            unsigned u = i < n ? order_key(a.score(sg, i)) : 0u;
            bool ok = i < n && (u & mask) == prefix;
            unsigned bin = ok ? (u >> sh) & (nb - 1) : 0xffffffffu;
            unsigned peers = __match_any_sync(0xffffffffu, bin);  // aggregate equal digits within the warp
            if (ok && lane == __ffs(peers) - 1) atomicAdd(hist + bin, (unsigned)__popc(peers));
        }
        __syncthreads();
        {
            // block-wide scan from the highest digit down; the thread whose range crosses k reports it
            int per = nb / blockDim.x, hi = nb - 1 - threadIdx.x * per;
            unsigned local = 0;
            for (int b = 0; b < per; ++b) local += hist[hi - b];
            unsigned incl = local;
            for (int o = 1; o < 32; o <<= 1) {
                unsigned y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            if (lane == 31) word[2 + threadIdx.x / 32] = incl;
            __syncthreads();
            unsigned before = 0;
            for (int w = 0; w < (int)(threadIdx.x / 32); ++w) before += word[2 + w];
            incl += before;
            unsigned excl = incl - local;
            if (excl < (unsigned)k && incl >= (unsigned)k) {
                unsigned cum = excl;
                int d = hi;
                for (int b = 0; b < per; ++b, --d) {
                    if (cum + hist[d] >= (unsigned)k) break;
                    cum += hist[d];
                }
                word[0] = (unsigned)d;
                word[1] = cum;
            }
        }
        __syncthreads();
        k -= (int)word[1];
        prefix |= word[0] << sh;
        mask |= (unsigned)(nb - 1) << sh;
        __syncthreads();
    }
    return prefix;
}

struct Flat {  // one contiguous array of scores
    const float* a;
    int n;
    __device__ int nseg() const { return 1; }
    __device__ int count(int) const { return n; }
    __device__ float score(int, int i) const { return a[i]; }
    __device__ int index(int, int i) const { return i; }
};

struct Segments {  // candidate segments of one row: (key, score bits) pairs
    const int2* c;
    const int* cnt;  // clipped counts in shared memory
    int ns, seg;
    __device__ int nseg() const { return ns; }
    __device__ int count(int s) const { return cnt[s]; }
    __device__ float score(int s, int i) const { return __int_as_float(c[(size_t)s * seg + i].y); }
    __device__ int index(int s, int i) const { return c[(size_t)s * seg + i].x; }
};

// Writes the indices of the k largest scores of a (all of them, -1 padded, if there are at most k).
template <class Src>
__device__ void block_topk(const Src& a, int total, int k, int* o, unsigned* hist, unsigned* word, int* taken,
                           float* os = nullptr) {
    if (total <= k) {
        if (threadIdx.x == 0) *taken = 0;
        __syncthreads();
        for (int sg = 0; sg < a.nseg(); ++sg)
            for (int i = threadIdx.x; i < a.count(sg); i += blockDim.x) {
                int slot = atomicAdd(taken, 1);
                o[slot] = a.index(sg, i);
                if (os) os[slot] = a.score(sg, i);
            }
        __syncthreads();
        for (int i = *taken + threadIdx.x; i < k; i += blockDim.x) {
            o[i] = -1;
            if (os) os[i] = -INFINITY;
        }
        return;
    }
    unsigned th = block_select(a, k, false, hist, word);
    if (threadIdx.x == 0) *taken = 0;
    __syncthreads();
    for (int sg = 0; sg < a.nseg(); ++sg)
        for (int i = threadIdx.x; i < a.count(sg); i += blockDim.x)
            if (order_key(a.score(sg, i)) > th) {
                int slot = atomicAdd(taken, 1);
                o[slot] = a.index(sg, i);
                if (os) os[slot] = a.score(sg, i);
            }
    __syncthreads();
    for (int sg = 0; sg < a.nseg(); ++sg)
        for (int i = threadIdx.x; i < a.count(sg); i += blockDim.x)
            if (order_key(a.score(sg, i)) == th) {
                int slot = atomicAdd(taken, 1);
                if (slot < k) {
                    o[slot] = a.index(sg, i);
                    if (os) os[slot] = a.score(sg, i);
                }
            }
}

__global__ void threshold_kernel(const float* gm, float* tau, int NG, int ld, int t0, int k) {
    // only the groups that hold a visible key are written by pass 1
    __shared__ unsigned hist[2048], word[18];
    int n = min(NG, (t0 + (int)blockIdx.x) / G + 1);
    float th = -INFINITY;
    if (n >= k) th = key_float(block_select(Flat{gm + (size_t)blockIdx.x * ld, n}, k, true, hist, word));
    if (threadIdx.x == 0) tau[blockIdx.x] = th;
}

__global__ void select_kernel(const int* cnt, const int2* cand, int* out, float* out_s, int* overflow, int ny, int seg,
                              int k) {
    __shared__ unsigned hist[2048], word[18];
    __shared__ int c[64], taken, over;
    int row = blockIdx.x;
    if (threadIdx.x == 0) over = 0;
    __syncthreads();
    for (int y = threadIdx.x; y < ny; y += blockDim.x) {
        int v = cnt[(size_t)row * ny + y];
        if (v > seg) over = 1;
        c[y] = min(v, seg);
    }
    __syncthreads();
    if (over) {  // a segment lost candidates: the caller recomputes this row exactly
        if (threadIdx.x == 0) overflow[row] = 1;
        return;
    }
    int total = 0;
    for (int y = 0; y < ny; ++y) total += c[y];
    block_topk(Segments{cand + (size_t)row * ny * seg, c, ny, seg}, total, k, out + (size_t)row * k, hist, word, &taken,
               out_s + (size_t)row * k);
}

__global__ void row_select_kernel(const float* S, int* out, int N, int t0, int k) {
    // baseline selection over full score rows (the visible prefix of each row)
    __shared__ unsigned hist[2048], word[18];
    __shared__ int taken;
    int row = blockIdx.x, c = min(N, t0 + row + 1);
    block_topk(Flat{S + (size_t)row * N, c}, c, k, out + (size_t)row * k, hist, word, &taken);
}

// ---------------------------------------------------------------- decode
// One new query per sequence over a paged FP8 key cache in DeepGEMM's SM90 layout: a page holds PG tokens,
// first their PG x DK E4M3 values, then their PG float scales. Supports both R=1 linear queries U [B, DK]
// and R in {1,2,4,8} signed-ReLU queries U [B, R, DK] with signed weights W [B, R].
constexpr int PG = 64;                          // tokens per page
template <int DK> constexpr int GL = DK / 16;   // lanes per key
template <int DK> constexpr int PAGE = PG * (DK + 4);

template <int DK>
__device__ __forceinline__ unsigned group_mask() {
    return ((1u << GL<DK>) - 1) << (threadIdx.x % 32 & ~(GL<DK> - 1));
}

template <int DK>
__device__ __forceinline__ uint4 key_bytes(const uint8_t* cache, const int* table, int n, float* scale) {
    int page = table[n / PG], off = n % PG;
    const uint8_t* base = cache + (size_t)page * PAGE<DK>;
    *scale = reinterpret_cast<const float*>(base + PG * DK)[off];
    return *reinterpret_cast<const uint4*>(base + off * DK + (threadIdx.x % GL<DK>) * 16);
}

__device__ __forceinline__ void unpack_key_fp8_16(uint4 v, float (&fk)[16]) {
    const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3)));
        fk[2 * i] = f.x;
        fk[2 * i + 1] = f.y;
    }
}

template <int DK>
__device__ __forceinline__ float key_dot_unpacked(const float (&fk)[16], const float* uq, unsigned m) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc = fmaf(uq[i], fk[i], acc);
#pragma unroll
    for (int o = GL<DK> / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(m, acc, o);
    return acc;
}

template <int DK, int R, bool RELU>
__device__ __forceinline__ float key_score_multi(uint4 v, float scale, const float (&uq)[R][16], const float (&wq)[R]) {
    float fk[16];
    unpack_key_fp8_16(v, fk);
    unsigned m = group_mask<DK>();
    if constexpr (!RELU) {
        return key_dot_unpacked<DK>(fk, uq[0], m) * scale;
    } else {
        float tot = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float d = key_dot_unpacked<DK>(fk, uq[r], m) * scale;
            tot = fmaf(wq[r], fmaxf(d, 0.f), tot);
        }
        return tot;
    }
}

template <int DK, int R, bool RELU>
__device__ __forceinline__ float key_score(const uint8_t* cache, const int* table, int n,
                                           const float (&uq)[R][16], const float (&wq)[R]) {
    float scale;
    uint4 v = key_bytes<DK>(cache, table, n, &scale);
    return key_score_multi<DK, R, RELU>(v, scale, uq, wq);
}

template <int DK, int R, bool RELU>
__device__ __forceinline__ void load_group_query(const float* U, const float* W, int b,
                                                 float (&uq)[R][16], float (&wq)[R]) {
    int off = (threadIdx.x % GL<DK>) * 16;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float* u = U + ((size_t)b * R + r) * DK + off;
#pragma unroll
        for (int i = 0; i < 16; ++i) uq[r][i] = u[i];
        wq[r] = (RELU && W) ? W[(size_t)b * R + r] : 1.f;
    }
}

template <int DK, int R, bool RELU>
__device__ __forceinline__ float key_score_smem_q(uint4 v, float scale, const float* s_u, const float* s_w) {
    float fk[16];
    unpack_key_fp8_16(v, fk);
    unsigned m = group_mask<DK>();
    int off = (threadIdx.x % GL<DK>) * 16;
    if constexpr (!RELU) {
        return key_dot_unpacked<DK>(fk, s_u + off, m) * scale;
    } else {
        float tot = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float d = key_dot_unpacked<DK>(fk, s_u + r * DK + off, m) * scale;
            tot = fmaf(s_w[r], fmaxf(d, 0.f), tot);
        }
        return tot;
    }
}

// Fused SMEM-bitmap pool deduplication + UNR=4 unique-key scoring + SMEM radix-select tau in 1 CTA/sequence
template <int DK, int R, bool RELU>
__global__ void __launch_bounds__(512)
decode_pool_tau_smem_kernel(const float* U, const float* W, const uint8_t* cache, const int* table, int table_ld,
                            const int* lens, const int* pool, int P, int k, int words, int words_pad,
                            float* tau, int* cnt, int* overflow) {
    extern __shared__ unsigned smem_u[];
    __shared__ int s_nuniq;
    __shared__ float s_u[R * DK], s_w[R];
    unsigned* s_seen = smem_u;
    int* s_uniq = reinterpret_cast<int*>(smem_u + words_pad);
    float* s_scores = reinterpret_cast<float*>(s_uniq);

    int b = blockIdx.x;
    for (int w = threadIdx.x; w < words; w += 512) s_seen[w] = 0u;
    for (int i = threadIdx.x; i < R * DK; i += 512) s_u[i] = U[(size_t)b * R * DK + i];
    if (threadIdx.x < R) s_w[threadIdx.x] = (RELU && W) ? W[(size_t)b * R + threadIdx.x] : 1.f;
    if (threadIdx.x == 0) {
        s_nuniq = 0;
        cnt[b] = 0;
        overflow[b] = 0;
    }
    __syncthreads();

    int len = lens[b];
    for (int i = threadIdx.x; i < P; i += 512) {
        int n = pool[(size_t)b * P + i];
        if (n >= 0 && n < len) {
            unsigned mask = 1u << (n & 31);
            if (!(atomicOr(s_seen + (n >> 5), mask) & mask)) {
                int slot = atomicAdd(&s_nuniq, 1);
                s_uniq[slot] = n;
            }
        }
    }
    __syncthreads();

    int M = s_nuniq;
    if (M < k) {
        if (threadIdx.x == 0) tau[b] = -INFINITY;
        return;
    }

    int groups = 512 / GL<DK>, grp = threadIdx.x / GL<DK>;
    bool lead = (threadIdx.x % GL<DK>) == 0;
    constexpr int RQ = (R <= 4) ? R : 1;
    float uq_reg[RQ][16], wq_reg[RQ];
    if constexpr (R <= 4) {
        int off = (threadIdx.x % GL<DK>) * 16;
#pragma unroll
        for (int r = 0; r < RQ; ++r) {
#pragma unroll
            for (int i = 0; i < 16; ++i) uq_reg[r][i] = s_u[r * DK + off + i];
            wq_reg[r] = s_w[r];
        }
    }
    const int* tb = table + (size_t)b * table_ld;
    for (int m0 = grp; m0 < M; m0 += groups * 4) {
        int idx[4];
        uint4 v[4];
        float sc_k[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int m = m0 + j * groups;
            idx[j] = m < M ? s_uniq[m] : 0;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (m0 + j * groups < M) v[j] = key_bytes<DK>(cache, tb, idx[j], &sc_k[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int m = m0 + j * groups;
            if (m < M) {
                float s = (R <= 4) ? key_score_multi<DK, RQ, RELU>(v[j], sc_k[j], uq_reg, wq_reg)
                                   : key_score_smem_q<DK, R, RELU>(v[j], sc_k[j], s_u, s_w);
                if (lead) s_scores[m] = s;
            }
        }
    }
    __syncthreads();

    unsigned u = block_select(Flat{s_scores, M}, k, true, smem_u, smem_u + 2048);
    if (threadIdx.x == 0) tau[b] = key_float(u);
}

// Global-bitmap fallback for ultra-long sequences (L > 262,144)
template <int DK, int R, bool RELU>
__global__ void decode_pool_kernel(const float* U, const float* W, const uint8_t* cache, const int* table, int table_ld,
                                   const int* lens, const int* pool, int P, unsigned* seen, int words, float* ps) {
    int b = blockIdx.y, groups = blockDim.x / GL<DK>, g = blockIdx.x * groups + threadIdx.x / GL<DK>;
    bool lead = threadIdx.x % GL<DK> == 0;
    float uq[R][16], wq[R];
    load_group_query<DK, R, RELU>(U, W, b, uq, wq);
    for (int i = g; i < P; i += gridDim.x * groups) {
        int n = pool[(size_t)b * P + i];
        bool fresh = false;
        if (n >= 0 && n < lens[b] && lead)
            fresh = !(atomicOr(seen + (size_t)b * words + n / 32, 1u << (n % 32)) >> (n % 32) & 1u);
        fresh = __shfl_sync(group_mask<DK>(), fresh, (threadIdx.x % 32) & ~(GL<DK> - 1));
        float sc = fresh ? key_score<DK, R, RELU>(cache, table + (size_t)b * table_ld, n, uq, wq) : -INFINITY;
        if (lead) ps[(size_t)b * P + i] = sc;
    }
}

__global__ void decode_tau_kernel(const float* ps, int P, int k, float* tau) {
    __shared__ unsigned hist[2048], word[18];
    unsigned u = block_select(Flat{ps + (size_t)blockIdx.x * P, P}, k, true, hist, word);
    if (threadIdx.x == 0) tau[blockIdx.x] = key_float(u);
}

constexpr int UNR = 4;
template <int DK, int R, bool RELU>
__global__ void __launch_bounds__(256)
decode_scan_kernel(const float* U, const float* W, const uint8_t* cache, const int* table,
                   int table_ld, const int* lens, const float* tau, int* cnt,
                   int2* cand, int cap) {
    __shared__ float s_u[(R > 4 ? R * DK : 1)], s_w[(R > 4 ? R : 1)];
    int b = blockIdx.y, groups = blockDim.x / GL<DK>, len = lens[b];
    bool lead = threadIdx.x % GL<DK> == 0;
    constexpr int RQ = (R <= 4) ? R : 1;
    float uq[RQ][16], wq[RQ];
    if constexpr (R <= 4) {
        load_group_query<DK, RQ, RELU>(U, W, b, uq, wq);
    } else {
        for (int i = threadIdx.x; i < R * DK; i += 256) s_u[i] = U[(size_t)b * R * DK + i];
        if (threadIdx.x < R) s_w[threadIdx.x] = (RELU && W) ? W[(size_t)b * R + threadIdx.x] : 1.f;
        __syncthreads();
    }
    float th = tau[b];
    const int* tb = table + (size_t)b * table_ld;
    int per = ((len + gridDim.x - 1) / gridDim.x + PG - 1) / PG * PG;
    int lo = min(len, blockIdx.x * per), hi = min(len, lo + per);
    for (int n0 = lo + threadIdx.x / GL<DK>; n0 < hi; n0 += groups * UNR) {
        uint4 v[UNR];
        float sc[UNR];
#pragma unroll
        for (int j = 0; j < UNR; ++j) v[j] = key_bytes<DK>(cache, tb, min(n0 + j * groups, hi - 1), &sc[j]);
#pragma unroll
        for (int j = 0; j < UNR; ++j) {
            int n = n0 + j * groups;
            float s;
            if constexpr (R <= 4) s = key_score_multi<DK, RQ, RELU>(v[j], sc[j], uq, wq);
            else s = key_score_smem_q<DK, R, RELU>(v[j], sc[j], s_u, s_w);
            if (n < hi && lead && s >= th) {
                int slot = atomicAdd(cnt + b, 1);
                if (slot < cap) cand[(size_t)b * cap + slot] = make_int2(n, __float_as_int(s));
            }
        }
    }
}

__global__ void decode_select_kernel(const int* cnt, const int2* cand, int cap, int k, int* out, int* overflow) {
    __shared__ unsigned hist[2048], word[18];
    __shared__ int c[1], taken;
    int b = blockIdx.x, v = cnt[b];
    if (v > cap) {
        if (threadIdx.x == 0) overflow[b] = 1;
        return;
    }
    if (threadIdx.x == 0) c[0] = v;
    __syncthreads();
    block_topk(Segments{cand + (size_t)b * cap, c, 1, cap}, v, k, out + (size_t)b * k, hist, word, &taken);
}

template <int DK, int R, bool RELU>
__global__ void decode_full_kernel(const float* U, const float* W, const uint8_t* cache, const int* table, int table_ld,
                                   const int* lens, float* S, int ld) {
    int b = blockIdx.y, groups = blockDim.x / GL<DK>;
    float uq[R][16], wq[R];
    load_group_query<DK, R, RELU>(U, W, b, uq, wq);
    for (int n = blockIdx.x * groups + threadIdx.x / GL<DK>; n < ld; n += gridDim.x * groups) {
        float sc = n < lens[b] ? key_score<DK, R, RELU>(cache, table + (size_t)b * table_ld, n, uq, wq) : -INFINITY;
        if (threadIdx.x % GL<DK> == 0) S[(size_t)b * ld + n] = sc;
    }
}

__global__ void row_select_lens_kernel(const float* S, const int* lens, int ld, int* out, int k) {
    __shared__ unsigned hist[2048], word[18];
    __shared__ int taken;
    int row = blockIdx.x, c = min(lens[row], ld);
    block_topk(Flat{S + (size_t)row * ld, c}, c, k, out + (size_t)row * k, hist, word, &taken);
}


// ---------------------------------------------------------------- zero-retraining prefix-pruned decode
// Orthogonal PCA rotation Q_pca splits each 128D FP8 key into a 64B high-energy prefix and a 64B tail suffix:
//   cache_pre: [pages, PG * 72] uint8 -> PG x 64B FP8 prefix + PG x float2(scale, certified_eta)
//   cache_suf: [pages, PG * 64] uint8 -> PG x 64B FP8 suffix, fetched ONLY when Cauchy-Schwarz UB >= tau_b!
constexpr int PRE_DP = 64;
constexpr int PRE_GL = PRE_DP / 16;   // 4 lanes per 64B key group
constexpr int PAGE_PRE = PG * (PRE_DP + 8);
constexpr int PAGE_SUF = PG * PRE_DP;

__device__ __forceinline__ void unpack_fp8_16(uint4 v, float (&f)[16]) {
    const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 d = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3)));
        f[2 * i] = d.x;
        f[2 * i + 1] = d.y;
    }
}

__device__ __forceinline__ float dot16_group4(const float (&f)[16], const float (&q)[16], unsigned gmask) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc = fmaf(q[i], f[i], acc);
    acc += __shfl_xor_sync(gmask, acc, 2);
    acc += __shfl_xor_sync(gmask, acc, 1);
    return acc;
}

__device__ __forceinline__ uint4 prefix_bytes(const uint8_t* cache_pre, const int* table, int n, float2* meta) {
    int page = table[n / PG], off = n % PG;
    const uint8_t* base = cache_pre + (size_t)page * PAGE_PRE;
    *meta = reinterpret_cast<const float2*>(base + PG * PRE_DP)[off];
    return *reinterpret_cast<const uint4*>(base + off * PRE_DP + (threadIdx.x % PRE_GL) * 16);
}

__device__ __forceinline__ uint4 suffix_bytes(const uint8_t* cache_suf, const int* table, int n) {
    int page = table[n / PG], off = n % PG;
    const uint8_t* base = cache_suf + (size_t)page * PAGE_SUF;
    return *reinterpret_cast<const uint4*>(base + off * PRE_DP + (threadIdx.x % PRE_GL) * 16);
}

template <int R, bool RELU>
__device__ __forceinline__ float prefix_full_score_of(const uint8_t* cache_pre, const uint8_t* cache_suf,
                                                      const int* tb, int n,
                                                      const float (&qp)[R][16], const float (&qs)[R][16],
                                                      const float (&wq)[R], unsigned gmask) {
    float2 meta;
    uint4 vp = prefix_bytes(cache_pre, tb, n, &meta);
    uint4 vs = suffix_bytes(cache_suf, tb, n);
    float fp[16], fs[16];
    unpack_fp8_16(vp, fp);
    unpack_fp8_16(vs, fs);
    if constexpr (!RELU) {
        return (dot16_group4(fp, qp[0], gmask) + dot16_group4(fs, qs[0], gmask)) * meta.x;
    } else {
        float tot = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float d = (dot16_group4(fp, qp[r], gmask) + dot16_group4(fs, qs[r], gmask)) * meta.x;
            tot = fmaf(wq[r], fmaxf(d, 0.f), tot);
        }
        return tot;
    }
}

template <int R, bool RELU>
__device__ __forceinline__ void load_prefix_query(const float* U, const float* W, int b,
                                                  float (&qp)[R][16], float (&qs)[R][16],
                                                  float (&wq)[R], float (&nu)[R], unsigned gmask) {
    int lane_off = (threadIdx.x % PRE_GL) * 16;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float* base = U + ((size_t)b * R + r) * 128;
        float ns = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qp[r][i] = base[lane_off + i];
            float sv = base[64 + lane_off + i];
            qs[r][i] = sv;
            ns = fmaf(sv, sv, ns);
        }
        ns += __shfl_xor_sync(gmask, ns, 2);
        ns += __shfl_xor_sync(gmask, ns, 1);
        nu[r] = sqrtf(ns);
        wq[r] = (RELU && W) ? W[(size_t)b * R + r] : 1.f;
    }
}

__device__ __forceinline__ float dot16_ptr_group4(const float (&f)[16], const float* q, unsigned gmask) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc = fmaf(q[i], f[i], acc);
    acc += __shfl_xor_sync(gmask, acc, 2);
    acc += __shfl_xor_sync(gmask, acc, 1);
    return acc;
}

template <int R, bool RELU>
__global__ void __launch_bounds__(512)
decode_prefix_pool_tau_smem_kernel(const float* U, const float* W,
                                   const uint8_t* cache_pre, const uint8_t* cache_suf,
                                   const int* table, int table_ld, const int* lens,
                                   const int* pool, int P, int k, int words, int words_pad,
                                   float* tau, int* cnt, int* overflow, int* suf_evals) {
    extern __shared__ unsigned smem_u[];
    __shared__ int s_nuniq;
    __shared__ float s_u[R * 128], s_w[R];
    unsigned* s_seen = smem_u;
    int* s_uniq = reinterpret_cast<int*>(smem_u + words_pad);
    float* s_scores = reinterpret_cast<float*>(s_uniq);

    int b = blockIdx.x;
    for (int w = threadIdx.x; w < words; w += 512) s_seen[w] = 0u;
    for (int i = threadIdx.x; i < R * 128; i += 512) s_u[i] = U[(size_t)b * R * 128 + i];
    if (threadIdx.x < R) s_w[threadIdx.x] = (RELU && W) ? W[(size_t)b * R + threadIdx.x] : 1.f;
    if (threadIdx.x == 0) {
        s_nuniq = 0;
        cnt[b] = 0;
        overflow[b] = 0;
        suf_evals[b] = 0;
    }
    __syncthreads();

    int len = lens[b];
    for (int i = threadIdx.x; i < P; i += 512) {
        int n = pool[(size_t)b * P + i];
        if (n >= 0 && n < len) {
            unsigned mask = 1u << (n & 31);
            if (!(atomicOr(s_seen + (n >> 5), mask) & mask)) {
                int slot = atomicAdd(&s_nuniq, 1);
                s_uniq[slot] = n;
            }
        }
    }
    __syncthreads();

    int M = s_nuniq;
    if (M < k) {
        if (threadIdx.x == 0) tau[b] = -INFINITY;
        return;
    }

    int groups = 512 / PRE_GL, grp = threadIdx.x / PRE_GL;
    int lane_off = (threadIdx.x % PRE_GL) * 16;
    bool lead = (threadIdx.x % PRE_GL) == 0;
    unsigned gmask = group_mask<PRE_DP>();
    const int* tb = table + (size_t)b * table_ld;

    for (int m0 = grp; m0 < M; m0 += groups * 4) {
        int idx[4];
        uint4 vp[4], vs[4];
        float2 meta[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int m = m0 + j * groups;
            idx[j] = m < M ? s_uniq[m] : 0;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (m0 + j * groups < M) {
                vp[j] = prefix_bytes(cache_pre, tb, idx[j], &meta[j]);
                vs[j] = suffix_bytes(cache_suf, tb, idx[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int m = m0 + j * groups;
            if (m < M) {
                float fp[16], fs[16];
                unpack_fp8_16(vp[j], fp);
                unpack_fp8_16(vs[j], fs);
                float s;
                if constexpr (!RELU) {
                    s = (dot16_ptr_group4(fp, s_u + lane_off, gmask) +
                         dot16_ptr_group4(fs, s_u + 64 + lane_off, gmask)) * meta[j].x;
                } else {
                    s = 0.f;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float d = (dot16_ptr_group4(fp, s_u + r * 128 + lane_off, gmask) +
                                   dot16_ptr_group4(fs, s_u + r * 128 + 64 + lane_off, gmask)) * meta[j].x;
                        s = fmaf(s_w[r], fmaxf(d, 0.f), s);
                    }
                }
                if (lead) s_scores[m] = s;
            }
        }
    }
    __syncthreads();

    unsigned u = block_select(Flat{s_scores, M}, k, true, smem_u, smem_u + 2048);
    if (threadIdx.x == 0) tau[b] = key_float(u);
}

template <int R, bool RELU>
__global__ void decode_prefix_pool_kernel(const float* U, const float* W,
                                          const uint8_t* cache_pre, const uint8_t* cache_suf,
                                          const int* table, int table_ld, const int* lens,
                                          const int* pool, int P, unsigned* seen, int words, float* ps) {
    int b = blockIdx.y, groups = blockDim.x / PRE_GL, g = blockIdx.x * groups + threadIdx.x / PRE_GL;
    bool lead = (threadIdx.x % PRE_GL) == 0;
    unsigned gmask = group_mask<PRE_DP>();
    float qp[R][16], qs[R][16], wq[R], nu[R];
    load_prefix_query<R, RELU>(U, W, b, qp, qs, wq, nu, gmask);
    const int* tb = table + (size_t)b * table_ld;
    for (int i = g; i < P; i += gridDim.x * groups) {
        int n = pool[(size_t)b * P + i];
        bool fresh = false;
        if (n >= 0 && n < lens[b] && lead)
            fresh = !(atomicOr(seen + (size_t)b * words + n / 32, 1u << (n % 32)) >> (n % 32) & 1u);
        fresh = __shfl_sync(gmask, fresh, (threadIdx.x % 32) & ~(PRE_GL - 1));
        float sc = fresh ? prefix_full_score_of<R, RELU>(cache_pre, cache_suf, tb, n, qp, qs, wq, gmask) : -INFINITY;
        if (lead) ps[(size_t)b * P + i] = sc;
    }
}

template <int R, bool RELU>
__global__ void __launch_bounds__(256)
decode_prefix_scan_kernel(const float* U, const float* W,
                          const uint8_t* cache_pre, const uint8_t* cache_suf,
                          const int* table, int table_ld, const int* lens, const float* tau,
                          int* cnt, int2* cand, int cap, int* suf_evals) {
    constexpr int PUNR = 4;
    __shared__ float s_u[R * 128], s_w[R], s_nu[R];
    int b = blockIdx.y, groups = blockDim.x / PRE_GL, len = lens[b];
    int lane_off = (threadIdx.x % PRE_GL) * 16;
    bool lead = (threadIdx.x % PRE_GL) == 0;
    unsigned gmask = group_mask<PRE_DP>();
    for (int i = threadIdx.x; i < R * 128; i += 256) s_u[i] = U[(size_t)b * R * 128 + i];
    if (threadIdx.x < R) s_w[threadIdx.x] = (RELU && W) ? W[(size_t)b * R + threadIdx.x] : 1.f;
    __syncthreads();
    if (threadIdx.x < R * PRE_GL) {
        int r = threadIdx.x / PRE_GL;
        float ns = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float sv = s_u[r * 128 + 64 + lane_off + i];
            ns = fmaf(sv, sv, ns);
        }
        ns += __shfl_xor_sync(gmask, ns, 2);
        ns += __shfl_xor_sync(gmask, ns, 1);
        if (lead) s_nu[r] = sqrtf(ns);
    }
    __syncthreads();
    float th = tau[b];
    const int* tb = table + (size_t)b * table_ld;
    int per = ((len + gridDim.x - 1) / gridDim.x + PG - 1) / PG * PG;
    int lo = min(len, blockIdx.x * per), hi = min(len, lo + per);
    int local_suf = 0;

    for (int n0 = lo + threadIdx.x / PRE_GL; n0 < hi; n0 += groups * PUNR) {
        uint4 vp[PUNR];
        float2 meta[PUNR];
#pragma unroll
        for (int j = 0; j < PUNR; ++j)
            vp[j] = prefix_bytes(cache_pre, tb, min(n0 + j * groups, hi - 1), &meta[j]);

        bool need[PUNR];
        float x[PUNR][R];
#pragma unroll
        for (int j = 0; j < PUNR; ++j) {
            int n = n0 + j * groups;
            need[j] = false;
            if (n < hi) {
                float fp[16];
                unpack_fp8_16(vp[j], fp);
                float scale = meta[j].x, eta = meta[j].y;
#pragma unroll
                for (int r = 0; r < R; ++r)
                    x[j][r] = dot16_ptr_group4(fp, s_u + r * 128 + lane_off, gmask) * scale;
                float ub;
                if constexpr (!RELU) {
                    ub = fmaf(s_nu[0], eta, x[j][0]);
                } else {
                    ub = 0.f;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float wr = s_w[r], nr = s_nu[r];
                        float barg = wr >= 0.f ? fmaf(nr, eta, x[j][r]) : fmaf(-nr, eta, x[j][r]);
                        ub = fmaf(wr, fmaxf(barg, 0.f), ub);
                    }
                }
                need[j] = (ub >= th);
            }
        }

        // Batch suffix HBM fetches in flight across PUNR steps (MLP = PUNR) before unpacking
        uint4 vs[PUNR];
#pragma unroll
        for (int j = 0; j < PUNR; ++j) {
            if (need[j]) {
                if (lead) ++local_suf;
                vs[j] = suffix_bytes(cache_suf, tb, n0 + j * groups);
            }
        }

#pragma unroll
        for (int j = 0; j < PUNR; ++j) {
            if (need[j]) {
                float fs[16];
                unpack_fp8_16(vs[j], fs);
                float scale = meta[j].x;
                float s;
                if constexpr (!RELU) {
                    s = fmaf(dot16_ptr_group4(fs, s_u + 64 + lane_off, gmask), scale, x[j][0]);
                } else {
                    s = 0.f;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float full_d = fmaf(dot16_ptr_group4(fs, s_u + r * 128 + 64 + lane_off, gmask), scale, x[j][r]);
                        s = fmaf(s_w[r], fmaxf(full_d, 0.f), s);
                    }
                }
                if (lead && s >= th) {
                    int slot = atomicAdd(cnt + b, 1);
                    if (slot < cap) cand[(size_t)b * cap + slot] = make_int2(n0 + j * groups, __float_as_int(s));
                }
            }
        }
    }
    if (lead && local_suf > 0)
        atomicAdd(suf_evals + b, local_suf);
}

template <int R, bool RELU>
__global__ void decode_prefix_full_kernel(const float* U, const float* W,
                                          const uint8_t* cache_pre, const uint8_t* cache_suf,
                                          const int* table, int table_ld, const int* lens, float* S, int ld) {
    int b = blockIdx.y, groups = blockDim.x / PRE_GL;
    unsigned gmask = group_mask<PRE_DP>();
    float qp[R][16], qs[R][16], wq[R], nu[R];
    load_prefix_query<R, RELU>(U, W, b, qp, qs, wq, nu, gmask);
    const int* tb = table + (size_t)b * table_ld;
    for (int n = blockIdx.x * groups + threadIdx.x / PRE_GL; n < ld; n += gridDim.x * groups) {
        float sc = n < lens[b] ? prefix_full_score_of<R, RELU>(cache_pre, cache_suf, tb, n, qp, qs, wq, gmask) : -INFINITY;
        if ((threadIdx.x % PRE_GL) == 0) S[(size_t)b * ld + n] = sc;
    }
}

bool check(const torch::Tensor& U, const torch::Tensor& K, const c10::optional<torch::Tensor>& ks,
           const c10::optional<torch::Tensor>& W = c10::nullopt) {
    TORCH_CHECK(U.is_cuda() && K.is_cuda() && U.is_contiguous() && K.is_contiguous());
    TORCH_CHECK(U.size(-1) == D && K.size(1) == D && U.scalar_type() == K.scalar_type());
    TORCH_CHECK(U.dim() == 2 || (U.dim() == 3 && (U.size(1) == 1 || U.size(1) == 2 || U.size(1) == 4 || U.size(1) == 8)),
                "U [Q, D] or [Q, 1|2|4|8, D]");
    bool f8 = U.scalar_type() == torch::kFloat8_e4m3fn;
    TORCH_CHECK(f8 || U.scalar_type() == torch::kBFloat16, "bf16 or fp8 e4m3 operands");
    if (ks) TORCH_CHECK(ks->is_cuda() && ks->is_contiguous() && ks->scalar_type() == torch::kFloat32 && ks->numel() == K.size(0));
    if (W) {
        int R = U.dim() == 3 ? U.size(1) : 1;
        TORCH_CHECK(W->is_cuda() && W->is_contiguous() && W->scalar_type() == torch::kFloat32 &&
                    W->dim() == 2 && W->size(0) == U.size(0) && W->size(1) == R);
    }
    return f8;
}

dim3 sweep_grid(int Q) {
    // enough blocks along the key axis to keep every SM busy
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int qb = (Q + BQ - 1) / BQ;
    return dim3(qb, std::min(64, std::max(1, (2 * sms + qb - 1) / qb)));
}

template <class Kern>
void allow_smem(Kern k, size_t bytes) {
    if (bytes >= 32 * 1024) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
}

template <bool F8, int R>
void run(const char* u, const char* kk, const float* ks, const float* w, float* gm, float* tau, int* cnt, int2* cand,
         int* out, float* out_s, int* overflow, int Q, int N, int NG, int t0, int k, int seg, dim3 grid,
         cudaStream_t stream) {
    allow_smem(group_max_kernel<F8, R>, SMEM<F8>);
    allow_smem(candidate_kernel<F8, R>, SMEM<F8>);
    int ld = (NG + 31) / 32 * 32;  // gm row stride: 128-byte aligned rows for all G
    group_max_kernel<F8, R><<<grid, WARPS * 32, SMEM<F8>, stream>>>(u, kk, ks, w, gm, Q, N, t0, ld);
    threshold_kernel<<<Q, 512, 0, stream>>>(gm, tau, NG, ld, t0, k);
    candidate_kernel<F8, R><<<grid, WARPS * 32, SMEM<F8>, stream>>>(u, kk, ks, w, tau, cnt, cand, Q, N, t0, seg);
    select_kernel<<<Q, 512, 0, stream>>>(cnt, cand, out, out_s, overflow, grid.y, seg, k);
}

}  // namespace

std::vector<torch::Tensor> certk_topk(torch::Tensor U, torch::Tensor K, c10::optional<torch::Tensor> ks, int64_t t0,
                                      int64_t k, int64_t cap, c10::optional<torch::Tensor> W = c10::nullopt) {
    bool f8 = check(U, K, ks, W);
    int Q = U.size(0), N = K.size(0), NG = (N + G - 1) / G;
    TORCH_CHECK(N >= 2 && k >= 1, "at least two keys");
    dim3 grid = sweep_grid(Q);
    TORCH_CHECK(grid.y <= 64, "at most 64 key blocks per row");
    int short_tiles = (int)((k * G + BN - 1) / BN);
    int seg = std::max((int)((2 * cap + grid.y - 1) / grid.y), (int)((short_tiles + grid.y - 1) / grid.y + 1) * BN);
    auto f = U.options().dtype(torch::kFloat32), i = U.options().dtype(torch::kInt32);
    auto gm = torch::empty({Q, (NG + 31) / 32 * 32}, f);
    auto tau = torch::empty({Q}, f);
    auto cnt = torch::empty({Q, (int64_t)grid.y}, i);
    auto cand = torch::empty({Q, (int64_t)grid.y, seg, 2}, i);
    auto out = torch::empty({Q, k}, i);
    auto out_s = torch::empty({Q, k}, f);
    auto overflow = torch::zeros({Q}, i);
    auto u = reinterpret_cast<const char*>(U.data_ptr());
    auto kk = reinterpret_cast<const char*>(K.data_ptr());
    const float* s = ks ? ks->data_ptr<float>() : nullptr;
    const float* w = W ? W->data_ptr<float>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    int R = U.dim() == 3 ? U.size(1) : 1;
    auto dispatch = [&](auto fn) {
        fn(u, kk, s, w, gm.data_ptr<float>(), tau.data_ptr<float>(), cnt.data_ptr<int>(),
           reinterpret_cast<int2*>(cand.data_ptr<int>()), out.data_ptr<int>(),
           out_s.data_ptr<float>(), overflow.data_ptr<int>(), Q, N, NG, t0, k, seg, grid, stream);
    };
    if (f8) {
        if (R == 1) dispatch(run<true, 1>);
        else if (R == 2) dispatch(run<true, 2>);
        else if (R == 4) dispatch(run<true, 4>);
        else dispatch(run<true, 8>);
    } else {
        if (R == 1) dispatch(run<false, 1>);
        else if (R == 2) dispatch(run<false, 2>);
        else if (R == 4) dispatch(run<false, 4>);
        else dispatch(run<false, 8>);
    }
    return {out, cnt.sum(1), tau, overflow, out_s};
}

torch::Tensor full_scores(torch::Tensor U, torch::Tensor K, c10::optional<torch::Tensor> ks, int64_t t0,
                          c10::optional<torch::Tensor> W = c10::nullopt) {
    bool f8 = check(U, K, ks, W);
    int Q = U.size(0), N = K.size(0);
    auto S = torch::full({Q, N}, -INFINITY, U.options().dtype(torch::kFloat32));
    auto u = reinterpret_cast<const char*>(U.data_ptr());
    auto kk = reinterpret_cast<const char*>(K.data_ptr());
    const float* s = ks ? ks->data_ptr<float>() : nullptr;
    const float* w = W ? W->data_ptr<float>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    int R = U.dim() == 3 ? U.size(1) : 1;
    auto launch = [&](auto kern, size_t smem) {
        allow_smem(kern, smem);
        kern<<<sweep_grid(Q), WARPS * 32, smem, stream>>>(u, kk, s, w, S.data_ptr<float>(), Q, N, t0);
    };
    if (f8) {
        if (R == 1) launch(full_scores_kernel<true, 1>, SMEM<true>);
        else if (R == 2) launch(full_scores_kernel<true, 2>, SMEM<true>);
        else if (R == 4) launch(full_scores_kernel<true, 4>, SMEM<true>);
        else launch(full_scores_kernel<true, 8>, SMEM<true>);
    } else {
        if (R == 1) launch(full_scores_kernel<false, 1>, SMEM<false>);
        else if (R == 2) launch(full_scores_kernel<false, 2>, SMEM<false>);
        else if (R == 4) launch(full_scores_kernel<false, 4>, SMEM<false>);
        else launch(full_scores_kernel<false, 8>, SMEM<false>);
    }
    return S;
}

// Baseline: radix-select top-k over full score rows, e.g. from full_scores or a GEMM.
torch::Tensor row_topk(torch::Tensor S, int64_t t0, int64_t k) {
    TORCH_CHECK(S.is_cuda() && S.is_contiguous() && S.scalar_type() == torch::kFloat32);
    int Q = S.size(0), N = S.size(1);
    auto out = torch::empty({Q, k}, S.options().dtype(torch::kInt32));
    row_select_kernel<<<Q, 512, 0, at::cuda::getCurrentCUDAStream()>>>(S.data_ptr<float>(), out.data_ptr<int>(), N, t0, k);
    return out;
}

torch::Tensor sweep_floor(torch::Tensor U, torch::Tensor K, c10::optional<torch::Tensor> ks, int64_t t0) {
    check(U, K, ks);
    dim3 grid = sweep_grid(U.size(0));
    auto out = torch::empty({(int64_t)grid.x * grid.y * WARPS * 32}, U.options().dtype(torch::kFloat32));
    auto u = reinterpret_cast<const char*>(U.data_ptr());
    auto kk = reinterpret_cast<const char*>(K.data_ptr());
    const float* s = ks ? ks->data_ptr<float>() : nullptr;
    allow_smem(sweep_floor_kernel<true, 1>, SMEM<true>);
    sweep_floor_kernel<true, 1><<<grid, WARPS * 32, SMEM<true>, at::cuda::getCurrentCUDAStream()>>>(
        u, kk, s, out.data_ptr<float>(), U.size(0), K.size(0), t0);
    return out;
}

struct DecodeWorkspace {
    torch::Tensor seen, ps, tau, cnt, cand, overflow, suf_evals;

    void ensure(int64_t B, int64_t words, int64_t P, int64_t cap, bool need_global_seen, const torch::TensorOptions& opts) {
        auto i32 = opts.dtype(torch::kInt32);
        auto f32 = opts.dtype(torch::kFloat32);
        if (need_global_seen && (!seen.defined() || seen.device() != opts.device() || seen.size(0) < B || seen.size(1) < words))
            seen = torch::empty({B, words}, i32);
        if (!ps.defined() || ps.device() != opts.device() || ps.size(0) < B || ps.size(1) < P)
            ps = torch::empty({B, P}, f32);
        if (!tau.defined() || tau.device() != opts.device() || tau.size(0) < B) {
            tau = torch::empty({B}, f32);
            cnt = torch::zeros({B}, i32);
            overflow = torch::zeros({B}, i32);
            suf_evals = torch::zeros({B}, i32);
        }
        if (!cand.defined() || cand.device() != opts.device() || cand.size(0) < B || cand.size(1) < cap)
            cand = torch::empty({B, cap, 2}, i32);
    }
};

static DecodeWorkspace g_dec_ws;

template <int DK, int R, bool RELU>
void decode_run(const torch::Tensor& U, const c10::optional<torch::Tensor>& W,
                const torch::Tensor& cache, const torch::Tensor& table, const torch::Tensor& lens,
                const torch::Tensor& pool, int k, int cap, int words, torch::Tensor& out) {
    int B = U.size(0), T = table.size(1), P = pool.size(1);
    bool smem_path = (words <= 8192 && P <= 24576);
    g_dec_ws.ensure(B, words, smem_path ? 1 : P, cap, !smem_path, U.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* u = U.data_ptr<float>();
    const float* w = W ? W->data_ptr<float>() : nullptr;
    const uint8_t* c = cache.data_ptr<uint8_t>();
    int* p_cnt = g_dec_ws.cnt.data_ptr<int>();
    int* p_over = g_dec_ws.overflow.data_ptr<int>();
    float* p_tau = g_dec_ws.tau.data_ptr<float>();
    int2* p_cand = reinterpret_cast<int2*>(g_dec_ws.cand.data_ptr<int>());
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    if (smem_path) {
        int words_pad = std::max(words, 2068);
        size_t smem_b = (size_t)(words_pad + P) * sizeof(unsigned);
        allow_smem(decode_pool_tau_smem_kernel<DK, R, RELU>, smem_b);
        decode_pool_tau_smem_kernel<DK, R, RELU><<<B, 512, smem_b, stream>>>(
            u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), pool.data_ptr<int>(), P, k,
            words, words_pad, p_tau, p_cnt, p_over);
    } else {
        float* p_ps = g_dec_ws.ps.data_ptr<float>();
        AT_CUDA_CHECK(cudaMemsetAsync(g_dec_ws.seen.data_ptr<int>(), 0, (size_t)B * g_dec_ws.seen.size(1) * sizeof(int), stream));
        AT_CUDA_CHECK(cudaMemsetAsync(p_cnt, 0, (size_t)B * sizeof(int), stream));
        AT_CUDA_CHECK(cudaMemsetAsync(p_over, 0, (size_t)B * sizeof(int), stream));
        decode_pool_kernel<DK, R, RELU><<<dim3(std::max(1, (P * GL<DK> + 255) / 256), B), 256, 0, stream>>>(
            u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), pool.data_ptr<int>(), P,
            reinterpret_cast<unsigned*>(g_dec_ws.seen.data_ptr<int>()), (int)g_dec_ws.seen.size(1), p_ps);
        decode_tau_kernel<<<B, 512, 0, stream>>>(p_ps, P, k, p_tau);
    }
    int chunks = std::max(1, ((B <= 16 ? 8 : 4) * sms + B - 1) / B);
    decode_scan_kernel<DK, R, RELU><<<dim3(chunks, B), 256, 0, stream>>>(
        u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), p_tau, p_cnt, p_cand, cap);
    decode_select_kernel<<<B, 512, 0, stream>>>(p_cnt, p_cand, cap, k, out.data_ptr<int>(), p_over);
}

std::vector<torch::Tensor> decode_topk(torch::Tensor U, torch::Tensor cache, torch::Tensor table, torch::Tensor lens,
                                       torch::Tensor pool, int64_t k, int64_t cap,
                                       c10::optional<torch::Tensor> W = c10::nullopt) {
    int DK = U.size(-1);
    int R = U.dim() == 3 ? U.size(1) : 1;
    bool relu = W.has_value();
    TORCH_CHECK(U.is_cuda() && U.scalar_type() == torch::kFloat32 && U.is_contiguous() && (DK == 128 || DK == 64));
    TORCH_CHECK(cache.scalar_type() == torch::kUInt8 && cache.is_contiguous() && cache.numel() % (PG * (DK + 4)) == 0);
    TORCH_CHECK(table.scalar_type() == torch::kInt32 && lens.scalar_type() == torch::kInt32 && pool.scalar_type() == torch::kInt32);
    TORCH_CHECK(table.is_contiguous() && lens.is_contiguous() && pool.is_contiguous());
    if (relu) {
        TORCH_CHECK(W->is_cuda() && W->scalar_type() == torch::kFloat32 && W->is_contiguous() &&
                    W->size(0) == U.size(0) && W->size(1) == R);
    }
    int B = U.size(0), T = table.size(1), P = pool.size(1), words = (T * PG + 31) / 32;
    TORCH_CHECK(P >= k, "the pool must hold at least k entries");
    auto out = torch::empty({B, k}, U.options().dtype(torch::kInt32));

    auto dispatch_dk = [&]<int K_DK>() {
        if (!relu) {
            TORCH_CHECK(R == 1);
            decode_run<K_DK, 1, false>(U, W, cache, table, lens, pool, k, cap, words, out);
        } else if (R == 4) {
            decode_run<K_DK, 4, true>(U, W, cache, table, lens, pool, k, cap, words, out);
        } else if (R == 8) {
            decode_run<K_DK, 8, true>(U, W, cache, table, lens, pool, k, cap, words, out);
        } else if (R == 2) {
            decode_run<K_DK, 2, true>(U, W, cache, table, lens, pool, k, cap, words, out);
        } else {
            TORCH_CHECK(R == 1);
            decode_run<K_DK, 1, true>(U, W, cache, table, lens, pool, k, cap, words, out);
        }
    };
    if (DK == 128) dispatch_dk.template operator()<128>();
    else dispatch_dk.template operator()<64>();

    return {out, g_dec_ws.cnt.slice(0, 0, B), g_dec_ws.tau.slice(0, 0, B), g_dec_ws.overflow.slice(0, 0, B)};
}

torch::Tensor decode_full_scores(torch::Tensor U, torch::Tensor cache, torch::Tensor table, torch::Tensor lens,
                                 int64_t ld, c10::optional<torch::Tensor> W = c10::nullopt) {
    int B = U.size(0), T = table.size(1), DK = U.size(-1), R = U.dim() == 3 ? U.size(1) : 1;
    bool relu = W.has_value();
    TORCH_CHECK(DK == 128 || DK == 64);
    auto S = torch::empty({B, ld}, U.options().dtype(torch::kFloat32));
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    dim3 grid(std::max(1, (4 * sms + B - 1) / B), B);
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* u = U.data_ptr<float>();
    const float* w = W ? W->data_ptr<float>() : nullptr;
    const uint8_t* c = cache.data_ptr<uint8_t>();

    auto dispatch_dk = [&]<int K_DK>() {
        if (!relu)
            decode_full_kernel<K_DK, 1, false><<<grid, 256, 0, stream>>>(u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
        else if (R == 4)
            decode_full_kernel<K_DK, 4, true><<<grid, 256, 0, stream>>>(u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
        else if (R == 8)
            decode_full_kernel<K_DK, 8, true><<<grid, 256, 0, stream>>>(u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
        else if (R == 2)
            decode_full_kernel<K_DK, 2, true><<<grid, 256, 0, stream>>>(u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
        else
            decode_full_kernel<K_DK, 1, true><<<grid, 256, 0, stream>>>(u, w, c, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
    };
    if (DK == 128) dispatch_dk.template operator()<128>();
    else dispatch_dk.template operator()<64>();
    return S;
}

template <int R, bool RELU>
void decode_prefix_run(const torch::Tensor& U, const c10::optional<torch::Tensor>& W,
                       const torch::Tensor& cache_pre, const torch::Tensor& cache_suf,
                       const torch::Tensor& table, const torch::Tensor& lens, const torch::Tensor& pool,
                       int k, int cap, int words, torch::Tensor& out) {
    int B = U.size(0), T = table.size(1), P = pool.size(1);
    bool smem_path = (words <= 8192 && P <= 24576);
    g_dec_ws.ensure(B, words, smem_path ? 1 : P, cap, !smem_path, U.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* u = U.data_ptr<float>();
    const float* w = W ? W->data_ptr<float>() : nullptr;
    const uint8_t* cp = cache_pre.data_ptr<uint8_t>();
    const uint8_t* cs = cache_suf.data_ptr<uint8_t>();
    int* p_cnt = g_dec_ws.cnt.data_ptr<int>();
    int* p_over = g_dec_ws.overflow.data_ptr<int>();
    int* p_suf = g_dec_ws.suf_evals.data_ptr<int>();
    float* p_tau = g_dec_ws.tau.data_ptr<float>();
    int2* p_cand = reinterpret_cast<int2*>(g_dec_ws.cand.data_ptr<int>());
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    if (smem_path) {
        int words_pad = std::max(words, 2068);
        size_t smem_b = (size_t)(words_pad + P) * sizeof(unsigned);
        allow_smem(decode_prefix_pool_tau_smem_kernel<R, RELU>, smem_b);
        decode_prefix_pool_tau_smem_kernel<R, RELU><<<B, 512, smem_b, stream>>>(
            u, w, cp, cs, table.data_ptr<int>(), T, lens.data_ptr<int>(), pool.data_ptr<int>(), P, k,
            words, words_pad, p_tau, p_cnt, p_over, p_suf);
    } else {
        float* p_ps = g_dec_ws.ps.data_ptr<float>();
        AT_CUDA_CHECK(cudaMemsetAsync(g_dec_ws.seen.data_ptr<int>(), 0, (size_t)B * g_dec_ws.seen.size(1) * sizeof(int), stream));
        AT_CUDA_CHECK(cudaMemsetAsync(p_cnt, 0, (size_t)B * sizeof(int), stream));
        AT_CUDA_CHECK(cudaMemsetAsync(p_over, 0, (size_t)B * sizeof(int), stream));
        AT_CUDA_CHECK(cudaMemsetAsync(p_suf, 0, (size_t)B * sizeof(int), stream));
        decode_prefix_pool_kernel<R, RELU><<<dim3(std::max(1, (P * PRE_GL + 255) / 256), B), 256, 0, stream>>>(
            u, w, cp, cs, table.data_ptr<int>(), T, lens.data_ptr<int>(), pool.data_ptr<int>(), P,
            reinterpret_cast<unsigned*>(g_dec_ws.seen.data_ptr<int>()), (int)g_dec_ws.seen.size(1), p_ps);
        decode_tau_kernel<<<B, 512, 0, stream>>>(p_ps, P, k, p_tau);
    }
    int chunks = std::max(1, ((B <= 16 ? 8 : 4) * sms + B - 1) / B);
    decode_prefix_scan_kernel<R, RELU><<<dim3(chunks, B), 256, 0, stream>>>(
        u, w, cp, cs, table.data_ptr<int>(), T, lens.data_ptr<int>(), p_tau,
        p_cnt, p_cand, cap, p_suf);
    decode_select_kernel<<<B, 512, 0, stream>>>(p_cnt, p_cand, cap, k, out.data_ptr<int>(), p_over);
}

std::vector<torch::Tensor> decode_prefix_topk(torch::Tensor U, torch::Tensor cache_pre, torch::Tensor cache_suf,
                                              torch::Tensor table, torch::Tensor lens, torch::Tensor pool,
                                              int64_t k, int64_t cap, c10::optional<torch::Tensor> W = c10::nullopt) {
    TORCH_CHECK(U.is_cuda() && U.scalar_type() == torch::kFloat32 && U.is_contiguous() && U.size(-1) == 128);
    TORCH_CHECK(cache_pre.scalar_type() == torch::kUInt8 && cache_pre.is_contiguous() && cache_pre.numel() % PAGE_PRE == 0);
    TORCH_CHECK(cache_suf.scalar_type() == torch::kUInt8 && cache_suf.is_contiguous() && cache_suf.numel() % PAGE_SUF == 0);
    int B = U.size(0), T = table.size(1), words = (T * PG + 31) / 32;
    int R = U.dim() == 3 ? U.size(1) : 1;
    bool relu = W.has_value();
    auto out = torch::empty({B, k}, U.options().dtype(torch::kInt32));
    if (!relu) {
        TORCH_CHECK(R == 1);
        decode_prefix_run<1, false>(U, W, cache_pre, cache_suf, table, lens, pool, k, cap, words, out);
    } else if (R == 4) {
        decode_prefix_run<4, true>(U, W, cache_pre, cache_suf, table, lens, pool, k, cap, words, out);
    } else if (R == 8) {
        decode_prefix_run<8, true>(U, W, cache_pre, cache_suf, table, lens, pool, k, cap, words, out);
    } else {
        TORCH_CHECK(R == 2);
        decode_prefix_run<2, true>(U, W, cache_pre, cache_suf, table, lens, pool, k, cap, words, out);
    }
    return {out, g_dec_ws.cnt.slice(0, 0, B), g_dec_ws.tau.slice(0, 0, B),
            g_dec_ws.overflow.slice(0, 0, B), g_dec_ws.suf_evals.slice(0, 0, B)};
}

torch::Tensor decode_prefix_full_scores(torch::Tensor U, torch::Tensor cache_pre, torch::Tensor cache_suf,
                                        torch::Tensor table, torch::Tensor lens, int64_t ld,
                                        c10::optional<torch::Tensor> W = c10::nullopt) {
    int B = U.size(0), T = table.size(1), R = U.dim() == 3 ? U.size(1) : 1;
    bool relu = W.has_value();
    auto S = torch::empty({B, ld}, U.options().dtype(torch::kFloat32));
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    dim3 grid(std::max(1, (4 * sms + B - 1) / B), B);
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* u = U.data_ptr<float>();
    const float* w = W ? W->data_ptr<float>() : nullptr;
    const uint8_t* cp = cache_pre.data_ptr<uint8_t>();
    const uint8_t* cs = cache_suf.data_ptr<uint8_t>();
    if (!relu)
        decode_prefix_full_kernel<1, false><<<grid, 256, 0, stream>>>(u, w, cp, cs, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
    else if (R == 4)
        decode_prefix_full_kernel<4, true><<<grid, 256, 0, stream>>>(u, w, cp, cs, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
    else if (R == 8)
        decode_prefix_full_kernel<8, true><<<grid, 256, 0, stream>>>(u, w, cp, cs, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
    else
        decode_prefix_full_kernel<2, true><<<grid, 256, 0, stream>>>(u, w, cp, cs, table.data_ptr<int>(), T, lens.data_ptr<int>(), S.data_ptr<float>(), (int)ld);
    return S;
}

torch::Tensor row_topk_lens(torch::Tensor S, torch::Tensor lens, int64_t k) {
    TORCH_CHECK(S.is_cuda() && S.is_contiguous() && S.scalar_type() == torch::kFloat32);
    auto out = torch::empty({S.size(0), k}, S.options().dtype(torch::kInt32));
    row_select_lens_kernel<<<S.size(0), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
        S.data_ptr<float>(), lens.data_ptr<int>(), S.size(1), out.data_ptr<int>(), k);
    return out;
}


torch::Tensor certk_breakdown(torch::Tensor U, torch::Tensor K, c10::optional<torch::Tensor> ks, int64_t t0,
                              int64_t k, int64_t cap, c10::optional<torch::Tensor> W = c10::nullopt, int64_t iters = 20) {
    bool f8 = check(U, K, ks, W);
    int Q = U.size(0), N = K.size(0), NG = (N + G - 1) / G;
    dim3 grid = sweep_grid(Q);
    int short_tiles = (int)((k * G + BN - 1) / BN);
    int seg = std::max((int)((2 * cap + grid.y - 1) / grid.y), (int)((short_tiles + grid.y - 1) / grid.y + 1) * BN);
    auto f = U.options().dtype(torch::kFloat32), i = U.options().dtype(torch::kInt32);
    int ld = (NG + 31) / 32 * 32;
    auto gm = torch::empty({Q, ld}, f);
    auto tau = torch::empty({Q}, f);
    auto cnt = torch::empty({Q, (int64_t)grid.y}, i);
    auto cand = torch::empty({Q, (int64_t)grid.y, seg, 2}, i);
    auto out = torch::empty({Q, k}, i);
    auto out_s = torch::empty({Q, k}, f);
    auto overflow = torch::zeros({Q}, i);
    auto u = reinterpret_cast<const char*>(U.data_ptr());
    auto kk = reinterpret_cast<const char*>(K.data_ptr());
    const float* s = ks ? ks->data_ptr<float>() : nullptr;
    const float* w = W ? W->data_ptr<float>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    int R = U.dim() == 3 ? U.size(1) : 1;

    auto timed = [&]<bool TF8, int TR>() {
        allow_smem(group_max_kernel<TF8, TR>, SMEM<TF8>);
        allow_smem(candidate_kernel<TF8, TR>, SMEM<TF8>);
        for (int w_i = 0; w_i < 4; ++w_i) {
            group_max_kernel<TF8, TR><<<grid, WARPS * 32, SMEM<TF8>, stream>>>(u, kk, s, w, gm.data_ptr<float>(), Q, N, t0, ld);
            threshold_kernel<<<Q, 512, 0, stream>>>(gm.data_ptr<float>(), tau.data_ptr<float>(), NG, ld, t0, k);
            candidate_kernel<TF8, TR><<<grid, WARPS * 32, SMEM<TF8>, stream>>>(u, kk, s, w, tau.data_ptr<float>(), cnt.data_ptr<int>(), reinterpret_cast<int2*>(cand.data_ptr<int>()), Q, N, t0, seg);
            select_kernel<<<Q, 512, 0, stream>>>(cnt.data_ptr<int>(), reinterpret_cast<int2*>(cand.data_ptr<int>()), out.data_ptr<int>(), out_s.data_ptr<float>(), overflow.data_ptr<int>(), grid.y, seg, k);
        }
        cudaStreamSynchronize(stream);
        cudaEvent_t ev[5];
        for (int e = 0; e < 5; ++e) cudaEventCreate(&ev[e]);
        double acc[4] = {0, 0, 0, 0};
        for (int it = 0; it < iters; ++it) {
            cudaEventRecord(ev[0], stream);
            group_max_kernel<TF8, TR><<<grid, WARPS * 32, SMEM<TF8>, stream>>>(u, kk, s, w, gm.data_ptr<float>(), Q, N, t0, ld);
            cudaEventRecord(ev[1], stream);
            threshold_kernel<<<Q, 512, 0, stream>>>(gm.data_ptr<float>(), tau.data_ptr<float>(), NG, ld, t0, k);
            cudaEventRecord(ev[2], stream);
            candidate_kernel<TF8, TR><<<grid, WARPS * 32, SMEM<TF8>, stream>>>(u, kk, s, w, tau.data_ptr<float>(), cnt.data_ptr<int>(), reinterpret_cast<int2*>(cand.data_ptr<int>()), Q, N, t0, seg);
            cudaEventRecord(ev[3], stream);
            select_kernel<<<Q, 512, 0, stream>>>(cnt.data_ptr<int>(), reinterpret_cast<int2*>(cand.data_ptr<int>()), out.data_ptr<int>(), out_s.data_ptr<float>(), overflow.data_ptr<int>(), grid.y, seg, k);
            cudaEventRecord(ev[4], stream);
            cudaEventSynchronize(ev[4]);
            for (int st = 0; st < 4; ++st) {
                float ms = 0.f;
                cudaEventElapsedTime(&ms, ev[st], ev[st + 1]);
                acc[st] += ms;
            }
        }
        for (int e = 0; e < 5; ++e) cudaEventDestroy(ev[e]);
        auto res = torch::empty({6}, torch::dtype(torch::kFloat64));
        for (int st = 0; st < 4; ++st) res[st] = acc[st] / (double)iters;
        res[4] = (acc[0] + acc[1] + acc[2] + acc[3]) / (double)iters;
        res[5] = cnt.sum(1).to(torch::kFloat64).mean().item<double>();
        return res;
    };
    if (f8) {
        if (R == 1) return timed.template operator()<true, 1>();
        if (R == 2) return timed.template operator()<true, 2>();
        if (R == 4) return timed.template operator()<true, 4>();
        return timed.template operator()<true, 8>();
    } else {
        if (R == 1) return timed.template operator()<false, 1>();
        if (R == 2) return timed.template operator()<false, 2>();
        if (R == 4) return timed.template operator()<false, 4>();
        return timed.template operator()<false, 8>();
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("certk_breakdown", &certk_breakdown, py::arg("U"), py::arg("K"), py::arg("ks"), py::arg("t0"), py::arg("k"), py::arg("cap"), py::arg("W") = py::none(), py::arg("iters") = 20);
    m.def("decode_topk", &decode_topk, "exact top-k of one query per sequence over a paged FP8 key cache",
          py::arg("U"), py::arg("cache"), py::arg("table"), py::arg("lens"), py::arg("pool"),
          py::arg("k"), py::arg("cap"), py::arg("W") = py::none());
    m.def("decode_full_scores", &decode_full_scores, "all decode scores (reference and baseline)",
          py::arg("U"), py::arg("cache"), py::arg("table"), py::arg("lens"), py::arg("ld"),
          py::arg("W") = py::none());
    m.def("decode_prefix_topk", &decode_prefix_topk,
          "zero-retraining orthogonal prefix Cauchy-Schwarz pruned decode top-k",
          py::arg("U"), py::arg("cache_pre"), py::arg("cache_suf"), py::arg("table"),
          py::arg("lens"), py::arg("pool"), py::arg("k"), py::arg("cap"), py::arg("W") = py::none());
    m.def("decode_prefix_full_scores", &decode_prefix_full_scores,
          "exact 128D reference scores over split prefix/suffix cache",
          py::arg("U"), py::arg("cache_pre"), py::arg("cache_suf"), py::arg("table"),
          py::arg("lens"), py::arg("ld"), py::arg("W") = py::none());
    m.def("row_topk_lens", &row_topk_lens, "radix-select top-k over the first lens[row] scores of each row");
    m.def("sweep_floor", &sweep_floor, "scoring sweep without output, for timing (fp8)");
    m.def("row_topk", &row_topk, "radix-select top-k over full score rows (baseline)");
    m.def("certk_topk", &certk_topk, "exact causal top-k of an inner-product or signed-ReLU indexer",
          py::arg("U"), py::arg("K"), py::arg("ks"), py::arg("t0"), py::arg("k"), py::arg("cap"),
          py::arg("W") = py::none());
    m.def("full_scores", &full_scores, "all scores of the same tiles, for testing",
          py::arg("U"), py::arg("K"), py::arg("ks"), py::arg("t0"), py::arg("W") = py::none());
}
