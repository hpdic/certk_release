/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Dongfang Zhao <dzhao@cs.washington.edu>
 * SPDX-License-Identifier: Apache-2.0
 */

// Route 1: Single-pass matrix-free Hopper TMA + WGMMA FP8 MQA scoring + certified top-k selection.
// Eliminates the O(Q * L) FP32 logits matrix via:
//   1. Zero local-memory register spills across H = 8..64 (112 math regs, fused reduction+filter, register tau/bounds).
//   2. Asynchronous TMA prefetch of both FP8 KV tiles and FP32 per-key scales with 3 Q stages and 3-4 KV stages.
//   3. Synchronized geometric threshold updates starting at block 8 (10 scans at 128K) with 1-cycle .shared red.add.
//   4. L2-coherent sink + reverse-causal KV block bijection across all SMs.
//   5. Zero-dynamic-SMEM 4-CTA/SM two-pass vectorized bucket-filter + in-SRAM tie-resolve Phase 2 (no cudaMemsetAsync).

#include <cuda.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/mma_sm90_desc.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

namespace certk_mqa {

using namespace deep_gemm;

template <uint32_t kShift>
__device__ __forceinline__ uint32_t score_to_bin(const float v) {
    const uint16_t u = __half_as_ushort(__float2half_rd(v));
    const uint16_t key = (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u | 0x8000u);
    return static_cast<uint32_t>(key) >> kShift;
}

template <uint32_t kShift>
__device__ __forceinline__ float bin_to_floor(const uint32_t b) {
    const uint16_t key = static_cast<uint16_t>(b << kShift);
    const uint16_t u = (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7fffu) : static_cast<uint16_t>(~key);
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ uint32_t ld_shared_u32(const uint32_t* p) {
    uint32_t v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ void st_shared_u32(uint32_t* p, const uint32_t v) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(addr), "r"(v));
}

__device__ __forceinline__ void st_shared_zero_u4(uint4* p) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(addr));
}

__device__ __forceinline__ uint32_t atom_add_shared_u32(uint32_t* p, const uint32_t val) {
    uint32_t old;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(addr), "r"(val));
    return old;
}

__device__ __forceinline__ void red_add_shared_u32(uint32_t* p, const uint32_t val) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(addr), "r"(val));
}

// L2-coherent bijection on [0, num_kv_blocks): visits attention sinks (0, 1) first, then streams causal blocks
// in reverse from most recent to oldest so all 132 SMs hit the same KV blocks in L2 while raising tau immediately.
__device__ __forceinline__ uint32_t permute_kv_block(const uint32_t idx, const uint32_t num_kv_blocks) {
#ifdef MQA_NO_PERMUTE
    return idx;
#else
    if (num_kv_blocks <= 4u)
        return num_kv_blocks - 1u - idx;
    if (idx < 2u)
        return idx;
    return num_kv_blocks - 1u - (idx - 2u);
#endif
}

template <uint32_t kNumHeads, uint32_t kHeadDim,
          uint32_t BLOCK_Q, uint32_t BLOCK_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads,
          uint32_t kNumBins>
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)
void sm90_fp8_mqa_topk_v2(const uint32_t seq_len, const uint32_t seq_len_kv,
                          const uint32_t topk, const uint32_t cap,
                          const uint32_t* __restrict__ cu_seq_len_k_start,
                          const uint32_t* __restrict__ cu_seq_len_k_end,
                          int2* __restrict__ cand_pairs,
                          int* __restrict__ cand_count,
                          int* __restrict__ any_overflow,
                          const __grid_constant__ CUtensorMap tensor_map_q,
                          const __grid_constant__ CUtensorMap tensor_map_kv,
                          const __grid_constant__ CUtensorMap tensor_map_kv_scales,
                          const __grid_constant__ CUtensorMap tensor_map_weights) {
    const uint32_t num_sms = gridDim.x;
    const uint32_t num_q_blocks = math::ceil_div(seq_len, BLOCK_Q);

    using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_Q * kNumHeads>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    if (blockIdx.x == 0 && threadIdx.x == 0 && any_overflow != nullptr)
        *any_overflow = 0;

    DG_STATIC_ASSERT(kNumTMAThreads == 128 and kNumMathThreads == 512, "Invalid thread configuration");
    if (threadIdx.x / 32 == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_q));
        cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_kv));
        cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_kv_scales));
        cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_weights));
    }
    __syncwarp();

    static constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = BLOCK_Q * kNumHeads * kHeadDim * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = BLOCK_KV * kHeadDim * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = BLOCK_Q * kNumHeads * sizeof(float);
    static constexpr uint32_t SMEM_KV_SCALE_SIZE_PER_STAGE = BLOCK_KV * sizeof(float);

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
    DG_STATIC_ASSERT(SMEM_Q_SIZE_PER_STAGE % kSwizzleAlignment == 0, "Unaligned Q TMA swizzling");
    DG_STATIC_ASSERT(SMEM_KV_SIZE_PER_STAGE % kSwizzleAlignment == 0, "Unaligned KV TMA swizzling");

    auto smem_q = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_Q_SIZE_PER_STAGE * i);
    });
    auto smem_kv = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_Q_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SIZE_PER_STAGE * i);
    });
    auto smem_weights = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_Q_SIZE_PER_STAGE * kNumQStages +
                                        SMEM_KV_SIZE_PER_STAGE * kNumKVStages + SMEM_WEIGHT_SIZE_PER_STAGE * i);
    });
    auto smem_kv_scales = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_Q_SIZE_PER_STAGE * kNumQStages +
                                        SMEM_KV_SIZE_PER_STAGE * kNumKVStages +
                                        SMEM_WEIGHT_SIZE_PER_STAGE * kNumQStages + SMEM_KV_SCALE_SIZE_PER_STAGE * i);
    });

    auto barrier_ptr = reinterpret_cast<Barrier*>(smem_kv_scales[kNumKVStages]);
    auto full_q_barriers   = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + i; });
    auto empty_q_barriers  = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + (kNumQStages + i); });
    auto full_kv_barriers  = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + (kNumQStages * 2 + i); });
    auto empty_kv_barriers = utils::PatternVisitor([&](const uint32_t& i) { return barrier_ptr + (kNumQStages * 2 + kNumKVStages + i); });

    static constexpr uint32_t kShift = (kNumBins == 2048) ? 5 : ((kNumBins == 1024) ? 6 : 7);
    static constexpr uint32_t SMEM_BEFORE_HIST =
        SMEM_Q_SIZE_PER_STAGE * kNumQStages +
        SMEM_KV_SIZE_PER_STAGE * kNumKVStages +
        SMEM_WEIGHT_SIZE_PER_STAGE * kNumQStages +
        SMEM_KV_SCALE_SIZE_PER_STAGE * kNumKVStages +
        (kNumQStages * 2 + kNumKVStages * 2) * 8;
    static constexpr uint32_t SMEM_HIST_OFFSET = (SMEM_BEFORE_HIST + 15u) & ~15u;
    auto smem_hist = reinterpret_cast<uint32_t*>(smem_buffer + SMEM_HIST_OFFSET);
    auto smem_tau = reinterpret_cast<float*>(smem_hist + BLOCK_Q * kNumBins);
    auto smem_cnt = reinterpret_cast<uint32_t*>(smem_tau + BLOCK_Q);

    const bool is_tma_load_warp = (kNumMathThreads <= threadIdx.x) && (threadIdx.x < kNumMathThreads + 32);
    if (is_tma_load_warp and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumQStages; ++i) {
            full_q_barriers[i]->init(1);
            empty_q_barriers[i]->init(kNumMathThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumKVStages; ++i) {
            full_kv_barriers[i]->init(1);
            empty_kv_barriers[i]->init(kNumMathThreads);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    // Hopper SM90 allocates floor(65536 / 640 / 8) * 8 = 96 regs/thread -> CTAPOOL = 640 * 96 = 61,440 regs.
    // 512 * 112 + 128 * 32 = 61,440 == CTAPOOL (exact match, zero register spills, zero CTAPOOL deadlock).
    constexpr uint32_t kNumTMARegisters = 32;
    constexpr uint32_t kNumMathRegisters = 112;

    uint32_t block_q_idx = blockIdx.x, q_iter_idx = 0;
    const auto compute_schedule = [&](const uint32_t q_blk, const uint32_t q_iter, const uint32_t q_iter_offset)
            -> cute::tuple<uint32_t, uint32_t, uint32_t, uint32_t> {
        uint32_t start = cute::numeric_limits<uint32_t>::max();
        uint32_t end = 0u;
        #pragma unroll
        for (uint32_t i = 0; i < BLOCK_Q; ++i) {
            const uint32_t q_idx = min(q_blk * BLOCK_Q + i, seq_len - 1u);
            const uint32_t s = cu_seq_len_k_start[q_idx];
            const uint32_t e = cu_seq_len_k_end[q_idx];
            start = min(start, min(s, seq_len_kv));
            end = max(end, min(e, seq_len_kv));
        }
        start = (start / 4u) * 4u;
        return {(q_iter + q_iter_offset) % kNumQStages,
                ((q_iter + q_iter_offset) / kNumQStages) & 1u,
                start, math::ceil_div(end - start, BLOCK_KV)};
    };

    uint32_t num_total_kv_blocks = 0;
    const auto get_kv_pipeline = [&](const uint32_t kv_block_idx) -> cute::tuple<uint32_t, uint32_t> {
        return {(num_total_kv_blocks + kv_block_idx) % kNumKVStages,
                ((num_total_kv_blocks + kv_block_idx) / kNumKVStages) & 1u};
    };

    if (threadIdx.x >= kNumMathThreads) {
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
        if (not is_tma_load_warp)
            return;

        const auto issue_tma_q = [&](const uint32_t stage_idx, const uint32_t blk_idx) {
            tma::copy<kHeadDim, BLOCK_Q * kNumHeads, kHeadDim>(
                reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_q), full_q_barriers[stage_idx],
                smem_q[stage_idx], 0, blk_idx * BLOCK_Q * kNumHeads);
            tma::copy<kNumHeads, BLOCK_Q, 0>(
                reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_weights), full_q_barriers[stage_idx],
                smem_weights[stage_idx], 0, blk_idx * BLOCK_Q);
            full_q_barriers[stage_idx]->arrive_and_expect_tx(SMEM_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
        };

        if (cute::elect_one_sync() and block_q_idx < num_q_blocks)
            issue_tma_q(0, block_q_idx);

        if (cute::elect_one_sync()) {
            while (block_q_idx < num_q_blocks) {
                CUTE_TIE_DECL(compute_schedule(block_q_idx, q_iter_idx, 1), q_stage_idx, q_phase, kv_start, num_kv_blocks);
                empty_q_barriers[q_stage_idx]->wait(q_phase ^ 1u);

                const uint32_t next_block_q_idx = block_q_idx + num_sms;
                if (next_block_q_idx < num_q_blocks)
                    issue_tma_q(q_stage_idx, next_block_q_idx);

                #pragma unroll 4
                for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++kv_block_idx) {
                    CUTE_TIE_DECL(get_kv_pipeline(kv_block_idx), kv_stage_idx, kv_phase);
                    empty_kv_barriers[kv_stage_idx]->wait(kv_phase ^ 1u);

                    const uint32_t kv_block_pos = permute_kv_block(kv_block_idx, num_kv_blocks);
                    const uint32_t kv_row = kv_start + kv_block_pos * BLOCK_KV;
                    tma::copy<kHeadDim, BLOCK_KV, kHeadDim>(
                        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_kv), full_kv_barriers[kv_stage_idx],
                        smem_kv[kv_stage_idx], 0, kv_row);
                    tma::copy<BLOCK_KV, 1, 0>(
                        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_kv_scales), full_kv_barriers[kv_stage_idx],
                        smem_kv_scales[kv_stage_idx], kv_row, 0);
                    full_kv_barriers[kv_stage_idx]->arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_KV_SCALE_SIZE_PER_STAGE);
                }
                num_total_kv_blocks += num_kv_blocks;
                block_q_idx = next_block_q_idx;
                q_iter_idx += 1u;
            }
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        const uint32_t thread_idx = threadIdx.x;
        const uint32_t warp_idx = __shfl_sync(0xffffffffu, thread_idx / 32u, 0);
        const uint32_t warpgroup_idx = warp_idx / 4u;
        const uint32_t lane_idx = ptx::get_lane_idx();
        float accum[WGMMA::kNumAccum];
        float weights[BLOCK_Q][kNumHeads / 4];
        const auto math_sync = [&]() { asm volatile("bar.sync 1, %0;" :: "r"(kNumMathThreads)); };

        const uint32_t warp_offset = warp_idx * 16u;
        const uint32_t v_0_offset = lane_idx / 4u;
        const uint32_t v_1_offset = lane_idx / 4u + 8u;
        const uint32_t sub = lane_idx & 3u;
        const uint32_t my_key_in_warp = warp_offset + v_0_offset + ((sub & 1u) << 3u);

        // Distribute threshold-scan rows across the 4 warpgroups first (warps 0, 4, 8, 12, 1, 5, 9, 13, ...)
        const uint32_t scan_row = (warp_idx & 3u) * 4u + (warp_idx >> 2u);

        while (block_q_idx < num_q_blocks) {
            CUTE_TIE_DECL(compute_schedule(block_q_idx, q_iter_idx, 0), q_stage_idx, q_phase, kv_start, num_kv_blocks);

            uint4* hist4 = reinterpret_cast<uint4*>(smem_hist);
            #pragma unroll
            for (uint32_t j = thread_idx; j < (BLOCK_Q * kNumBins) / 4u; j += kNumMathThreads)
                st_shared_zero_u4(hist4 + j);
            if (thread_idx < BLOCK_Q) {
                smem_tau[thread_idx] = __int_as_float(0xff800000u);
                st_shared_u32(smem_cnt + thread_idx, 0u);
            }

            float lane_tau = __int_as_float(0xff800000u);
            uint32_t lane_k_lo = 0u, lane_k_hi = 0u;
            if (lane_idx < BLOCK_Q) {
                const uint32_t q_idx = min(block_q_idx * BLOCK_Q + lane_idx, seq_len - 1u);
                lane_k_lo = cu_seq_len_k_start[q_idx];
                lane_k_hi = cu_seq_len_k_end[q_idx];
            }
            math_sync();

            full_q_barriers[q_stage_idx]->wait(q_phase);

            #pragma unroll
            for (uint32_t i = 0; i < BLOCK_Q; ++i) {
                #pragma unroll
                for (uint32_t j = 0; j < kNumHeads / 4; ++j) {
                    weights[i][j] = ptx::ld_shared(smem_weights[q_stage_idx] + i * kNumHeads +
                                                   (j / 2) * 8 + (j & 1) + (lane_idx % 4) * 2);
                }
            }

            for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++kv_block_idx) {
                CUTE_TIE_DECL(get_kv_pipeline(kv_block_idx), kv_stage_idx, kv_phase);
                full_kv_barriers[kv_stage_idx]->wait(kv_phase);

                const float scale_kv_0 = ptx::ld_shared(smem_kv_scales[kv_stage_idx] + warp_offset + v_0_offset);
                const float scale_kv_1 = ptx::ld_shared(smem_kv_scales[kv_stage_idx] + warp_offset + v_1_offset);

                DG_STATIC_ASSERT(BLOCK_KV == kNumMathThreads / 2, "Invalid BLOCK_KV");
                DG_STATIC_ASSERT(kHeadDim % WGMMA::K == 0, "Invalid kHeadDim");
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_arrive();
                #pragma unroll
                for (uint32_t k = 0; k < kHeadDim / WGMMA::K; ++k) {
                    auto desc_a = mma::sm90::make_smem_desc(
                        smem_kv[kv_stage_idx] + (warpgroup_idx * WGMMA::M) * kHeadDim + k * WGMMA::K,
                        mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8);
                    auto desc_b = mma::sm90::make_smem_desc(
                        smem_q[q_stage_idx] + k * WGMMA::K,
                        mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8);
                    WGMMA::wgmma(desc_a, desc_b, accum, k);
                }
                ptx::warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_wait<0>();
                empty_kv_barriers[kv_stage_idx]->arrive();

                const uint32_t kv_block_pos = permute_kv_block(kv_block_idx, num_kv_blocks);
                const uint32_t my_key = kv_start + kv_block_pos * BLOCK_KV + my_key_in_warp;

                static constexpr uint32_t kNumAccumPerReduce = kNumHeads / 2;
                DG_STATIC_ASSERT(WGMMA::kNumAccum == BLOCK_Q * kNumAccumPerReduce, "Invalid accum mapping");

                // Fused head reduction + register-tau warp-ballot pruning + 1-cycle .shared histogram/counter update
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_Q; ++i) {
                    const float* shifted_accum = accum + i * kNumAccumPerReduce;
                    const auto transform = [&](const uint32_t j) {
                        return fmaxf(shifted_accum[j], 0.0f) * weights[i][(j / 4) * 2 + (j & 1)];
                    };
                    float sum[4] = {transform(0), transform(1), transform(2), transform(3)};
                    #pragma unroll
                    for (uint32_t j = 1; j < kNumHeads / 8; ++j) {
                        #pragma unroll
                        for (uint32_t k = 0; k < 4; ++k)
                            sum[k] += transform(j * 4 + k);
                    }
                    float v_0 = (sum[0] + sum[1]) * scale_kv_0;
                    float v_1 = (sum[2] + sum[3]) * scale_kv_1;
                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++j) {
                        const int offset = static_cast<int>(1u << j);
                        v_0 += __shfl_xor_sync(0xffffffffu, v_0, offset);
                        v_1 += __shfl_xor_sync(0xffffffffu, v_1, offset);
                    }

                    const float chosen = (sub == 0u) ? v_0 : v_1;
                    const float tau_i = __shfl_sync(0xffffffffu, lane_tau, i);
                    const bool maybe = (sub < 2u) && (chosen >= tau_i);
#ifndef MQA_NO_BALLOT_GATE
                    if (__ballot_sync(0xffffffffu, maybe) == 0u)
                        continue;
#endif
                    const uint32_t row = block_q_idx * BLOCK_Q + i;
                    const uint32_t k_lo = __shfl_sync(0xffffffffu, lane_k_lo, i);
                    const uint32_t k_hi = __shfl_sync(0xffffffffu, lane_k_hi, i);
                    const bool in_range = (sub < 2u) && (row < seq_len) && (k_lo <= my_key) && (my_key < k_hi);
#ifdef MQA_NO_BALLOT_GATE
                    if (in_range) {
                        const uint32_t bin = score_to_bin<kShift>(chosen);
                        red_add_shared_u32(smem_hist + i * kNumBins + bin, 1u);
                    }
#endif
                    const bool keep = maybe && in_range;
                    const uint32_t m = __ballot_sync(0xffffffffu, keep);
                    if (m == 0u)
                        continue;

                    const uint32_t leader = static_cast<uint32_t>(__ffs(m) - 1);
                    uint32_t base = 0u;
                    if (lane_idx == leader)
                        base = atom_add_shared_u32(smem_cnt + i, static_cast<uint32_t>(__popc(m)));
                    base = __shfl_sync(0xffffffffu, base, leader);

                    if (keep) {
#ifndef MQA_NO_BALLOT_GATE
                        const uint32_t bin = score_to_bin<kShift>(chosen);
                        red_add_shared_u32(smem_hist + i * kNumBins + bin, 1u);
#endif
                        const uint32_t pos = base + static_cast<uint32_t>(__popc(m & ((1u << lane_idx) - 1u)));
                        if (pos < cap) {
                            cand_pairs[static_cast<uint64_t>(row) * cap + pos] =
                                make_int2(static_cast<int>(my_key - k_lo), __float_as_int(chosen));
                        }
                    }
                }

                // Geometric threshold refresh starting immediately at done == 8 (2048 sink + local keys)
                const uint32_t done = kv_block_idx + 1u;
                const bool do_scan = (done >= 8u) && (
                    (done <= 16u)  ? ((done & 3u) == 0u) :
                    (done <= 64u)  ? ((done & 15u) == 0u) :
                    (done <= 256u) ? ((done & 63u) == 0u) :
                                     ((done & 255u) == 0u));
                if (do_scan) {
                    math_sync();
                    if (scan_row < BLOCK_Q) {
                        static constexpr uint32_t kVecs = kNumBins / 4u;
                        static constexpr uint32_t kPerLane = kVecs / 32u;
                        const uint4* h4 = reinterpret_cast<const uint4*>(smem_hist + scan_row * kNumBins);
                        uint32_t s = 0u;
                        #pragma unroll
                        for (uint32_t b = 0; b < kPerLane; ++b) {
                            const uint32_t vi = (kVecs - 1u) - (lane_idx * kPerLane + b);
                            const uint4 q = h4[vi];
                            s += (q.w + q.z) + (q.y + q.x);
                        }
                        uint32_t incl = s;
                        #pragma unroll
                        for (uint32_t o = 1u; o < 32u; o <<= 1u) {
                            const uint32_t t = __shfl_up_sync(0xffffffffu, incl, o);
                            if (lane_idx >= o) incl += t;
                        }
                        const uint32_t mask = __ballot_sync(0xffffffffu, incl >= topk);
                        if (mask != 0u) {
                            const uint32_t owner = static_cast<uint32_t>(__ffs(mask) - 1);
                            if (lane_idx == owner) {
                                uint32_t acc = incl - s;
                                uint32_t hit_bin = 0u;
                                for (uint32_t b = 0; b < kPerLane; ++b) {
                                    const uint32_t vi = (kVecs - 1u) - (owner * kPerLane + b);
                                    const uint4 q = h4[vi];
                                    if (acc + q.w >= topk) { hit_bin = vi * 4u + 3u; break; }
                                    acc += q.w;
                                    if (acc + q.z >= topk) { hit_bin = vi * 4u + 2u; break; }
                                    acc += q.z;
                                    if (acc + q.y >= topk) { hit_bin = vi * 4u + 1u; break; }
                                    acc += q.y;
                                    if (acc + q.x >= topk) { hit_bin = vi * 4u + 0u; break; }
                                    acc += q.x;
                                }
                                const float new_tau = bin_to_floor<kShift>(hit_bin);
                                if (new_tau > smem_tau[scan_row])
                                    smem_tau[scan_row] = new_tau;
                            }
                        }
                    }
                    math_sync();
                    if (lane_idx < BLOCK_Q)
                        lane_tau = smem_tau[lane_idx];
                }
            }

            math_sync();
            if (thread_idx < BLOCK_Q && block_q_idx * BLOCK_Q + thread_idx < seq_len)
                cand_count[block_q_idx * BLOCK_Q + thread_idx] = static_cast<int>(ld_shared_u32(smem_cnt + thread_idx));

            num_total_kv_blocks += num_kv_blocks;
            empty_q_barriers[q_stage_idx]->arrive();
            block_q_idx += num_sms;
            q_iter_idx += 1u;
        }
    }
}

// -----------------------------------------------------------------------------
// Phase 2: Zero-dynamic-SMEM 4-CTA/SM two-pass exact bucket-filter + tie resolve
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t fp32_order_key(const int score_bits) {
    const uint32_t b = static_cast<uint32_t>(score_bits);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(512, 4)
select_packed_candidates_kernel(const int2* __restrict__ cand_pairs,
                                const int* __restrict__ cand_count,
                                int* __restrict__ out_idx,
                                int* __restrict__ overflow_rows,
                                int* __restrict__ any_overflow,
                                const int cap,
                                const int topk,
                                const int out_stride) {
    __shared__ __align__(16) uint32_t hist[2048];
    __shared__ __align__(16) int2 tie[2048];
    __shared__ uint32_t s_warp[16];
    __shared__ uint32_t s_b0, s_gt_cum, s_b0_cnt, s_taken, s_tie_cnt;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int n = cand_count[row];
    int* out = out_idx + static_cast<int64_t>(row) * out_stride;
    const int2* src = cand_pairs + static_cast<int64_t>(row) * cap;

    if (n > cap) {
        if (tid == 0) {
            overflow_rows[row] = 1;
            *any_overflow = 1;
        }
        return;
    }
    if (tid == 0 && overflow_rows[row] != 0)
        overflow_rows[row] = 0;

    if (n <= topk) {
        for (int i = tid; i < n; i += 512)
            out[i] = src[i].x;
        for (int i = n + tid; i < topk; i += 512)
            out[i] = -1;
        return;
    }

    // Pass 1: 11-bit top-bucket histogram via vectorized 16B L2 reads
    st_shared_zero_u4(reinterpret_cast<uint4*>(hist) + tid);
    if (tid == 0) {
        s_taken = 0u;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    if (aligned16) {
        const int n2 = n >> 1;
        const int4* src4 = reinterpret_cast<const int4*>(src);
        for (int i = tid; i < n2; i += 512) {
            const int4 q = src4[i];
            red_add_shared_u32(hist + (fp32_order_key(q.y) >> 21), 1u);
            red_add_shared_u32(hist + (fp32_order_key(q.w) >> 21), 1u);
        }
        if ((n & 1) && tid == 0)
            red_add_shared_u32(hist + (fp32_order_key(src[n - 1].y) >> 21), 1u);
    } else {
        for (int i = tid; i < n; i += 512)
            red_add_shared_u32(hist + (fp32_order_key(src[i].y) >> 21), 1u);
    }
    __syncthreads();

    // Find top-k 11-bit bucket b0 across hist[2047..0]
    {
        const int hi = 2047 - tid * 4;
        const uint32_t c0 = hist[hi], c1 = hist[hi - 1], c2 = hist[hi - 2], c3 = hist[hi - 3];
        const uint32_t loc = (c0 + c1) + (c2 + c3);
        uint32_t inc = loc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += y;
        }
        if (lane == 31) s_warp[tid >> 5] = inc;
        __syncthreads();

        uint32_t bef = 0u;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (w < (tid >> 5)) bef += s_warp[w];
        }
        const uint32_t exc = bef + inc - loc;
        const uint32_t uk = static_cast<uint32_t>(topk);
        if (exc < uk && exc + loc >= uk) {
            uint32_t cum = exc;
            int d = hi;
            uint32_t cnt_d = c0;
            if (cum + c0 >= uk) { d = hi; cnt_d = c0; }
            else {
                cum += c0;
                if (cum + c1 >= uk) { d = hi - 1; cnt_d = c1; }
                else {
                    cum += c1;
                    if (cum + c2 >= uk) { d = hi - 2; cnt_d = c2; }
                    else { cum += c2; d = hi - 3; cnt_d = c3; }
                }
            }
            s_b0 = static_cast<uint32_t>(d);
            s_gt_cum = cum;
            s_b0_cnt = cnt_d;
        }
    }
    __syncthreads();

    const uint32_t b0 = s_b0;
    const uint32_t gt_total = s_gt_cum;
    const uint32_t b0_cnt = s_b0_cnt;

    if (b0_cnt <= 2048u) {
        // Fast path (>99.99%): emit strictly greater bins directly to out[], compact tie bin into SRAM tie[]
        auto emit_or_tie = [&](const int key_idx, const int score_bits) {
            const uint32_t u = fp32_order_key(score_bits);
            const uint32_t b = u >> 21;
            if (b > b0) {
                const uint32_t slot = atom_add_shared_u32(&s_taken, 1u);
                out[slot] = key_idx;
            } else if (b == b0) {
                const uint32_t tp = atom_add_shared_u32(&s_tie_cnt, 1u);
                tie[tp] = make_int2(key_idx, static_cast<int>(u));
            }
        };
        if (aligned16) {
            const int n2 = n >> 1;
            const int4* src4 = reinterpret_cast<const int4*>(src);
            for (int i = tid; i < n2; i += 512) {
                const int4 q = src4[i];
                emit_or_tie(q.x, q.y);
                emit_or_tie(q.z, q.w);
            }
            if ((n & 1) && tid == 0)
                emit_or_tie(src[n - 1].x, src[n - 1].y);
        } else {
            for (int i = tid; i < n; i += 512) {
                const int2 p = src[i];
                emit_or_tie(p.x, p.y);
            }
        }
        __syncthreads();

        const int m = static_cast<int>(b0_cnt);
        int rem_k = topk - static_cast<int>(gt_total);
        if (rem_k == m) {
            for (int i = tid; i < m; i += 512)
                out[gt_total + i] = tie[i].x;
            return;
        }

        uint32_t prefix = (b0 << 21);
        uint32_t mask = (2047u << 21);
        const int shifts[2] = {10, 0};
        const int widths[2] = {11, 10};
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int sh = shifts[pass];
            const int nb = 1 << widths[pass];
            st_shared_zero_u4(reinterpret_cast<uint4*>(hist) + tid);
            __syncthreads();

            for (int i = tid; i < m; i += 512) {
                const uint32_t u = static_cast<uint32_t>(tie[i].y);
                if ((u & mask) == prefix)
                    red_add_shared_u32(hist + ((u >> sh) & static_cast<uint32_t>(nb - 1)), 1u);
            }
            __syncthreads();

            const int per = nb / 512;
            const int hi_p = nb - 1 - tid * per;
            uint32_t loc = 0u;
            for (int b = 0; b < per; ++b) loc += hist[hi_p - b];
            uint32_t inc = loc;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += y;
            }
            if (lane == 31) s_warp[tid >> 5] = inc;
            __syncthreads();

            uint32_t bef = 0u;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (w < (tid >> 5)) bef += s_warp[w];
            }
            const uint32_t exc = bef + inc - loc;
            const uint32_t uk = static_cast<uint32_t>(rem_k);
            if (exc < uk && exc + loc >= uk) {
                uint32_t cum = exc;
                int d = hi_p;
                for (int b = 0; b < per; ++b, --d) {
                    if (cum + hist[d] >= uk) break;
                    cum += hist[d];
                }
                s_b0 = static_cast<uint32_t>(d);
                s_gt_cum = cum;
            }
            __syncthreads();

            rem_k -= static_cast<int>(s_gt_cum);
            prefix |= (s_b0 << sh);
            mask |= (static_cast<uint32_t>(nb - 1) << sh);
            __syncthreads();
        }

        const uint32_t th = prefix;
        for (int i = tid; i < m; i += 512) {
            const int2 p = tie[i];
            if (static_cast<uint32_t>(p.y) > th) {
                const uint32_t slot = atom_add_shared_u32(&s_taken, 1u);
                out[slot] = p.x;
            }
        }
        __syncthreads();
        for (int i = tid; i < m; i += 512) {
            const int2 p = tie[i];
            if (static_cast<uint32_t>(p.y) == th) {
                const uint32_t slot = atom_add_shared_u32(&s_taken, 1u);
                if (slot < static_cast<uint32_t>(topk))
                    out[slot] = p.x;
            }
        }
    } else {
        // Exact fallback when >2048 candidates fall into a single 11-bit bucket
        int rem_k = topk - static_cast<int>(gt_total);
        uint32_t prefix = (b0 << 21);
        uint32_t mask = (2047u << 21);
        const int shifts[2] = {10, 0};
        const int widths[2] = {11, 10};
        for (int pass = 0; pass < 2; ++pass) {
            const int sh = shifts[pass];
            const int nb = 1 << widths[pass];
            st_shared_zero_u4(reinterpret_cast<uint4*>(hist) + tid);
            __syncthreads();
            for (int i = tid; i < n; i += 512) {
                const uint32_t u = fp32_order_key(src[i].y);
                if ((u & mask) == prefix)
                    red_add_shared_u32(hist + ((u >> sh) & static_cast<uint32_t>(nb - 1)), 1u);
            }
            __syncthreads();
            const int per = nb / 512;
            const int hi_p = nb - 1 - tid * per;
            uint32_t loc = 0u;
            for (int b = 0; b < per; ++b) loc += hist[hi_p - b];
            uint32_t inc = loc;
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += y;
            }
            if (lane == 31) s_warp[tid >> 5] = inc;
            __syncthreads();
            uint32_t bef = 0u;
            for (int w = 0; w < 16; ++w) {
                if (w < (tid >> 5)) bef += s_warp[w];
            }
            const uint32_t exc = bef + inc - loc;
            const uint32_t uk = static_cast<uint32_t>(rem_k);
            if (exc < uk && exc + loc >= uk) {
                uint32_t cum = exc;
                int d = hi_p;
                for (int b = 0; b < per; ++b, --d) {
                    if (cum + hist[d] >= uk) break;
                    cum += hist[d];
                }
                s_b0 = static_cast<uint32_t>(d);
                s_gt_cum = cum;
            }
            __syncthreads();
            rem_k -= static_cast<int>(s_gt_cum);
            prefix |= (s_b0 << sh);
            mask |= (static_cast<uint32_t>(nb - 1) << sh);
            __syncthreads();
        }
        const uint32_t th = prefix;
        for (int i = tid; i < n; i += 512) {
            const int2 p = src[i];
            if (fp32_order_key(p.y) > th) {
                const uint32_t slot = atom_add_shared_u32(&s_taken, 1u);
                out[slot] = p.x;
            }
        }
        __syncthreads();
        for (int i = tid; i < n; i += 512) {
            const int2 p = src[i];
            if (fp32_order_key(p.y) == th) {
                const uint32_t slot = atom_add_shared_u32(&s_taken, 1u);
                if (slot < static_cast<uint32_t>(topk))
                    out[slot] = p.x;
            }
        }
    }
}

static CUtensorMap make_2d_tma(const torch::Tensor& t,
                               int gmem_inner, int gmem_outer,
                               int smem_inner, int smem_outer,
                               int gmem_outer_stride,
                               CUtensorMapDataType dtype,
                               CUtensorMapSwizzle swizzle) {
    const int elem_size = static_cast<int>(t.element_size());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16u == 0u, "TMA base ptr must be 16B aligned");
    TORCH_CHECK((static_cast<uint64_t>(gmem_outer_stride) * elem_size) % 16u == 0u, "TMA outer stride must be 16B aligned");
    CUtensorMap desc;
    const cuuint64_t gmem_dims[2] = {static_cast<cuuint64_t>(gmem_inner), static_cast<cuuint64_t>(gmem_outer)};
    const cuuint32_t smem_dims[2] = {static_cast<cuuint32_t>(smem_inner), static_cast<cuuint32_t>(smem_outer)};
    const cuuint64_t gmem_strides[1] = {static_cast<cuuint64_t>(gmem_outer_stride) * elem_size};
    const cuuint32_t elem_strides[2] = {1u, 1u};
    CUresult res = cuTensorMapEncodeTiled(
        &desc, dtype, 2, t.data_ptr(), gmem_dims, gmem_strides, smem_dims, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with CUresult=", static_cast<int>(res));
    return desc;
}

// Persistent workspace cache to avoid 500+ MB cudaMalloc/torch::empty overhead on every prefill chunk
struct Workspace {
    torch::Tensor cand_pairs;
    torch::Tensor cand_count;
    torch::Tensor overflow_rows;
    torch::Tensor any_overflow;

    void ensure(int64_t seq_len, int64_t cap, const torch::TensorOptions& opts) {
        auto i32 = opts.dtype(torch::kInt32);
        if (!cand_pairs.defined() || cand_pairs.device() != opts.device() ||
            cand_pairs.size(0) < seq_len || cand_pairs.size(1) < cap) {
            cand_pairs = torch::empty({seq_len, cap, 2}, i32);
        }
        if (!cand_count.defined() || cand_count.device() != opts.device() || cand_count.size(0) < seq_len) {
            cand_count = torch::empty({seq_len}, i32);
            overflow_rows = torch::zeros({seq_len}, i32);
        }
        if (!any_overflow.defined() || any_overflow.device() != opts.device()) {
            any_overflow = torch::zeros({1}, i32);
        }
    }
};

static Workspace g_ws;

template <uint32_t kNumHeads>
void launch_mqa_topk(const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& kv_scales,
                     const torch::Tensor& weights,
                     const torch::Tensor& k_start, const torch::Tensor& k_end,
                     int2* cand_pairs, int* cand_count, int* any_overflow,
                     int seq_len, int seq_len_kv, int topk, int cap,
                     int num_sms, cudaStream_t stream) {
    static constexpr uint32_t kHeadDim = 128;
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t BLOCK_KV = 256;
    static constexpr uint32_t kNumQStages = 3;
    static constexpr uint32_t kNumKVStages = (kNumHeads >= 32) ? 4 : 3;
    static constexpr uint32_t kNumTMAThreads = 128;
    static constexpr uint32_t kNumMathThreads = 512;
    static constexpr uint32_t kNumBins = (kNumHeads >= 16) ? 2048 : 1024;

    const auto tmap_q = make_2d_tma(q, kHeadDim, seq_len * static_cast<int>(kNumHeads),
                                    kHeadDim, BLOCK_Q * kNumHeads, kHeadDim,
                                    CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_128B);
    const auto tmap_kv = make_2d_tma(kv, kHeadDim, seq_len_kv,
                                     kHeadDim, BLOCK_KV, kHeadDim,
                                     CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_128B);
    const int aligned_scales = (seq_len_kv + 3) & ~3;
    const auto tmap_kv_scales = make_2d_tma(kv_scales, aligned_scales, 1,
                                            BLOCK_KV, 1, 0,
                                            CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CU_TENSOR_MAP_SWIZZLE_NONE);
    const auto tmap_w = make_2d_tma(weights, kNumHeads, seq_len,
                                    kNumHeads, BLOCK_Q, static_cast<int>(weights.stride(0)),
                                    CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CU_TENSOR_MAP_SWIZZLE_NONE);

    size_t smem_bytes = 0;
    smem_bytes += kNumQStages * BLOCK_Q * kNumHeads * kHeadDim;
    smem_bytes += kNumKVStages * BLOCK_KV * kHeadDim;
    smem_bytes += kNumQStages * BLOCK_Q * kNumHeads * sizeof(float);
    smem_bytes += kNumKVStages * BLOCK_KV * sizeof(float);
    smem_bytes += (kNumQStages * 2 + kNumKVStages * 2) * 8;
    smem_bytes = (smem_bytes + 15u) & ~size_t(15u);
    smem_bytes += BLOCK_Q * kNumBins * sizeof(uint32_t);
    smem_bytes += BLOCK_Q * 2 * sizeof(uint32_t);

    auto kern = sm90_fp8_mqa_topk_v2<kNumHeads, kHeadDim, BLOCK_Q, BLOCK_KV,
                                     kNumQStages, kNumKVStages, kNumTMAThreads, kNumMathThreads, kNumBins>;
    static bool attr_set = false;
    if (!attr_set) {
        AT_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
        attr_set = true;
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(num_sms, 1, 1);
    cfg.blockDim = dim3(kNumTMAThreads + kNumMathThreads, 1, 1);
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cfg.attrs = nullptr;
    cfg.numAttrs = 0;

    const uint32_t u_seq_len = static_cast<uint32_t>(seq_len);
    const uint32_t u_seq_len_kv = static_cast<uint32_t>(seq_len_kv);
    const uint32_t u_topk = static_cast<uint32_t>(topk);
    const uint32_t u_cap = static_cast<uint32_t>(cap);
    const uint32_t* p_k_start = reinterpret_cast<const uint32_t*>(k_start.data_ptr<int>());
    const uint32_t* p_k_end = reinterpret_cast<const uint32_t*>(k_end.data_ptr<int>());

    AT_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern,
                                     u_seq_len, u_seq_len_kv, u_topk, u_cap,
                                     p_k_start, p_k_end,
                                     cand_pairs, cand_count, any_overflow,
                                     tmap_q, tmap_kv, tmap_kv_scales, tmap_w));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fp8_mqa_topk_fused(torch::Tensor q, torch::Tensor kv, torch::Tensor kv_scales,
                   torch::Tensor weights,
                   torch::Tensor cu_seq_len_k_start, torch::Tensor cu_seq_len_k_end,
                   int64_t topk, int64_t cap,
                   c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(q.is_cuda() && kv.is_cuda() && kv_scales.is_cuda() && weights.is_cuda());
    TORCH_CHECK(q.scalar_type() == torch::kFloat8_e4m3fn && kv.scalar_type() == torch::kFloat8_e4m3fn);
    TORCH_CHECK(q.is_contiguous() && kv.is_contiguous() && kv_scales.is_contiguous());
    TORCH_CHECK(q.dim() == 3 && q.size(2) == 128 && kv.dim() == 2 && kv.size(1) == 128);
    const int seq_len = static_cast<int>(q.size(0));
    const int num_heads = static_cast<int>(q.size(1));
    const int seq_len_kv = static_cast<int>(kv.size(0));
    TORCH_CHECK(weights.size(0) == seq_len && weights.size(1) == num_heads && weights.stride(1) == 1);
    TORCH_CHECK(cu_seq_len_k_start.scalar_type() == torch::kInt32 && cu_seq_len_k_end.scalar_type() == torch::kInt32);
#ifdef MQA_NO_PERMUTE
    TORCH_CHECK(topk > 0 && cap >= topk && cap <= 262144);
#else
    TORCH_CHECK(topk > 0 && cap >= topk && cap <= 24576);
#endif

    g_ws.ensure(seq_len, cap, q.options());
    auto out = out_opt.has_value() ? *out_opt : torch::empty({seq_len, topk}, q.options().dtype(torch::kInt32));
    TORCH_CHECK(out.size(0) == seq_len && out.size(1) == topk && out.stride(1) == 1);

    auto stream = at::cuda::getCurrentCUDAStream();
    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int2* p_pairs = reinterpret_cast<int2*>(g_ws.cand_pairs.data_ptr<int>());
    int* p_cnt = g_ws.cand_count.data_ptr<int>();
    int* p_any = g_ws.any_overflow.data_ptr<int>();

    if (num_heads == 8) {
        launch_mqa_topk<8>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                           p_pairs, p_cnt, p_any, seq_len, seq_len_kv, static_cast<int>(topk), static_cast<int>(cap), num_sms, stream);
    } else if (num_heads == 16) {
        launch_mqa_topk<16>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                            p_pairs, p_cnt, p_any, seq_len, seq_len_kv, static_cast<int>(topk), static_cast<int>(cap), num_sms, stream);
    } else if (num_heads == 32) {
        launch_mqa_topk<32>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                            p_pairs, p_cnt, p_any, seq_len, seq_len_kv, static_cast<int>(topk), static_cast<int>(cap), num_sms, stream);
    } else if (num_heads == 64) {
        launch_mqa_topk<64>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                            p_pairs, p_cnt, p_any, seq_len, seq_len_kv, static_cast<int>(topk), static_cast<int>(cap), num_sms, stream);
    } else {
        TORCH_CHECK(false, "Unsupported num_heads=", num_heads, "; expected 8, 16, 32, or 64");
    }

    select_packed_candidates_kernel<<<seq_len, 512, 0, stream>>>(
        p_pairs, p_cnt, out.data_ptr<int>(),
        g_ws.overflow_rows.data_ptr<int>(), p_any,
        static_cast<int>(cap), static_cast<int>(topk), static_cast<int>(out.stride(0)));

    return {out, g_ws.cand_count.slice(0, 0, seq_len), g_ws.any_overflow, g_ws.overflow_rows.slice(0, 0, seq_len)};
}

// Candidates-only entry point for isolated Phase-1 microbenchmarking
torch::Tensor fp8_mqa_topk_candidates_only(torch::Tensor q, torch::Tensor kv, torch::Tensor kv_scales,
                                           torch::Tensor weights,
                                           torch::Tensor cu_seq_len_k_start, torch::Tensor cu_seq_len_k_end,
                                           int64_t topk, int64_t cap) {
    const int seq_len = static_cast<int>(q.size(0));
    const int num_heads = static_cast<int>(q.size(1));
    const int seq_len_kv = static_cast<int>(kv.size(0));
    g_ws.ensure(seq_len, cap, q.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int2* p_pairs = reinterpret_cast<int2*>(g_ws.cand_pairs.data_ptr<int>());
    int* p_cnt = g_ws.cand_count.data_ptr<int>();
    if (num_heads == 8)
        launch_mqa_topk<8>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, p_pairs, p_cnt, nullptr, seq_len, seq_len_kv, topk, cap, num_sms, stream);
    else if (num_heads == 16)
        launch_mqa_topk<16>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, p_pairs, p_cnt, nullptr, seq_len, seq_len_kv, topk, cap, num_sms, stream);
    else if (num_heads == 32)
        launch_mqa_topk<32>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, p_pairs, p_cnt, nullptr, seq_len, seq_len_kv, topk, cap, num_sms, stream);
    else if (num_heads == 64)
        launch_mqa_topk<64>(q, kv, kv_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, p_pairs, p_cnt, nullptr, seq_len, seq_len_kv, topk, cap, num_sms, stream);
    return g_ws.cand_count.slice(0, 0, seq_len);
}

} // namespace certk_mqa

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fp8_mqa_topk_fused", &certk_mqa::fp8_mqa_topk_fused,
          "Single-pass Hopper TMA+WGMMA FP8 MQA scoring + certified top-k",
          py::arg("q"), py::arg("kv"), py::arg("kv_scales"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"),
          py::arg("topk"), py::arg("cap") = 12288, py::arg("out") = py::none());
    m.def("fp8_mqa_topk_candidates_only", &certk_mqa::fp8_mqa_topk_candidates_only,
          "Phase-1 candidate generation only (for breakdown timing)");
}
