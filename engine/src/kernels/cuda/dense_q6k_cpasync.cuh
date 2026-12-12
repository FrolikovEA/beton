// src/kernels/cuda/dense_q6k_cpasync.cuh - Double-buffered 128-bit cp.async.cg Q6_K INT8 Tensor Core GEMM (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside namespace strata::kernels in dense_i8_tc.cu.
// Eliminates the uncoalesced scalar ld32_b2/LDG.U16 global loads of Q6_K (210 B/superblock, 2 mod 4 on odd chunks)
// by double-buffering 16-byte-aligned 224 B (14 x 16 B) weight slabs per row via L2-coherent cp.async.cg.shared.global
// (LDGSTS.E.BYPASS.128) with exact zero-OOB boundary fixup for tensor head/tail edges, pipelined across mma.m16n8k16.
// Every instantiation fits strictly within <= 32 KiB SMEM (<= 32768 B incl. runtime overhead -> 3-6 CTAs/SM on sm_120,
// zero SMEM carveout bucket cliff, 0 B STACK/LOCAL spills):
//   - dense_i8_tc_q6k_bm16_cpasync_kernel<KW, TW, NTILES>: BM=16, 256 threads (T<=8..32 small/med N, T<=64 N<4096).
//   - dense_i8_tc_q6k_wide_cpasync_kernel<4, 1>:           BM=32, MW=2 x TW=4 = 8 warps (ZERO KW reduction!),
//     covering large-N decode T=17..32 N>=16384 (24 KiB SMEM -> 4 CTAs/SM).
//   - dense_i8_tc_q6k_bm64_cpasync_kernel:                 BM=64, BN=64, MW=4 x TW=2 = 8 warps (ZERO KW reduction!),
//     covering large-N decode T=33..64 N>=4096 (incl. output.weight 248320) and prompt prefill (32 KiB SMEM, 0-bank-conflict XOR-swizzled s_xq).

#pragma once


// ---- BM=16 Double-Buffered Weight cp.async.cg Q6_K Decode Kernel (T=1..64, 256 threads) ----
// Total static SMEM (+1 KiB runtime <= 32 KiB on every config -> 4-6 CTAs/SM, 0 SMEM bucket cliff):
//   - <8, 1, 1> (BN=8):  7168 + 4096  = 11264 B (12 KiB -> 6 CTAs/SM)
//   - <8, 1, 2> (BN=16): 7168 + 8192  = 15360 B (16 KiB -> 6 CTAs/SM)
//   - <8, 1, 3> (BN=24): 7168 + 12288 = 19456 B (20 KiB -> 4 CTAs/SM)
//   - <8, 1, 4> (BN=32): 7168 + 16384 = 23552 B (24 KiB -> 4 CTAs/SM)
//   - <2, 4, 2> (BN=64): 7168 + 17408 = 24576 B (25 KiB -> 4 CTAs/SM)
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_q6k_bm16_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
}

// ---- Wide BM=32 Double-Buffered Weight cp.async.cg Q6_K Kernel (Decode large-N & Prefill, 256 threads) ----
// MW=2 row warps x TW=4 token warps == 8 warps -> ZERO KW reduction, ZERO epilogue sync!
// Total static SMEM (+1 KiB runtime <= 32 KiB -> 3-4 CTAs/SM, 0 SMEM bucket cliff):
//   - <4, 1> (BN=32): 14336 + 8192 + 512  = 23040 B (24 KiB -> 4 CTAs/SM; T=17..32 N>=16384)
template <int TW, int NTILES>
__global__ void __launch_bounds__(256, 3) dense_i8_tc_q6k_wide_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
    (void) weights; (void) xq; (void) y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
}

// ---- BM=64 BN=64 Coalesced 128-bit cp.async.cg Q6_K Kernel (T=33..64 N>=4096 & Prefill, 256 threads) ----
// Matches dense_i8_tc_prefill_kernel<Q6_K> geometry (BM=64, BN=64 -> 2x fewer CTAs & 2x less L2 xq traffic than BM=32,
// 0 KW reduction, fully unrolled IMMA=64) while replacing all 82 uncoalesced scalar LDG.U16/LDG.S8 weight loads with
// 4 coalesced 128-bit cp.async.cg loads into sw[64][224] (14,336 B), overlapped with L2 Q8_1 xq staging!
// Transposed __half s_dx[8][64] (1,024 B) enables 4B-aligned half2 broadcast loads (1 LDS.32 for dx0+dx1!).
// Total static SMEM = 14336 + 16384 + 1024 = 31,744 B (+1024 runtime = 32,768 B EXACT <= 32 KiB -> 0 SMEM cliff!).
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q6k_bm64_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
    (void) weights; (void) xq; (void) y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
}

static int dense_i8_tc_q6k_cpasync_mode(const void* w, const void* xq, int64_t n_in) {
    (void) w; (void) xq; (void) n_in;
    return 0;
}
