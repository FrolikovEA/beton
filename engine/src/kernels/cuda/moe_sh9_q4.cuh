// src/kernels/cuda/moe_sh9_q4.cuh - Clean-room MIT 9th-route Q8_0 shared expert folded into q4_lite MoE (N=2048, FF=512, T<=8).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Folds the layer's Q8_0 shared expert (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp; 40/40 layers on Qwen4-35B-A3B
// UD-Q4_K_XL) into the routed MoE's two PDL launches at blockIdx.y == 0 (Wave 1, zero tail straggler):
//   - Eliminates 4 low-occupancy shared-expert kernel launches (gate 32 CTAs, up 32 CTAs, swiglu_q8_1 16 CTAs,
//     down 128 CTAs) + 1 redundant native_quantize_q8_1 + 2 sh_cs_ cross-stream event syncs per layer (= 200 launches
//     + 80 stream forks/joins per verify step).
//   - Uses __launch_bounds__(512, 2) with early return on blockIdx.y == 0 so Split<8> and Split<TG>/<TD> live ranges
//     are 100% disjoint -> REG <= 64, STACK: 0, full 2 CTAs/SM (340 CTAs = 32 warps/SM) identical to base!
//   - Routed experts (blockIdx.y = 1..ng) execute identical Split<TG>/Split<TD> arithmetic (0-ULP bitwise exact to
//     native_gu_fused_kernel<TG, 512> + native_down_lds_kernel<TD, 512>).
//   - Shared expert (blockIdx.y == 0) reproduces native_small_mmvq_kernel<Q80Block, 8> / native_mmvq_multi_kernel
//     (exact 4-warp FP32 tree + non-FMA partial adds), native_swiglu_quantize_q8_1_kernel (__fdividef + div.full.f32
//     Q8_1), and down (2-half non-FMA __fadd_rn): 0-ULP bitwise identical (memcmp == 0) to shared_expert_multi!
#pragma once

