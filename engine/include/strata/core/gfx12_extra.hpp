// include/strata/core/gfx12_extra.hpp - defaults for gfx12 (RDNA4: R9700, RX 9070, RX 9060) that came out of the PR-AMD pass of 2026-11-01 and are
// kept apart from the main table (arch_defaults.cpp) so each can be dropped alone.  Same off switches as that table: STRATA_GFX12_DEFAULTS=0
// and STRATA_DEFAULTS=026 give the old behaviour, and a variable the user sets is never overridden.
//
// Exact (bit for bit the same answers):
//   STRATA_HEAD_MIX_MULTI=1  the final hyper-connection mixer of the verify window and of the draft layer as one fused_gr_read_multi
//                            instead of one gr_read per token (#3264, bsorensen110).  R9700 (p620, IQ3_S, serve, static residency,
//                            8 interleaved pairs, A/A beside it): json_extract +0.82% (6/8 pairs), agent +0.63% (6/8), code_py -0.96%
//                            (3/8; that prompt's A/A moves +-3.5% a pair), greedy ids identical in 16/16 and 15/16 request sets.
//
// Changes the answers (needs the owner's yes; this is the separate, droppable commit):
//   STRATA_SELECT_WMMA=1 + STRATA_SELECT_ALT_MIN_TOKENS=28672   the gfx12 matrix-core QSA block scorer (already in the engine as an opt-in) for
//                            chunks whose context so far is 28,672 tokens or more; a read that stays below that is bit-identical to the warp
//                            kernel (first-token KL 0.00000 on twelve 8K-24K prompts).  R9700 (p620, IQ3_S, serve, interleaved pairs, prompt
//                            tok/s vs unset, 3 pairs): 32K +1.83% (3/3), 98K +5.74% (3/3, steady).  First-token KL against unset on seven 30K-96K
//                            prompts: mean 0.0018, max 0.0055, top-1 7/7; needle recall 25/25 at 8K..96K x 5 depths.  Without the floor (STRATA_SELECT_WMMA=1
//                            alone, 4 pairs): 4K +0.34%, 8K +0.94%, 16K +1.73%, 24K +3.34%, 32K +4.5..6.0%, 98K +6.9..7.3%, but the values change from 8K
//                            up (KL mean 0.0056, max 0.0193, top-1 11/12 at 8K-24K); a floor of 16,384 was no better (32K -0.27%, noisy).  The floor is
//                            the owner's trade between "ordinary prompts keep their exact answers" and a few percent more at 32K.
//                            Chosen over PR 3073's simt2 (author Vop3p), which is slower below 32K, has KL 0.0029 / 0.0095 and yields to WMMA on gfx12.
//                            Off: STRATA_SELECT_WMMA=0, STRATA_GFX12_DEFAULTS=0, STRATA_DEFAULTS=026.
//   STRATA_MMQ_KQ=1  (Linux only, owner 11-03 "do all 5")  the K-quant experts of Unsloth's UD-Q4/Q5/Q6_K_XL files (Q4_K / Q5_K / Q5_1 / Q6_K) run their prompt
//                            products on llama.cpp's MMQ kernels instead of being dequantized to FP16 and multiplied by hipBLASLt (setup already wrote it for UD-Q5/Q6).
//                            R9700 (r9700, UD-Q4_K_XL, serve, same job, interleaved): prompt 4K +10.3%, 8K +14.3%, 32K +16.8%; first-token KL against the FP16 path
//                            0.031 (24 prompts of ~2K; agent turns 0.065), top-1 23/24.  A pack without K-quant experts (IQ3_S...) never reads the variable.
//                            Off: STRATA_MMQ_KQ=0, STRATA_GFX12_DEFAULTS=0, STRATA_DEFAULTS=026.  (The fused variant, STRATA_PF_FUSED_KQ, stays a flag.)
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

/// `defaults026`: STRATA_DEFAULTS=026 (defaults_026.hpp reads it once, so a test passes it).
inline std::vector<std::pair<std::string, std::string>> gfx12_exact_extra_env(const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX12_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    if (defaults026) return t;
    t.push_back({"STRATA_HEAD_MIX_MULTI", "1"});
    // RDNA4 plan 15 (RX 9060 XT, fused_gr_bench, every kernel hash equal): the hc down read's x shared by a warp's rows, the up read's
    // lo in registers (T <= 6), and the up rows' Q8_0 in the split layout (aligned code loads): the hc read -4..-4.5 us at T 4-6
    t.push_back({"STRATA_GR_DOWN_XR", "1"});
    t.push_back({"STRATA_GR_Q32_LREG", "1"});
    t.push_back({"STRATA_HC_Q8S", "up"});
    return t;
}
inline std::vector<std::pair<std::string, std::string>> gfx12_exact_extra_env(const char* gcn_arch) {
    return gfx12_exact_extra_env(gcn_arch, strata::qwen_defaults_026());
}

/// The value-changing defaults of gfx12 (see above).  `defaults026`: STRATA_DEFAULTS=026.
inline std::vector<std::pair<std::string, std::string>> gfx12_value_changing_env(const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX12_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    if (defaults026) return t;
    t.push_back({"STRATA_SELECT_WMMA", "1"});
    t.push_back({"STRATA_SELECT_ALT_MIN_TOKENS", "28672"});
    if (kGfx12PromptDefaultsOn) t.push_back({"STRATA_MMQ_KQ", "1"});   // Linux only, like the other approved gfx12 prompt defaults
    return t;
}
inline std::vector<std::pair<std::string, std::string>> gfx12_value_changing_env(const char* gcn_arch) {
    return gfx12_value_changing_env(gcn_arch, strata::qwen_defaults_026());
}

/// The decode defaults of a discrete gfx12 card with 16 GiB or less (RX 9060 XT 16 GB, RX 9070 / 9070 XT; not the 32 GB R9700, which keeps the
/// table above alone), measured on a Windows 11 RX 9060 XT 16 GB + Ryzen 9 9900X, Qwen3.8-Flash-Next IQ2_XS, DFlash2, serve, three requests of
/// 1,024 greedy tokens, four interleaved rounds (AMD_RDNA4_PLAN.md section 12):
///   STRATA_HIP_FAST_DEC=1  the RDNA decode matvecs (rdna_mmvq / rdna_kq / rdna_gr), the switch gfx1151 and discrete gfx11 already have on
///                          (KL 4.2e-11..7.6e-7, top-1 exact there): 72.4 -> 74.5 tok/s (+2.8%, 4 of 4 rounds), windows of 4..8 tokens 2-3 ms faster.
///   STRATA_ADAPT_FETCH=1   the PCIe share's copies also fill the VRAM expert tier, beside the tier's own copies from RAM (generate.cpp
///                          adapt_fetch): hit rate 76% -> 84.5%, CPU pool 10.0 -> 7.5 ms a window; with FAST_DEC 75.0 tok/s (+3.6%, 4 of 4).
///                          Mode 2 (instead of the tier's copies, the 16 GiB Blackwell default of nv_defaults.hpp) was slower here: 73.8.
///   STRATA_ADAPT_SWAPS_DEFAULT=24 (Windows only)  the adaptive tier's swaps a round when --adapt-swaps is not given (96 otherwise).  On
///                          Windows the tier's copies come from pageable memory (generate.cpp pin_blobs is compiled out there), so the
///                          driver stages them and the tier's thread, which the verify loop joins after the draft, waits on them: the join
///                          took 1.1-2.5 ms a window.  Interleaved rounds (section 13.3), ms a window: 96 swaps 34.15, 48 33.05, then in a
///                          second series 48 33.76 / 32 33.12 / 24 32.38 (join ~0.3 ms, hit rate 84.6 -> 83.5%); every 8 windows was no better.
/// Neither gives bit-for-bit the same text (no serve run does on such a card: expert placement follows timing).  Off: NAME=0,
/// STRATA_GFX12_DEFAULTS=0, STRATA_DEFAULTS=026.  `vram_bytes`: the engine's main card (cudaDeviceProp::totalGlobalMem; 0 = unknown = none).
inline constexpr const char* kGfx12AdaptFetchMode = "1";
inline constexpr uint64_t kGfx12SmallCardVramBytes = 16ull << 30;
inline constexpr const char* kGfx12WinAdaptSwaps = "24";
inline std::vector<std::pair<std::string, std::string>> gfx12_small_card_env(const char* gcn_arch, uint64_t vram_bytes, bool integrated,
                                                                               bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_gfx12(gcn_arch) || integrated || vram_bytes == 0 || vram_bytes > kGfx12SmallCardVramBytes) return t;
    const char* off = std::getenv("STRATA_GFX12_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    if (defaults026) return t;
    t.push_back({"STRATA_HIP_FAST_DEC", "1"});
    t.push_back({"STRATA_ADAPT_FETCH", kGfx12AdaptFetchMode});
#if defined(_WIN32)
    t.push_back({"STRATA_ADAPT_SWAPS_DEFAULT", kGfx12WinAdaptSwaps});
#endif
    return t;
}
inline std::vector<std::pair<std::string, std::string>> gfx12_small_card_env(const char* gcn_arch, uint64_t vram_bytes, bool integrated) {
    return gfx12_small_card_env(gcn_arch, vram_bytes, integrated, strata::qwen_defaults_026());
}

}  // namespace strata::core
