#include "strata/core/native_dense.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/run_manifest.hpp"
#include <cstdlib>
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // STRATA_HC_Q8: 1 = on (the GGUF's own Q8_0 projections, or - a bf16 pack - a Q8_0 copy quantized at load); 0 = off;
    // unset / auto = on for gfx12 (RDNA4: the R9700 decode +2.5 to +4%, KL 0.0003-0.0010 over its noise floor) unless
    // STRATA_GFX12_DEFAULTS=0; also on for gfx1151 (Strix Halo, STRATA_HC_Q8=0 turns it off), off elsewhere
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_Q8");
        if (v != nullptr && v[0] == '1') return true;
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
#if defined(STRATA_USE_HIP)
        {   // Strix Halo (gfx1151): on by default (decode +9.5%, json/code/tool/chat/agent +7.9..+10.7%); the answers differ in
            // near-tie tokens by about the size of the engine's own CPU-vs-GPU expert rounding (docs/AMD_HIP.md);
            // STRATA_HC_Q8=0 keeps the bf16 read
            int dev1151 = 0;
            cudaDeviceProp p1151;
            const bool g1151 = cudaGetDevice(&dev1151) == cudaSuccess && cudaGetDeviceProperties(&p1151, dev1151) == cudaSuccess &&
                               strata::kernels::gfx_arch_is_gfx1151(p1151.gcnArchName);
            (void) cudaGetLastError();
            if (g1151) {
                std::fprintf(stderr, "strata: Strix Halo (gfx1151): 8-bit hyper-connection weights are on (decode about 9%% faster, "
                                     "answers can differ in near-tie tokens); STRATA_HC_Q8=0 keeps the bf16 read\n");
                return true;
            }
        }
        {   // Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102): Q8_0 hyper-connection projections halve verify HC memory traffic
            if (!strata::core::gfx11_wmma_defaults_disabled(strata::qwen_defaults_026())) {
                int dev11 = 0;
                cudaDeviceProp p11;
                const bool g11 = cudaGetDevice(&dev11) == cudaSuccess && cudaGetDeviceProperties(&p11, dev11) == cudaSuccess &&
                                 !p11.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(p11.gcnArchName);
                (void) cudaGetLastError();
                if (g11) {
                    std::fprintf(stderr, "strata: gfx11 (RDNA3): 8-bit hyper-connection weights are on (quantized at load, "
                                         "decode faster, answers can differ slightly); STRATA_HC_Q8=0 or STRATA_GFX11_DEFAULTS=0 keeps the bf16 read\n");
                    return true;
                }
            }
        }
        const char* d = std::getenv("STRATA_GFX12_DEFAULTS");
        if (d != nullptr && d[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p;
        const bool g12 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        if (g12) std::fprintf(stderr, "strata: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (quantized at load, "
                                      "decode faster, answers differ slightly); STRATA_HC_Q8=0 keeps the bf16 read\n");
        return g12;
#else
        return false;
#endif
    }();
    return on;
}
// STRATA_HC_Q8_ALL_STAGES=1: the Q8_0 hyper-connection rows of every layer are copied to every stage (the behaviour before #3559)
bool hc_q8_stage_local() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_ALL_STAGES"); return !(v != nullptr && v[0] == '1'); }();
    return on;
}
// STRATA_HC_Q8_INJECT=1: the F32 inject rows get a Q8_0 copy too (S25)
bool hc_q8_inject_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_INJECT"); return v && v[0] == '1'; }();
    return on;
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
float half_value(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const int e = (h >> 10) & 0x1f;
    const uint32_t m = h & 0x3ffu;
    float f;
    if (e == 0) f = std::ldexp((float) m, -24);
    else if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp((float) (m | 0x400u), e - 25);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u |= sign;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
// Experiment (RDNA4 plan 14): STRATA_HC_Q4_SIM=q4|nl|nl16 rounds the hyper-connection down / up rows through a 4-bit format
// before their Q8_0 copy is made, to measure the quality of a 4-bit hc read without its kernels:
//   q4   - symmetric int4 [-8, 7], one fp16 scale per 32 values, the scale searched for the least squared error
//   nl   - the IQ4_NL grid, one fp16 scale per 32, scale searched
//   nl16 - the IQ4_NL grid, one fp16 scale per 16, scale searched
// Off (unset) by default; the values change, so a run with it is not the released model.
int hc_q4_sim_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_HC_Q4_SIM");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
        if (std::strcmp(v, "q4") == 0) return 1;
        if (std::strcmp(v, "nl") == 0) return 2;
        if (std::strcmp(v, "nl16") == 0) return 3;
        std::fprintf(stderr, "strata: STRATA_HC_Q4_SIM=%s is not q4, nl or nl16: ignored\n", v);
        return 0;
    }();
    return m;
}
float half_value(uint16_t h);
int hc4_mode();
bool hc_q4_sim_name(const std::string& name) {
    // STRATA_HC4_ONLY=down|up|attn|ffn|all: only those rows (the sensitivity of each part, RDNA4 plan 14).  Unset: every down / up
    // row for STRATA_HC_Q4_SIM, the down rows only for STRATA_HC4 (4-bit up rows cost KL 0.13 against bf16, the down rows 0.025)
    static const std::string only = [] {
        const char* v = std::getenv("STRATA_HC4_ONLY");
        return std::string(v != nullptr && v[0] != '\0' ? v : (hc4_mode() != 0 ? "down" : "all"));
    }();
    if (only != "all" && name.find(only == "down" ? "_down.weight" : only == "up" ? "_up.weight" : only == "attn" ? ".hc_attn_" : ".hc_ffn_") == std::string::npos)
        return false;
    return name.rfind("blk.", 0) == 0 && (name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_attn_up.weight") ||
                                          name.ends_with(".hc_ffn_down.weight") || name.ends_with(".hc_ffn_up.weight"));
}
uint16_t bf16_bits_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// (Weighing a down row's errors by its hc norm's g^2 was measured, RDNA4 plan 14: no change in KL; dropped.)
// one block of B (16 or 32) values through 4 bits: the fp16 scale (bits) searched for the least squared error, and each value's
// nibble (mode 1: int4 code & 15, value = code * scale; mode 2: the IQ4_NL grid index, value = grid * scale)
constexpr float kHc4Grid[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void hc4_quant_block(const float* v, int B, int mode, uint8_t* nib, uint16_t& sbits) {
    float amax = 0.0f;
    for (int j = 0; j < B; ++j) amax = (std::max)(amax, std::fabs(v[j]));
    sbits = 0;
    for (int j = 0; j < B; ++j) nib[j] = mode == 1 ? 0 : 8;   // (value 0: int4 0; the grid's 1 * scale 0)
    if (amax == 0.0f) return;
    float best_e = INFINITY;
    const int nf = 26;
    for (int fi = 0; fi < nf; ++fi) {
        const float f = mode == 1 ? 6.0f + 2.5f * (float) fi / (float) (nf - 1) : 100.0f + 35.0f * (float) fi / (float) (nf - 1);
        const uint16_t hb = half_bits(amax / f);
        const float d = half_value(hb);
        if (d == 0.0f || !std::isfinite(d)) continue;
        uint8_t q[32];
        float e = 0.0f;
        for (int j = 0; j < B; ++j) {
            const float r = v[j] / d;
            float c;
            if (mode == 1) {
                c = (std::min)(7.0f, (std::max)(-8.0f, std::nearbyint(r)));
                q[j] = (uint8_t) ((int) c & 15);
            } else {
                int k = 0;
                for (int t = 1; t < 16; ++t) if (std::fabs(r - kHc4Grid[t]) < std::fabs(r - kHc4Grid[k])) k = t;
                c = kHc4Grid[k];
                q[j] = (uint8_t) k;
            }
            e += (c * d - v[j]) * (c * d - v[j]);
        }
        if (e < best_e) { best_e = e; sbits = hb; std::memcpy(nib, q, (size_t) B); }
    }
}
float hc4_value(uint8_t nib, uint16_t sbits, int mode) {
    const float c = mode == 1 ? (float) ((int) (nib & 15) - ((nib & 8) ? 16 : 0)) : kHc4Grid[nib & 15];
    return c * half_value(sbits);
}
// rounds n bf16 values (n % 32 == 0) in place through the format of hc_q4_sim_mode()
void hc_q4_sim_round(uint16_t* x, uint64_t n) {
    const int mode = hc_q4_sim_mode();
    const int B = mode == 3 ? 16 : 32, qm = mode == 1 ? 1 : 2;
    const uint64_t nb = n / (uint64_t) B;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32];
            for (int j = 0; j < B; ++j) {
                const uint32_t u = (uint32_t) x[b * B + j] << 16;
                std::memcpy(&v[j], &u, 4);
            }
            uint8_t nib[32];
            uint16_t sb = 0;
            hc4_quant_block(v, B, qm, nib, sb);
            for (int j = 0; j < B; ++j) x[b * B + j] = bf16_bits_rne(hc4_value(nib[j], sb, qm));
        }
    };
    const unsigned nt = (std::min)(16u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    static std::atomic<int> done{0};
    const int k = ++done;
    if (k == 1 || k % 48 == 0)
        std::fprintf(stderr, "strata: STRATA_HC_Q4_SIM (%s): %d hc matrices rounded through 4 bits\n",
                     mode == 1 ? "q4" : mode == 2 ? "nl" : "nl16", k);
}
// RDNA4 plan 14: STRATA_HC4=nl (the IQ4_NL grid) or 1 (int4): the hyper-connection down rows of every layer (STRATA_HC4_ONLY=all:
// the up rows too) are held in the 4-bit layout of fused_gr.hpp (4.5 bits a value instead of Q8_0's 8.5) and read by the HIP hc4
// kernels.  Off by default: the values change.  RX 9060 XT, nl: -0.5 ms a decode window (-1.5%), KL against the bf16 read 0.025
// (Q8_0: 0.018); the up rows in 4 bits cost KL 0.13 (RDNA4 plan, section 14).
int hc4_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_HC4");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata: STRATA_HC4 is read by the HIP kernels only: ignored\n");
        return 0;
#else
        if (std::strcmp(v, "nl") == 0) return 2;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "q4") == 0) return 1;
        std::fprintf(stderr, "strata: STRATA_HC4=%s is not 1, q4 or nl: ignored\n", v);
        return 0;
#endif
    }();
    return m;
}
// RDNA4 plan 15: STRATA_HC_Q8S=up (the gfx12 default, gfx12_extra.hpp) | 1 (down and up) | down holds those hc rows' Q8_0 in the
// split layout of fused_gr.hpp (per chunk: the codes, then the fp16 scales) for the HIP kernels' format 3: the same values (bitwise
// the Q8_0 read), each lane's 4 codes one aligned 4-byte load instead of two 16-bit ones.  RX 9060 XT fused_gr_bench: the up read
// -7..-12% (T 1-8); the down read gains nothing (T 4-7 +0.4..1.3 us), so the default splits the up rows only.  =0 turns it off.
int hc_q8s_mode() {   // 0 off, 1 down + up, 2 up, 3 down
    static const int m = [] {
        const char* v = std::getenv("STRATA_HC_Q8S");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata: STRATA_HC_Q8S is read by the HIP kernels only: ignored\n");
        return 0;
#else
        if (std::strcmp(v, "up") == 0) return 2;
        if (std::strcmp(v, "down") == 0) return 3;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "all") == 0) return 1;
        std::fprintf(stderr, "strata: STRATA_HC_Q8S=%s is not up, down, all or 1: ignored\n", v);
        return 0;
#endif
    }();
    return m;
}
bool hc_q8s_on() { return hc_q8s_mode() != 0; }
bool hc_q8s_name(const std::string& name) {
    const int m = hc_q8s_mode();
    const bool down = name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_ffn_down.weight");
    const bool up = name.ends_with(".hc_attn_up.weight") || name.ends_with(".hc_ffn_up.weight");
    return name.rfind("blk.", 0) == 0 && ((down && (m == 1 || m == 3)) || (up && (m == 1 || m == 2)));
}
std::vector<uint8_t> hc4_encode(const uint16_t* x, int64_t rows, int64_t cols, int mode) {
    const int64_t n = rows * cols, K = strata::kernels::hc4_chunk(cols), npair = K / 256, cb_n = cols / 32;
    std::vector<uint8_t> out((size_t) strata::kernels::hc4_bytes(n), 0);
    const int64_t nb = n / 32;
    auto work = [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t r = b / cb_n, cb = b - r * cb_n;
            float v[32];
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[r * cols + cb * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
            }
            uint8_t nib[32];
            uint16_t sb = 0;
            hc4_quant_block(v, 32, mode, nib, sb);
            for (int jj = 0; jj < 32; ++jj) {
                const int64_t col = cb * 32 + jj, k = col / K, w = col - k * K, s = w / 128, l = (w % 128) / 4, j = w % 4;
                const int64_t off = (r * (cols / K) + k) * (K / 2) + (s < 2 * npair ? (s / 2) * 128 + l * 4 + (s & 1) * 2 : npair * 128 + l * 2) + j / 2;
                out[(size_t) off] |= (uint8_t) (nib[jj] << (4 * (j & 1)));
            }
            std::memcpy(out.data() + n / 2 + b * 2, &sb, 2);
        }
    };
    const unsigned nt = (std::min)(16u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * (int64_t) i / nt, nb * (int64_t) (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
// the value of element (r, c) of a hc4_encode image, read back the way the layout says (the load-time self-check)
float hc4_read_back(const std::vector<uint8_t>& img, int64_t rows, int64_t cols, int mode, int64_t r, int64_t c) {
    const int64_t K = strata::kernels::hc4_chunk(cols), npair = K / 256, k = c / K, w = c - k * K, s = w / 128, l = (w % 128) / 4, j = w % 4;
    const int64_t off = (r * (cols / K) + k) * (K / 2) + (s < 2 * npair ? (s / 2) * 128 + l * 4 + (s & 1) * 2 : npair * 128 + l * 2) + j / 2;
    const uint8_t nib = (uint8_t) ((img[(size_t) off] >> (4 * (j & 1))) & 15);
    uint16_t sb;
    std::memcpy(&sb, img.data() + rows * cols / 2 + (r * (cols / 32) + c / 32) * 2, 2);
    return hc4_value(nib, sb, mode);
}
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        // Include the split MLA query and KV projection weights.
        ".attn_q_a.weight", ".attn_q_b.weight", ".attn_kv_a_mqa.weight",
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
        ".ffn_routed_down.weight", ".ffn_routed_up.weight",
        ".hc_attn_fn.weight", ".hc_ffn_fn.weight",
        ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight",
        ".indexer_compressor_gate.weight", ".indexer_compressor_value.weight",
        ".engram_kv.weight", ".nextn.eh_proj.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// #4741: a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30; Heretic v2 IQ4_NL has its layer-0 attn_gate so)
// has no native kernel.  Its siblings are Q8_0, so it is served as Q8_0 made from the file's BF16 values (ggml's rounding), and
// the dispatchers that need a native projection find one.  The pack's BF16 copy stays where it is.
bool bf16_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
    DevicePtr packed;   // STRATA_Q8_PACKED=1 copy, or null
    bool inplace_packed = false;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table only, so it needs no device.  A later stage's projections are not
// on the card when the split search prices that stage, and `load` runs one cudaMalloc per matrix (#1238).  The two
// have to stay in step.  A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen, hc_seen;
        uint64_t total = 0;
        auto in_stage = [&](const std::string& name) {   // a blk.<l>. tensor of layers [lb, le); the rest belongs to every stage
            if (name.rfind("blk.", 0) != 0) return true;
            const long l = std::strtol(name.c_str() + 4, nullptr, 10);
            return l >= lb && l < le;
        };
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                // STRATA_HC_Q8: `load` copies the GGUF's Q8_0 hyper-connection rows of its layers (and the final mixer's)
                // to the card, one cudaMalloc each, and the pack's bf16 rows get a Q8_0 copy below: priced as `load` makes them
                if (hc_q8_env() && hc_q8_name(tensor.name) && tensor.shape.size() == 2) {
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type == 8 || f32_inject) && (!hc_q8_stage_local() || in_stage(tensor.name)) &&
                        hc_seen.insert(tensor.name).second) {
                        const auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end() && found->second.ne0 % 32 == 0 &&
                            tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1)
                            total += alloc_bytes((uint64_t) found->second.ne0 / 32 * 34 * (uint64_t) found->second.ne1);
                    }
                }
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.rfind("blk.", 0) == 0 && tensor.name.find("ple") == std::string::npos) {   // `load` takes the PLE key on every stage
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                if (!seen.insert(tensor.name).second) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (bf16_as_q8_0(tensor, ref)) {   // #4741
                    total += alloc_bytes((uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1);
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                total += alloc_bytes(strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1));
            }
        }
        if (hc_q8_env())   // a bf16 pack: `load` quantizes the layers' down / up projections that the GGUF does not carry as Q8_0
            for (const auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_stage(name) || !hc_q8_name(name) || hc_seen.count(name) ||
                    !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                    continue;
                if (ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1) total += alloc_bytes((uint64_t) ref.elements / 32 * 34);
            }
        out = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// STRATA_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    release();
}

void NativeDense::release() {
    // what the destructor always did first: no HC scratch pointer and no packed-Q8 registry key may outlive the memory
    for (auto& dev : g_hc_scratch)
        for (auto& cl : dev)
            for (void*& b : cl)
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) b = nullptr;
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
    scratch_ = nullptr;
    weights_.clear();
    packed_keys_.clear();
    layer_bytes_.clear();
    bytes_ = 0;
}

uint64_t NativeDense::bytes_in(int64_t lo, int64_t hi) const {
    uint64_t n = 0;
    for (int64_t l = std::max<int64_t>(lo, 0); l < hi && l < (int64_t) layer_bytes_.size(); ++l) n += layer_bytes_[(size_t) l];
    return n;
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    auto layer_of = [&](const std::string& name) -> int64_t {   // the layer of a blk.<l>. tensor, -1 otherwise
        if (name.rfind("blk.", 0) != 0) return -1;
        return std::strtoll(name.c_str() + 4, nullptr, 10);
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
        std::vector<uint64_t> per_layer;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                // Validate that the file can be read before selecting the execution backend.
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    strata::kernels::native_mmvq_supported(tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    std::vector<uint16_t> simv;
                    if (hc_q4_sim_mode() != 0 && hc_q4_sim_name(tensor.name)) {
                        const uint16_t* src = (const uint16_t*) gguf.tensor_data(tensor);
                        simv.assign(src, src + n);
                        hc_q4_sim_round(simv.data(), n);
                    }
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(simv.empty() ? (const uint16_t*) gguf.tensor_data(tensor) : simv.data(), n);
                    void* allocation = nullptr;
                    auto status = cudaMalloc(&allocation, q8.size());
                    DevicePtr data(allocation);
                    if (status == cudaSuccess) status = cudaMemcpy(data.get(), q8.data(), q8.size(), cudaMemcpyHostToDevice);
                    if (status != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8.size();
                    allocated += alloc_bytes(q8.size());
                    std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str());
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8.size(), std::move(data), DevicePtr()});
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                const bool do_inplace = tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                        strata::kernels::native_q8_0_inplace_enabled() &&
                                        strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                void* allocation = nullptr;
                auto status = cudaMalloc(&allocation, bytes);
                DevicePtr data(allocation);
                if (status == cudaSuccess) {
                    if (do_inplace) {
                        std::vector<uint8_t> host(bytes);
                        strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), host.data(), (int) ref.ne0,
                                                               (int) ref.ne1);
                        status = cudaMemcpy(data.get(), host.data(), bytes, cudaMemcpyHostToDevice);
                    } else {
                        status = cudaMemcpy(data.get(), gguf.tensor_data(tensor), bytes, cudaMemcpyHostToDevice);
                    }
                }
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                allocated += alloc_bytes(bytes);
                {
                    const int64_t layer = layer_of(tensor.name);
                    if (layer >= 0) {
                        if (per_layer.size() <= (size_t) layer) per_layer.resize((size_t) layer + 1, 0);
                        per_layer[(size_t) layer] += bytes;
                    }
                }
                // STRATA_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
                // copy stays: the prompt path's GEMMs read it).
                DevicePtr packed;
                if (!do_inplace && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&   // the PLE has its own kernel
                    strata::kernels::native_q8_0_packed_enabled() &&
                    strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1)) {
                    std::vector<uint8_t> host(bytes);
                    strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), host.data(), (int) ref.ne0,
                                                           (int) ref.ne1);
                    void* packed_allocation = nullptr;
                    auto packed_status = cudaMalloc(&packed_allocation, bytes);
                    packed.reset(packed_allocation);
                    if (packed_status == cudaSuccess)
                        packed_status = cudaMemcpy(packed.get(), host.data(), bytes, cudaMemcpyHostToDevice);
                    if (packed_status != cudaSuccess) {
                        err = "native dense packed upload " + tensor.name + ": " + cudaGetErrorString(packed_status);
                        return false;
                    }
                }
                if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: the dense formats as held, and the packed copies
                    strata::core::manifest::instance().tensors("dense", strata::gguf_type_name((uint32_t) tensor.type), 1, bytes);
                    if (packed) strata::core::manifest::instance().tensors("dense_packed_copy", "Q8_0", 1, bytes);
                }
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, std::move(data), std::move(packed), do_inplace});
            }
            if (strata::core::manifest::enabled()) {
                const char* v = std::getenv("STRATA_HC_Q8");
                strata::core::manifest::instance().path("dense", "hc_q8", hc_q8_env(),
                    hc_q8_env() ? (v != nullptr && v[0] == '1' ? "STRATA_HC_Q8=1" : "architecture default (gfx12 / gfx1151 HIP)")
                                : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                               : "off by default on this backend"));
            }
            if (hc_q8_env())
                for (const auto& tensor : gguf.tensors()) {
                    // S25: the F32 inject rows hold BF16-exact values: the read takes the pack's BF16 rows unless
                    // STRATA_HC_Q8_INJECT=1 asks for a Q8_0 copy
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    // a trimmed layer split: another stage's layers are never read here, so their rows are not copied (the upload
                    // loop above and the bf16 pack path below already filter this way; PR #3559, havok2-htwo).
                    // STRATA_HC_Q8_ALL_STAGES=1 copies them as before.
                    if (hc_q8_stage_local() && (outside(tensor.name) || !in_range(tensor.name))) {
                        hc_q8_skipped_bytes += (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
                        ++hc_q8_skipped;
                        continue;
                    }
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    void* p = nullptr;
                    std::vector<uint8_t> q8;
                    if (f32_inject) q8 = q8_0_of((const float*) gguf.tensor_data(tensor), (uint64_t) ref.ne0 * (uint64_t) ref.ne1);
                    const bool split = !f32_inject && hc_q8s_on() && hc_q8s_name(tensor.name);   // RDNA4 plan 15
                    if (split) {
                        q8.resize((size_t) bytes);
                        strata::kernels::q8_0_to_split((const uint8_t*) gguf.tensor_data(tensor), q8.data(), (int64_t) ref.ne0 * (int64_t) ref.ne1,
                                                       (int64_t) ref.ne0);
                    }
                    if (cudaMalloc(&p, bytes) != cudaSuccess ||
                        cudaMemcpy(p, f32_inject || split ? (const void*) q8.data() : gguf.tensor_data(tensor), bytes,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                    }
                    if (split) ref.hc4 = strata::kernels::kHcQ8Split;
                    ref.hc_q8 = p;
                    weights_.push_back(p);
                    hc_q8_bytes += bytes;
                    allocated += alloc_bytes(bytes);
                    strata::core::manifest::instance().tensors("dense_hc_q8_copy", f32_inject ? "F32->Q8_0" : "Q8_0", 1, bytes);
                }
        }
        if (hc_q8_env()) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            uint64_t made = 0;
            int hc4_checked = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.q8_scale != nullptr || ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                constexpr int kSplit = strata::kernels::kHcQ8Split;
                int h4 = hc4_mode() != 0 && hc_q4_sim_name(name) ? hc4_mode() : 0;
                if (h4 != 0 && !skipped) { err = "STRATA_HC4: " + name + " has a bf16 copy on the GPU (the 4-bit read needs the single-GPU hc layout)"; return false; }
                if (h4 != 0 && hc_q4_sim_mode() != 0) { err = "STRATA_HC4 and STRATA_HC_Q4_SIM are two ways to the same experiment: set one"; return false; }
                if (h4 == 0 && skipped && hc_q8s_on() && hc_q8s_name(name)) h4 = kSplit;   // plan 15 (a GPU-quantized copy keeps Q8_0)
                const uint64_t nb = (uint64_t) ref.elements / 32,
                               bytes = h4 != 0 && h4 != kSplit ? (uint64_t) strata::kernels::hc4_bytes((int64_t) ref.elements) : nb * 34;
                void* p = nullptr;
                if (cudaMalloc(&p, bytes) != cudaSuccess) { err = "native dense (STRATA_HC_Q8) alloc " + name; return false; }
                weights_.push_back(p);
                if (skipped) {
                    std::vector<uint16_t> host;
                    if (!table.read_bf16_host(name, host, err)) return false;
                    if (hc_q4_sim_mode() != 0 && hc_q4_sim_name(name)) hc_q4_sim_round(host.data(), (uint64_t) host.size());
                    std::vector<uint8_t> q8 = h4 != 0 && h4 != kSplit ? hc4_encode(host.data(), (int64_t) ref.ne1, (int64_t) ref.ne0, h4)
                                                                      : q8_0_of_bf16(host.data(), (uint64_t) host.size());
                    if (h4 == kSplit) {   // the same Q8_0 blocks, codes and scales apart
                        std::vector<uint8_t> s(q8.size());
                        strata::kernels::q8_0_to_split(q8.data(), s.data(), (int64_t) ref.elements, (int64_t) ref.ne0);
                        q8.swap(s);
                    }
                    if (q8.size() != bytes || cudaMemcpy(p, q8.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + name; return false;
                    }
                    if (h4 != 0 && hc4_checked++ < 2) {   // the first down and up matrix: the GPU's read of the layout against the host's
                        uint16_t* dv = nullptr;
                        std::vector<uint16_t> back((size_t) ref.elements);
                        if (cudaMalloc(&dv, (size_t) ref.elements * 2) != cudaSuccess) { err = "STRATA_HC4: self-check alloc"; return false; }
                        strata::kernels::fused_gr_dequant_hc4((const uint8_t*) p, dv, (int64_t) ref.ne1, (int64_t) ref.ne0, h4, nullptr);
                        const bool ok = cudaMemcpy(back.data(), dv, (size_t) ref.elements * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
                        cudaFree(dv);
                        uint64_t bad = 0;
                        double e2 = 0.0, x2 = 0.0;
                        for (int64_t r = 0; ok && r < (int64_t) ref.ne1; ++r)
                            for (int64_t c = 0; c < (int64_t) ref.ne0; ++c) {
                                const size_t i = (size_t) (r * (int64_t) ref.ne0 + c);
                                float want;
                                if (h4 == kSplit) {   // chunk (i / K): K codes, then K / 32 fp16 scales
                                    const size_t K = (size_t) strata::kernels::hc4_chunk((int64_t) ref.ne0), w = i % K;
                                    const uint8_t* cb = q8.data() + i / K * (K + K / 16);
                                    want = half_value((uint16_t) (cb[K + 2 * (w / 32)] | cb[K + 2 * (w / 32) + 1] << 8)) * (float) (int8_t) cb[w];
                                } else {
                                    want = hc4_read_back(q8, (int64_t) ref.ne1, (int64_t) ref.ne0, h4, r, c);
                                }
                                if (back[i] != bf16_bits_rne(want)) ++bad;
                                uint32_t u = (uint32_t) host[i] << 16, ub = (uint32_t) back[i] << 16;
                                float a, b;
                                std::memcpy(&a, &u, 4); std::memcpy(&b, &ub, 4);
                                e2 += (double) (a - b) * (a - b); x2 += (double) a * a;
                            }
                        std::fprintf(stderr, "strata: %s: %s %lldx%lld, the GPU read of the layout: %llu of %llu values differ from the host's; "
                                             "relative rms error against bf16 %.4f\n",
                                     h4 == kSplit ? "STRATA_HC_Q8S (split Q8)" : h4 == 2 ? "STRATA_HC4 (IQ4_NL grid)" : "STRATA_HC4 (int4)", name.c_str(), (long long) ref.ne1,
                                     (long long) ref.ne0, (unsigned long long) bad, (unsigned long long) ref.elements, x2 > 0 ? std::sqrt(e2 / x2) : 0.0);
                        if (!ok || bad != 0) { err = "STRATA_HC4 / STRATA_HC_Q8S: the GPU's read of the layout does not match the host's"; return false; }
                    }
                    ref.hc4 = h4;
                } else {
                    if (hc_q4_sim_mode() != 0) { err = "STRATA_HC_Q4_SIM: " + name + " has a bf16 copy on the GPU (not simulated)"; return false; }
                    strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p, (int64_t) nb, nullptr);
                }
                ref.hc_q8 = p;
                hc_q8_bytes += bytes;
                allocated += alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) {
                err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        if (hc_q8_env()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                for (int c = 0; c < 2; ++c)
                    for (int i = 0; i < 2; ++i) {
                        void* b = nullptr;
                        if (cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) { err = "native dense (STRATA_HC_Q8): scratch alloc"; return false; }
                        weights_.push_back(b);
                        g_hc_scratch[dev][c][i] = b;
                    }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                    }
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        uint64_t packed_bytes = 0, inplace_bytes = 0;
        size_t packed_count = 0, inplace_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_bytes = item.bytes;
            item.ref->native_q8_1 = scratch.get();
            if (item.inplace_packed) {
                strata::kernels::native_q8_0_packed_register(item.data.get(), item.data.get(), (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                inplace_bytes += item.bytes;
                ++inplace_count;
            } else if (item.packed) {
                strata::kernels::native_q8_0_packed_register(item.data.get(), item.packed.get(), (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                packed_bytes += item.bytes;
                ++packed_count;
                weights_.push_back(item.packed.release());
            }
            weights_.push_back(item.data.release());
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                         inplace_count, inplace_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        layer_bytes_ = std::move(per_layer);
        allocated_ = allocated;
        if (hc_q8_skipped != 0 && strata::core::manifest::enabled())   // STRATA_MANIFEST: what the stage filter did not copy
            strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
        if (hc_q8_env())
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::gguf_carries_q8_hc(const std::vector<std::string>& shards) {
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& tensor : g.tensors())
                if (tensor.type == 8 && tensor.shape.size() == 2 && hc_q8_name(tensor.name) && !tensor.name.ends_with("_inject.weight")) return true;
        }
    } catch (const std::exception&) {}
    return false;
}

bool NativeDense::apply_hc_q8_default(const std::vector<std::string>& shards) {
    if (std::getenv("STRATA_HC_Q8") != nullptr || !gguf_carries_q8_hc(shards)) return false;
#if defined(_WIN32)
    _putenv_s("STRATA_HC_Q8", "1");
#else
    setenv("STRATA_HC_Q8", "1", 0);
#endif
    return true;
}

bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    if (w.hc4 != 0) strata::kernels::fused_gr_dequant_hc4((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.ne1, w.ne0, w.hc4, stream);
    else strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core
