// src/kernels/amd_layout_bench.cu - prototype of the "AMD pack" (AMD_RDNA4_PLAN.md, section 8): the Q2_0 down
// projection of the grouped native experts in a lossless re-layout, against the production kernel, bit for bit.
//
//     amd_layout_bench <shard.gguf> <layer[,layer...]> <groups> <tokens per group> [ref mode] [iters]
//
// The GGUF Q2_0 block (fp16 d + 16 code bytes per 64 weights, 18 B) becomes, per expert down matrix:
//   codes  tile t (32 rows), block b, row lane l: 16 B at ((t * NB + b) * 32 + l) * 16 - a wave's load is 512
//          contiguous bytes, one aligned 128-bit load per lane;
//   d      fp16 at codes_bytes + ((t * NB + b) * 32 + l) * 2.
// Inside the 16 bytes the 2-bit codes are bit-sliced: weight 16w + 4k + j sits in word w, byte j, bits 2k..2k+1, so
// (word >> 2k) & 0x03030303 is four consecutive weights as unsigned bytes, ready for v_dot4_i32_iu8.  Same bytes as
// the GGUF rows (2560 * 180 = 460800 per expert), same values.
//
// The kernel: one lane = one row (no cross-lane reduction), the group's q8_1 rows of h in LDS, the 20 per-item
// products formed exactly as Split<42>::apply forms them (the integer sum is exact: sum((c - 1) * a) =
// sum(c * a) - sum(a)) and added in row_dot_20_sub8's tree - so the output must equal the production kernel's
// bitwise, which this program checks.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace K = strata::kernels;

namespace {

struct Q81 {   // block_q8_1: half2 ds (d, d * sum), 32 int8
    uint32_t ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

constexpr int kNb = 10;      // Q2_0 blocks per down row (n_ff 640 / 64)
constexpr int kItems = 20;   // 32-weight items per row
constexpr int kLdsNt = 8;    // entries staged per pass

__device__ __forceinline__ float h2f_bits(uint32_t bits) {
    _Float16 h;
    const uint16_t b = (uint16_t) (bits & 0xFFFFu);
    __builtin_memcpy(&h, &b, 2);
    return (float) h;
}

__device__ __forceinline__ int dot_item(uint32_t wa, uint32_t wb, const int* a) {
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) s = __builtin_amdgcn_sudot4(true, a[k], false, (int) ((wa >> (2 * k)) & 0x03030303u), s, false);
#pragma unroll
    for (int k = 0; k < 4; ++k) s = __builtin_amdgcn_sudot4(true, a[4 + k], false, (int) ((wb >> (2 * k)) & 0x03030303u), s, false);
    return s;
}

__global__ void __launch_bounds__(256) amd_down_q2_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start,
                                                          const int32_t* n_groups, const int32_t* ent_dst,
                                                          const Q81* hq, int n_embd, size_t codes_bytes, float* out) {
    __shared__ Q81 sh[kLdsNt * kItems];
    __shared__ int asum[kLdsNt * kItems];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int tile = blockIdx.x * 8 + wave;
    const int row = tile * 32 + lane;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    uint4 c[kNb];
    float d2[kNb];
#pragma unroll
    for (int b = 0; b < kNb; ++b) {
        const size_t idx = ((size_t) tile * kNb + b) * 32 + lane;
        c[b] = *(const uint4*) (blob + idx * 16);
        d2[b] = h2f_bits(*(const uint16_t*) (blob + codes_bytes + idx * 2));
    }
    for (int c0 = e0; c0 < e1; c0 += kLdsNt) {
        const int cn = min(kLdsNt, e1 - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) c0 * kItems);
            int* dst = (int*) sh;
            for (int i = tid; i < cn * kItems * 9; i += 256) dst[i] = src[i];
        }
        __syncthreads();
        if (tid < cn * kItems) {
            const int* q = (const int*) sh[tid].qs;
            int s = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) s = __builtin_amdgcn_sudot4(true, q[k], true, 0x01010101, s, false);
            asum[tid] = s;
        }
        __syncthreads();
        if (row >= n_embd) continue;
        for (int j = 0; j < cn; ++j) {
            const Q81* x = sh + j * kItems;
            const int* as = asum + j * kItems;
            auto item = [&](int k) -> float {
                const int b = k >> 1, i = k & 1;
                const uint32_t wa = i ? c[b].z : c[b].x, wb = i ? c[b].w : c[b].y;
                const int sumi = dot_item(wa, wb, (const int*) x[k].qs) - as[k];
                const float d8 = h2f_bits(x[k].ds);
                return d2[b] * d8 * (float) sumi;
            };
            float s[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float a = __fadd_rn(0.0f, item(t));
                const float a16 = t < 4 ? __fadd_rn(0.0f, item(t + 16)) : 0.0f;
                const float a8 = __fadd_rn(0.0f, item(t + 8));
                s[t] = __fadd_rn(__fadd_rn(a, a16), __fadd_rn(a8, 0.0f));
            }
            const float r = __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[4]), __fadd_rn(s[2], s[6])),
                                      __fadd_rn(__fadd_rn(s[1], s[5]), __fadd_rn(s[3], s[7])));
            out[(size_t) ent_dst[c0 + j] * n_embd + row] = r;
        }
    }
}

// GGUF Q2_0 down rows (n_embd rows of drow bytes) -> the AMD layout above, same byte count.
void repack_down(const uint8_t* src, size_t drow, int n_embd, uint8_t* dst) {
    const size_t codes_bytes = (size_t) n_embd * kNb * 16;
    for (int r = 0; r < n_embd; ++r)
        for (int b = 0; b < kNb; ++b) {
            const uint8_t* blk = src + (size_t) r * drow + (size_t) b * 18;
            const size_t idx = ((size_t) (r / 32) * kNb + b) * 32 + (r % 32);
            uint8_t* cd = dst + idx * 16;
            std::memset(cd, 0, 16);
            for (int w = 0; w < 64; ++w) {
                const int code = (blk[2 + w / 4] >> (2 * (w % 4))) & 3;
                const int word = w / 16, k = (w % 16) >> 2, j = (w % 16) & 3;
                cd[word * 4 + j] |= (uint8_t) (code << (2 * k));
            }
            std::memcpy(dst + codes_bytes + idx * 2, blk, 2);
        }
}

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        const cudaError_t e_ = (x);                                                                                 \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); }   \
    } while (0)

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) {
        std::fprintf(stderr, "usage: amd_layout_bench <shard.gguf> <layer[,layer]> <groups> <tokens> [ref mode] [iters]\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    std::vector<int> layers;
    {
        std::stringstream ss(argv[2]);
        std::string t;
        while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str()));
    }
    const int G = std::atoi(argv[3]), T = std::atoi(argv[4]);
    const int mref = argc > 5 ? std::atoi(argv[5]) : 8;
    const int iters = argc > 6 ? std::atoi(argv[6]) : 200;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || G < 1) { std::fprintf(stderr, "tokens 1..8, groups >= 1\n"); return 2; }
    const int64_t H = 2560, FF = 640;
    int failures = 0;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    for (int l : layers) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
        if ((int) t[2]->type != 42) { std::printf("layer %d: down is not Q2_0\n", l); continue; }
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, f, err)) {
            std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
        }
        const size_t dsz = f.bytes - f.down_off, drow = dsz / H;
        if (drow != 180) { std::printf("layer %d: down row %zu bytes, want 180\n", l, drow); ++failures; continue; }
        std::vector<uint8_t> blobs((size_t) G * f.bytes), amd((size_t) G * dsz);
        for (int g = 0; g < G; ++g) {
            const size_t E = (size_t) ((g * 37 + 5) % 256);
            uint8_t* b = blobs.data() + (size_t) g * f.bytes;
            std::memcpy(b, gguf.tensor_data(*t[0]) + E * f.up_off, f.up_off);
            std::memcpy(b + f.up_off, gguf.tensor_data(*t[1]) + E * f.up_off, f.up_off);
            std::memcpy(b + f.down_off, gguf.tensor_data(*t[2]) + E * dsz, dsz);
            repack_down(b + f.down_off, drow, (int) H, amd.data() + (size_t) g * dsz);
        }
        std::mt19937 rng(17 + l);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) NTOK * H);
        for (auto& v : x) v = nd(rng);
        const int NE = G * T;
        const auto L = K::native_expert_layout(f.gu_type, f.d_type, H, FF);
        uint8_t *dblob, *damd;
        void *dx, *dxq, *dscr;
        float *dout, *dout2;
        unsigned long long *dptr, *dptr_amd;
        int32_t *dstart, *dn, *ddst, *dtok;
        const size_t scr = K::native_expert_scratch_bytes(NE, FF);
        CK(cudaMalloc((void**) &dblob, blobs.size()));
        CK(cudaMalloc((void**) &damd, amd.size()));
        CK(cudaMalloc(&dx, x.size() * 4));
        CK(cudaMalloc(&dxq, (size_t) NTOK * H / 32 * 36));
        CK(cudaMalloc(&dscr, scr));
        CK(cudaMalloc((void**) &dout, (size_t) NE * H * 4));
        CK(cudaMalloc((void**) &dout2, (size_t) NE * H * 4));
        CK(cudaMalloc((void**) &dptr, (size_t) G * 8));
        CK(cudaMalloc((void**) &dptr_amd, (size_t) G * 8));
        CK(cudaMalloc((void**) &dstart, (size_t) (G + 1) * 4));
        CK(cudaMalloc((void**) &dn, 4));
        CK(cudaMalloc((void**) &ddst, (size_t) NE * 4));
        CK(cudaMalloc((void**) &dtok, (size_t) NE * 4));
        std::vector<unsigned long long> ptr(G), ptr_amd(G);
        std::vector<int32_t> start(G + 1), dst(NE), tok(NE);
        for (int g = 0; g < G; ++g) {
            ptr[g] = (unsigned long long) (dblob + (size_t) g * f.bytes);
            ptr_amd[g] = (unsigned long long) (damd + (size_t) g * dsz);
            start[g] = g * T;
            for (int j = 0; j < T; ++j) {
                dst[g * T + j] = g * T + j;
                tok[g * T + j] = (g * 3 + j) % NTOK;
            }
        }
        start[G] = NE;
        CK(cudaMemcpy(dblob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(damd, amd.data(), amd.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dptr, ptr.data(), (size_t) G * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dptr_amd, ptr_amd.data(), (size_t) G * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dstart, start.data(), (size_t) (G + 1) * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ddst, dst.data(), (size_t) NE * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dtok, tok.data(), (size_t) NE * 4, cudaMemcpyHostToDevice));
        K::quantize_q8_1_rows((const float*) dx, NTOK, H, dxq, s);
        // the scratch's q8_1 h rows (native_expert_scratch_bytes' layout): after gate, up and h
        const size_t fa = (((size_t) NE * FF * 4) + 255) & ~(size_t) 255;
        const Q81* hq = (const Q81*) ((uint8_t*) dscr + 3 * fa);
        auto run_ref = [&](int phase) {
            K::native_expert_set_mode(mref, phase);
            K::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, s);
        };
        const dim3 grid((unsigned) (H / 256), (unsigned) G);
        auto run_amd = [&]() {
            amd_down_q2_kernel<<<grid, 256, 0, s>>>(dptr_amd, dstart, dn, ddst, hq, (int) H, (size_t) H * kNb * 16, dout2);
        };
        std::vector<float> ref((size_t) NE * H), got((size_t) NE * H);
        CK(cudaMemsetAsync(dout, 0xff, ref.size() * 4, s));
        CK(cudaMemsetAsync(dout2, 0xff, got.size() * 4, s));
        run_ref(0);   // gate/up + h + down: leaves h's q8_1 rows in the scratch
        run_amd();
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(ref.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(got.data(), dout2, got.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        size_t ndiff = 0;
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            if (std::memcmp(&ref[i], &got[i], 4) != 0) {
                if (ndiff < 3) std::printf("  diff at entry %zu row %zu: ref %.9g amd %.9g\n", i / H, i % H, ref[i], got[i]);
                ++ndiff;
                worst = std::fmax(worst, std::fabs((double) ref[i] - got[i]) / (std::fabs((double) ref[i]) + 1e-6));
            }
        auto time = [&](auto&& fn) {
            for (int i = 0; i < 10; ++i) fn();
            CK(cudaEventRecord(ev0, s));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(ev1, s));
            CK(cudaEventSynchronize(ev1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            return 1e3 * ms / iters;
        };
        double us_ref = 1e30, us_amd = 1e30;
        for (int round = 0; round < 3; ++round) {   // interleaved, the minimum: the clocks wander between runs
            us_ref = std::fmin(us_ref, time([&] { run_ref(2); }));
            us_amd = std::fmin(us_amd, time(run_amd));
        }
        const double d_b = (double) G * dsz;
        std::printf("layer %2d down Q2_0 G %2d T %d | ref mode %d: %7.1f us (%4.0f GB/s) | amd layout: %7.1f us (%4.0f GB/s) | x%.2f | %s\n",
                    l, G, T, mref, us_ref, d_b / us_ref / 1e3, us_amd, d_b / us_amd / 1e3, us_ref / us_amd,
                    ndiff ? "DIFFERS" : "bitwise equal");
        if (ndiff) {
            std::printf("          %zu of %zu outputs differ, worst rel %.2e\n", ndiff, ref.size(), worst);
            ++failures;
        }
        K::native_expert_set_mode(-1, 0);
        cudaFree(dblob); cudaFree(damd); cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout); cudaFree(dout2);
        cudaFree(dptr); cudaFree(dptr_amd); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
    }
    std::printf("amd_layout_bench: %d failing\n", failures);
    return failures ? 1 : 0;
}
