// dense_bench.cpp - the production IQ4_XS GEMV (rdna_kq_kernel<23,NC>) against variants, on the real matrix shapes.
// Includes the production file itself, so the baseline is the shipped kernel.
#include "../../engine/src/kernels/cuda/rdna_mmvq.cu"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// the two externals rdna_mmvq.cu calls for other quant types (not used here)
namespace strata::kernels::hip_unsloth {
bool hip_unsloth_dp4a_mmvq(int, const void*, const void*, float*, int, int, int, float, void*) { return false; }
bool hip_unsloth_wmma_q80_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
}

namespace strata::kernels {
namespace {

#define CKB(x)                                                                                   \
    do {                                                                                         \
        hipError_t e_ = (x);                                                                     \
        if (e_ != hipSuccess) {                                                                  \
            std::printf("HIP error %s line %d: %s\n", #x, __LINE__, hipGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// V2: R rows per wave (activations loaded once for the R rows), the block meta as one 8-byte load and the 16 bytes of
// nibbles as one 8-byte load.  Per row the arithmetic and its order are the baseline's, so the result is the same bits.
template <int NC, int R, int UNR>
__global__ void __launch_bounds__(256) kq23_v2(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                              int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                              int n_out2) {
    constexpr int BB_ = 136;
    const int lane = threadIdx.x & 31;
    int grp = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int ng1 = (n_out + R - 1) / R;
    if (w2 != nullptr && grp >= ng1) {
        grp -= ng1;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    const int row0 = grp * R;
    if (row0 >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    const int hl = l0 >= 16 ? 4 : 0;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = w + (size_t) (row0 + r < n_out ? row0 + r : row0) * nsb * BB_;   // a tail row re-reads row0
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        int xw[NC][3];   // d8 bits, q0, q1
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            xw[c][0] = __float_as_int(__low2float(xb8->ds));
            xw[c][1] = q[0];
            xw[c][2] = q[1];
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* b = wr[r] + (size_t) sb * BB_;
            const uint2 meta = *reinterpret_cast<const uint2*>(b);                              // d, scales_h, scales_l
            const uint2 qq = *reinterpret_cast<const uint2*>(b + 8 + 16 * j + (l0 & 15));      // 8 bytes of nibbles
            const int w0 = (int) iq4_lut4((qq.x >> hl) & 0x0f0f0f0fu);
            const int w1 = (int) iq4_lut4((qq.y >> hl) & 0x0f0f0f0fu);
            const uint32_t sh = (meta.x >> 16) & 0xffffu;
            const uint32_t sl = meta.y;
            const int ls = (int) (((sl >> (8 * (j >> 1))) >> (4 * (j & 1))) & 0xfu) | (int) (((sh >> (2 * j)) & 3u) << 4);
            const float f1 = __half2float(__ushort_as_half((unsigned short) (meta.x & 0xffffu))) * (float) (ls - 32);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int s1 = dot2(w0, w1, &xw[c][1], 0);
                acc[r][c] = fmaf(__int_as_float(xw[c][0]) * f1, (float) s1, acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[r][c]);
            if (lane == 0 && row0 + r < n_out) y[(size_t) c * n_out + row0 + r] = v;
        }
}

template <int NC, int R, int UNR>
void launch_v2(const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = (unsigned) ((((n_out + R - 1) / R) + 7) / 8);
    kq23_v2<NC, R, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0);
}

template <int R, int UNR> void launch_v2_nc(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    switch (nc) {
        case 1: launch_v2<1, R, UNR>(w, x, y, n_in, n_out, s); break;
        case 2: launch_v2<2, R, UNR>(w, x, y, n_in, n_out, s); break;
        case 3: launch_v2<3, R, UNR>(w, x, y, n_in, n_out, s); break;
        case 4: launch_v2<4, R, UNR>(w, x, y, n_in, n_out, s); break;
        case 5: launch_v2<5, R, UNR>(w, x, y, n_in, n_out, s); break;
        case 6: launch_v2<6, R, UNR>(w, x, y, n_in, n_out, s); break;
        case 7: launch_v2<7, R, UNR>(w, x, y, n_in, n_out, s); break;
        default: launch_v2<8, R, UNR>(w, x, y, n_in, n_out, s); break;
    }
}

// V3: INT8 WMMA.  A = the activations (M = token, 16 padded), B = the weights (N = matrix row); a wave covers 16 rows.
// Lane (hi, l16): holds row/token l16, k = 8*hi..8*hi+7 of each 16-wide k group; D register v of lane (hi, l16) is row l16,
// token 8*hi + v, so the lanes hi = 0 own tokens 0..7 of their row: no cross-lane reduction, one scale per lane.
typedef int v2i_t __attribute__((ext_vector_type(2)));
typedef int v8i_t __attribute__((ext_vector_type(8)));

template <int NC, int WAVES>
__global__ void __launch_bounds__(WAVES * 32) kq23_wmma(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out) {
    constexpr int BB_ = 136;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int row0 = (blockIdx.x * WAVES + wave) * 16;
    if (row0 >= n_out) return;
    const int row = row0 + l16;
    const int rowc = row < n_out ? row : n_out - 1;
    const int nsb = n_in / QK, xs = n_in / 32;
    const uint8_t* wr = w + (size_t) rowc * nsb * BB_;
    const bool tok = l16 < NC;
    const Q81* xt = x + (size_t) (tok ? l16 : 0) * xs;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        const uint2 meta = *reinterpret_cast<const uint2*>(b);
        const float d = __half2float(__ushort_as_half((unsigned short) (meta.x & 0xffffu)));
        const uint32_t sh = meta.x >> 16, sl = meta.y;
        uint2 q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = *reinterpret_cast<const uint2*>(b + 8 + 16 * j + 8 * hi);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const v2i_t wlo = {(int) iq4_lut4(q[j].x & 0x0f0f0f0fu), (int) iq4_lut4(q[j].y & 0x0f0f0f0fu)};
            const v2i_t whi = {(int) iq4_lut4((q[j].x >> 4) & 0x0f0f0f0fu), (int) iq4_lut4((q[j].y >> 4) & 0x0f0f0f0fu)};
            v2i_t alo = {0, 0}, ahi = {0, 0};
            if (tok) {
                const int* qi = reinterpret_cast<const int*>(xt[sb * 8 + j].qs);
                alo = v2i_t{qi[2 * hi], qi[2 * hi + 1]};
                ahi = v2i_t{qi[4 + 2 * hi], qi[5 + 2 * hi]};
            }
            v8i_t c = {0, 0, 0, 0, 0, 0, 0, 0};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, alo, true, wlo, c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ahi, true, whi, c, false);
            const int ls = (int) (((sl >> (8 * (j >> 1))) >> (4 * (j & 1))) & 0xfu) | (int) (((sh >> (2 * j)) & 3u) << 4);
            const float f1 = d * (float) (ls - 32);
#pragma unroll
            for (int v = 0; v < NC; ++v) {
                const float d8 = __low2float(x[(size_t) v * xs + sb * 8 + j].ds);
                acc[v] = fmaf(d8 * f1, (float) c[v], acc[v]);
            }
        }
    }
    if (hi == 0 && row < n_out) {
#pragma unroll
        for (int v = 0; v < NC; ++v) y[(size_t) v * n_out + row] = acc[v];
    }
}

template <int NC, int WAVES>
void launch_wmma(const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = (unsigned) (((n_out + 15) / 16 + WAVES - 1) / WAVES);
    kq23_wmma<NC, WAVES><<<blocks, WAVES * 32, 0, s>>>(w, x, y, n_in, n_out);
}
template <int WAVES> void launch_wmma_nc(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    switch (nc) {
        case 1: launch_wmma<1, WAVES>(w, x, y, n_in, n_out, s); break;
        case 2: launch_wmma<2, WAVES>(w, x, y, n_in, n_out, s); break;
        case 3: launch_wmma<3, WAVES>(w, x, y, n_in, n_out, s); break;
        case 4: launch_wmma<4, WAVES>(w, x, y, n_in, n_out, s); break;
        case 5: launch_wmma<5, WAVES>(w, x, y, n_in, n_out, s); break;
        case 6: launch_wmma<6, WAVES>(w, x, y, n_in, n_out, s); break;
        case 7: launch_wmma<7, WAVES>(w, x, y, n_in, n_out, s); break;
        default: launch_wmma<8, WAVES>(w, x, y, n_in, n_out, s); break;
    }
}

template <int UNR> void launch_prod_u(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
#define PU(N) case N: rdna_kq_kernel<23, N, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); break;
    switch (nc) { PU(1) PU(2) PU(3) PU(4) PU(5) PU(6) PU(7) default: rdna_kq_kernel<23, 8, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); }
#undef PU
}

// V-A: the production arithmetic (bit-identical), but the addresses are SGPR-uniform bases + 32-bit lane offsets: the row is
// wave-uniform (readfirstlane), the per-super-block meta (d, scales_h, scales_l) is a uniform load, the activation columns are
// SGPR pointers advanced by 288 bytes per super-block, so the loop has no 64-bit VALU address math.
template <int NC, int UNR>
__global__ void __launch_bounds__(256) kq23_a(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                              int n_in, int n_out) {
    constexpr int BB_ = 136;
    const int lane = threadIdx.x & 31;
    const int row = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 + (threadIdx.x >> 5));
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    const int hl = l0 >= 16 ? 4 : 0;
    const uint32_t woff = 8u + 16u * (uint32_t) j + (uint32_t) (l0 & 15);
    const uint32_t xd_off = 36u * (uint32_t) j;
    const uint32_t xq_off = xd_off + 4u + (uint32_t) l0;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
    const char* xb = reinterpret_cast<const char*>(x);
    const size_t xcol = (size_t) xs * 36;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        const uint32_t m0 = *reinterpret_cast<const uint32_t*>(b);       // d | scales_h << 16
        const uint32_t m1 = *reinterpret_cast<const uint32_t*>(b + 4);   // scales_l
        const uint32_t q0 = ld32u(b + woff), q1 = ld32u(b + woff + 4);
        const int w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
        const int w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
        const uint32_t sh = m0 >> 16;
        const int ls = (int) (((m1 >> (8 * (j >> 1))) >> (4 * (j & 1))) & 0xfu) | (int) (((sh >> (2 * j)) & 3u) << 4);
        const float f1 = __half2float(__ushort_as_half((unsigned short) (m0 & 0xffffu))) * (float) (ls - 32);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const char* xp = xb + (size_t) c * xcol + (size_t) sb * 288;
            const float d8 = __low2float(*reinterpret_cast<const half2*>(xp + xd_off));
            const int* q = reinterpret_cast<const int*>(xp + xq_off);
            const int s1 = dot2(w0, w1, q, 0);
            acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}
template <int UNR> void launch_a(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
#define PA(N) case N: kq23_a<N, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); break;
    switch (nc) { PA(1) PA(2) PA(3) PA(4) PA(5) PA(6) PA(7) default: kq23_a<8, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); }
#undef PA
}
// the production UNR table
void launch_a_tab(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    switch (nc) { case 1: launch_a<5>(nc, w, x, y, n_in, n_out, s); break; case 2: case 3: launch_a<4>(nc, w, x, y, n_in, n_out, s); break;
                  case 4: launch_a<3>(nc, w, x, y, n_in, n_out, s); break; default: launch_a<2>(nc, w, x, y, n_in, n_out, s); }
}

// V-B: as V-A, but the vector loads are buffer loads (SGPR resource + VGPR lane offset + SGPR super-block offset): the compiler
// can not turn these back into 64-bit VALU address arithmetic.
#ifndef BUF_FLAGS
#define BUF_FLAGS 0x31004000
#endif
template <int NC, int UNR>
__global__ void __launch_bounds__(256) kq23_b(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                              int n_in, int n_out) {
    constexpr int BB_ = 136;
    const int lane = threadIdx.x & 31;
    const int row = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 + (threadIdx.x >> 5));
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    const int hl = l0 >= 16 ? 4 : 0;
    const uint32_t woff = 8u + 16u * (uint32_t) j + (uint32_t) (l0 & 15);
    const uint32_t xd_off = 36u * (uint32_t) j;
    const uint32_t xq_off = xd_off + 4u + (uint32_t) l0;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
    const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(wr), (short) 0, nsb * BB_, BUF_FLAGS);
    const int xcol = xs * 36;
    const __amdgpu_buffer_rsrc_t rx = __builtin_amdgcn_make_buffer_rsrc(const_cast<Q81*>(x), (short) 0, NC * xcol, BUF_FLAGS);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        const uint32_t m0 = *reinterpret_cast<const uint32_t*>(b);       // d | scales_h << 16
        const uint32_t m1 = *reinterpret_cast<const uint32_t*>(b + 4);   // scales_l
        const auto qq = __builtin_amdgcn_raw_buffer_load_b64(rw, (int) woff, sb * BB_, 0);
        const uint32_t q0 = qq[0], q1 = qq[1];
        const int w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
        const int w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
        const uint32_t sh = m0 >> 16;
        const int ls = (int) (((m1 >> (8 * (j >> 1))) >> (4 * (j & 1))) & 0xfu) | (int) (((sh >> (2 * j)) & 3u) << 4);
        const float f1 = __half2float(__ushort_as_half((unsigned short) (m0 & 0xffffu))) * (float) (ls - 32);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int so = c * xcol + sb * 288;
            const uint32_t dbits = __builtin_amdgcn_raw_buffer_load_b32(rx, (int) xd_off, so, 0);
            const auto qv = __builtin_amdgcn_raw_buffer_load_b64(rx, (int) xq_off, so, 0);
            const float d8 = __half2float(__ushort_as_half((unsigned short) (dbits & 0xffffu)));
            int s1 = dot4_s8(w0, (int) qv[0], 0);
            s1 = dot4_s8(w1, (int) qv[1], s1);
            acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}
template <int UNR> void launch_b(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
#define PB(N) case N: kq23_b<N, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); break;
    switch (nc) { PB(1) PB(2) PB(3) PB(4) PB(5) PB(6) PB(7) default: kq23_b<8, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); }
#undef PB
}
void launch_b_tab(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    switch (nc) { case 1: launch_b<5>(nc, w, x, y, n_in, n_out, s); break; case 2: case 3: launch_b<4>(nc, w, x, y, n_in, n_out, s); break;
                  case 4: launch_b<3>(nc, w, x, y, n_in, n_out, s); break; default: launch_b<2>(nc, w, x, y, n_in, n_out, s); }
}

void launch_variant(int v, int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    switch (v) {
        case 0: {   // the generic kernel with its production (tuned) UNR table
            const unsigned blocks = (unsigned) ((n_out + 7) / 8);
#define PG(N) case N: rdna_kq_kernel<23, N><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); break;
            switch (nc) { PG(1) PG(2) PG(3) PG(4) PG(5) PG(6) PG(7) default: rdna_kq_kernel<23, 8><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); }
#undef PG
            break;
        }
        case 1: launch_v2_nc<1, 3>(nc, w, x, y, n_in, n_out, s); break;
        case 2: launch_v2_nc<2, 2>(nc, w, x, y, n_in, n_out, s); break;
        case 3: launch_v2_nc<2, 3>(nc, w, x, y, n_in, n_out, s); break;
        case 4: launch_v2_nc<4, 2>(nc, w, x, y, n_in, n_out, s); break;
        case 5: launch_v2_nc<4, 3>(nc, w, x, y, n_in, n_out, s); break;
        case 6: launch_v2_nc<1, 5>(nc, w, x, y, n_in, n_out, s); break;
        case 7: launch_v2_nc<2, 5>(nc, w, x, y, n_in, n_out, s); break;
        case 8: launch_wmma_nc<2>(nc, w, x, y, n_in, n_out, s); break;
        case 9: launch_wmma_nc<4>(nc, w, x, y, n_in, n_out, s); break;
        case 10: launch_wmma_nc<8>(nc, w, x, y, n_in, n_out, s); break;
        case 11: launch_prod_u<1>(nc, w, x, y, n_in, n_out, s); break;
        case 12: launch_prod_u<2>(nc, w, x, y, n_in, n_out, s); break;
        case 13: launch_prod_u<3>(nc, w, x, y, n_in, n_out, s); break;
        case 14: launch_prod_u<4>(nc, w, x, y, n_in, n_out, s); break;
        case 15: launch_prod_u<5>(nc, w, x, y, n_in, n_out, s); break;
        case 16: launch_prod_u<6>(nc, w, x, y, n_in, n_out, s); break;
        case 17: launch_a_tab(nc, w, x, y, n_in, n_out, s); break;
        case 18: launch_a<2>(nc, w, x, y, n_in, n_out, s); break;
        case 19: launch_a<3>(nc, w, x, y, n_in, n_out, s); break;
        case 20: launch_a<4>(nc, w, x, y, n_in, n_out, s); break;
        case 21: launch_b_tab(nc, w, x, y, n_in, n_out, s); break;
        case 22: launch_b<2>(nc, w, x, y, n_in, n_out, s); break;
        case 23: launch_b<3>(nc, w, x, y, n_in, n_out, s); break;
        case 24: launch_b<4>(nc, w, x, y, n_in, n_out, s); break;
        default: kq_launch_slice<23>(w, x, y, n_in, n_out, nc, s, nullptr, nullptr, 0); break;   // production dispatch
    }
}
const char* kVarName[] = {"prod", "R1u3", "R2u2", "R2u3", "R4u2", "R4u3", "R1u5", "R2u5", "W2", "W4", "W8", "U1", "U2", "U3", "U4", "U5", "U6", "Atab", "A2", "A3", "A4", "Btab", "B2", "B3", "B4", "PROD2"};
constexpr int kNVar = 26;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// 64 launches over successive slices of the arena in a graph -> us per launch
double time_variant(int v, int nc, uint8_t* arena, size_t arena_bytes, const Q81* x, float* y, int n_in, int n_out) {
    const size_t slice = (size_t) n_out * (n_in / 256) * 136;
    const size_t span = (arena_bytes / slice) * slice;
    const int launches = 64;
    hipStream_t s;
    CKB(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipGraph_t g;
    CKB(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < launches; ++i) launch_variant(v, nc, arena + ((size_t) i * slice) % span, x, y, n_in, n_out, s);
    CKB(hipStreamEndCapture(s, &g));
    hipGraphExec_t ex;
    CKB(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) CKB(hipGraphLaunch(ex, s));
    CKB(hipStreamSynchronize(s));
    const int reps = 20;
    const double t0 = now_s();
    for (int i = 0; i < reps; ++i) CKB(hipGraphLaunch(ex, s));
    CKB(hipStreamSynchronize(s));
    const double dt = (now_s() - t0) / reps / launches;
    CKB(hipGraphExecDestroy(ex));
    CKB(hipGraphDestroy(g));
    CKB(hipStreamDestroy(s));
    return dt * 1e6;
}

}  // namespace
}  // namespace strata::kernels

int main(int argc, char** argv) {
    using namespace strata::kernels;
    size_t fr = 0, tot = 0;
    CKB(hipMemGetInfo(&fr, &tot));
    std::printf("free VRAM %.2f GiB\n", fr / 1073741824.0);
    const size_t arena_bytes = fr > (1200ull << 20) ? (512ull << 20) : (256ull << 20);
    std::vector<uint8_t> hw(arena_bytes);
    uint64_t st = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < arena_bytes; i += 8) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const uint64_t z = st ^ (st >> 29);
        std::memcpy(&hw[i], &z, 8);
    }
    for (size_t i = 0; i + 136 <= arena_bytes; i += 136) {   // sane block scale d (half 0.0625..), the rest random
        hw[i] = 0x00;
        hw[i + 1] = 0x2c;
    }
    uint8_t* arena = nullptr;
    CKB(hipMalloc(&arena, arena_bytes));
    CKB(hipMemcpy(arena, hw.data(), arena_bytes, hipMemcpyHostToDevice));
    hw.clear();
    hw.shrink_to_fit();
    const int max_nin = 6144, max_nc = 8;
    std::vector<uint8_t> hx((size_t) max_nc * (max_nin / 32) * 36);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (uint8_t) (i * 2654435761u >> 13);
    for (size_t b = 0; b + 36 <= hx.size(); b += 36) { hx[b] = 0x66; hx[b + 1] = 0x20; hx[b + 2] = 0x00; hx[b + 3] = 0x00; }
    Q81* x = nullptr;
    float* y = nullptr;
    float* y2 = nullptr;
    CKB(hipMalloc(&x, hx.size()));
    CKB(hipMemcpy(x, hx.data(), hx.size(), hipMemcpyHostToDevice));
    CKB(hipMalloc(&y, (size_t) max_nc * 250000 * 4));
    CKB(hipMalloc(&y2, (size_t) max_nc * 250000 * 4));

    // 1. the variants give the production kernel's bits
    std::printf("\n== correctness (bitwise vs production), n_in 2560, n_out 10243 (a ragged tail)\n");
    for (int nc = 1; nc <= 8; ++nc) {
        const int n_in = 2560, n_out = 10243;
        std::vector<float> ref((size_t) nc * n_out), got((size_t) nc * n_out);
        launch_variant(0, nc, arena, x, y, n_in, n_out, nullptr);
        CKB(hipDeviceSynchronize());
        CKB(hipMemcpy(ref.data(), y, ref.size() * 4, hipMemcpyDeviceToHost));
        std::printf("nc=%d:", nc);
        for (int v = 1; v < kNVar; ++v) {
            CKB(hipMemset(y, 0xff, (size_t) nc * n_out * 4));
            launch_variant(v, nc, arena, x, y, n_in, n_out, nullptr);
            CKB(hipDeviceSynchronize());
            CKB(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost));
            if (v < 8 || v >= 11) {
                std::printf(" %s=%s", kVarName[v], std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0 ? "same" : "DIFF");
            } else {
                double maxrel = 0, maxabs = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    maxabs = std::max(maxabs, (double) std::fabs(ref[i]));
                }
                for (size_t i = 0; i < ref.size(); ++i) maxrel = std::max(maxrel, std::fabs((double) ref[i] - got[i]) / (maxabs + 1e-30));
                std::printf(" %s=maxdiff/maxabs %.2e", kVarName[v], maxrel);
            }
        }
        std::printf("\n");
    }

    struct Shape { const char* name; int n_in, n_out; };
    const Shape shapes[] = {{"qkv  2560->10240", 2560, 10240}, {"z    2560->6144 ", 2560, 6144},
                            {"out  6144->2560 ", 6144, 2560}, {"head 2560->237000", 2560, 237000}};
    const std::string only = argc > 1 ? argv[1] : "";
    std::vector<int> sel;
    if (argc > 2) { std::string t = argv[2]; size_t pos = 0; while (pos < t.size()) { size_t c = t.find(',', pos); if (c == std::string::npos) c = t.size(); sel.push_back(std::atoi(t.substr(pos, c - pos).c_str())); pos = c + 1; } }
    else for (int v = 0; v < kNVar; ++v) sel.push_back(v);
    std::printf("\n== us per launch (weights GB/s), 64 launches per graph\n");
    for (const Shape& sh : shapes) {
        if (!only.empty() && std::string(sh.name).find(only) == std::string::npos) continue;
        const double mb = (double) sh.n_out * (sh.n_in / 256) * 136 / 1e6;
        std::printf("-- %s  (%.1f MB of weights)\n%-4s", sh.name, mb, "NC");
        for (int v : sel) std::printf(" %-15s", kVarName[v]);
        std::printf("\n");
        for (int nc : {1, 2, 3, 4, 5, 6, 8}) {
            std::printf("%-4d", nc);
            for (int v : sel) {
                const double us = time_variant(v, nc, arena, arena_bytes, x, y, sh.n_in, sh.n_out);
                std::printf(" %6.1f(%5.1f)  ", us, mb / us * 1e3);
            }
            std::printf("\n");
        }
    }
    return 0;
}
