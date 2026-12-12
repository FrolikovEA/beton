// roof.cpp - how much VRAM read bandwidth does a gfx1200 (RX 9060 XT) really give?  Standalone HIP bench.
//  Part A: grid-stride streaming read of a big buffer, 4/8/16 B per lane, 1..8 loads in flight, plain / non-temporal.
//  Part B: the shape of our dense GEMV: one wave per matrix row (rows of RB bytes), 8 waves per block, the slice of the
//          matrix being a different one on every launch (64 launches in a HIP graph, like a decode window).
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        hipError_t e_ = (x);                                                                    \
        if (e_ != hipSuccess) {                                                                 \
            std::printf("HIP error %s at line %d: %s\n", #x, __LINE__, hipGetErrorString(e_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

typedef unsigned int u32x1;
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

template <int VEC> struct VT;
template <> struct VT<4> { using T = u32x1; };
template <> struct VT<8> { using T = u32x2; };
template <> struct VT<16> { using T = u32x4; };

__device__ __forceinline__ uint32_t fold(u32x1 v) { return v; }
__device__ __forceinline__ uint32_t fold(u32x2 v) { return v.x ^ v.y; }
__device__ __forceinline__ uint32_t fold(u32x4 v) { return v.x ^ v.y ^ v.z ^ v.w; }

template <typename T, bool NT> __device__ __forceinline__ T ld(const T* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

template <int VEC, int UNR, bool NT>
__global__ void __launch_bounds__(256) stream_kernel(const typename VT<VEC>::T* __restrict__ p, size_t n, uint32_t* sink) {
    using T = typename VT<VEC>::T;
    const size_t tid = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    uint32_t acc = 0;
    size_t i = tid;
    for (; i + (UNR - 1) * stride < n; i += UNR * stride) {
        T v[UNR];
#pragma unroll
        for (int u = 0; u < UNR; ++u) v[u] = ld<T, NT>(p + i + u * stride);
#pragma unroll
        for (int u = 0; u < UNR; ++u) acc ^= fold(v[u]);
    }
    for (; i < n; i += stride) acc ^= fold(p[i]);
    if (acc == 0x12345678u) sink[0] = acc;
}

// one wave per row; the lanes read consecutive VEC-byte pieces, UNR pieces per lane in flight
template <int VEC, int UNR, bool NT>
__global__ void __launch_bounds__(256) rows_kernel(const uint8_t* __restrict__ w, int nrows, int RB, uint32_t* sink) {
    using T = typename VT<VEC>::T;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const uint8_t* r = w + (size_t) row * RB;
    constexpr int step = 32 * VEC;
    uint32_t acc = 0;
    for (int off = lane * VEC; off < RB; off += step * UNR) {
        T v[UNR];
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int o = off + u * step;
            v[u] = (o + VEC <= RB) ? ld<T, NT>(reinterpret_cast<const T*>(r + o)) : T{};
        }
#pragma unroll
        for (int u = 0; u < UNR; ++u) acc ^= fold(v[u]);
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) acc ^= __shfl_xor((int) acc, m);
    if (acc == 0x12345678u && lane == 0) sink[0] = acc;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Arena { uint8_t* p; size_t bytes; uint32_t* sink; };

template <int VEC, int UNR, bool NT> double run_stream(const Arena& a, size_t bytes, int blocks) {
    using T = typename VT<VEC>::T;
    const size_t n = bytes / sizeof(T);
    for (int i = 0; i < 3; ++i) stream_kernel<VEC, UNR, NT><<<blocks, 256>>>((const T*) a.p, n, a.sink);
    CK(hipDeviceSynchronize());
    const int reps = 20;
    const double t0 = now_s();
    for (int i = 0; i < reps; ++i) stream_kernel<VEC, UNR, NT><<<blocks, 256>>>((const T*) a.p, n, a.sink);
    CK(hipDeviceSynchronize());
    const double dt = (now_s() - t0) / reps;
    return (double) bytes / dt / 1e9;
}

// 64 launches of rows_kernel over successive slices of the arena, as a graph; returns {us per launch, GB/s}
template <int VEC, int UNR, bool NT> std::pair<double, double> run_rows(const Arena& a, int RB, int nrows) {
    const size_t slice = (size_t) RB * nrows;
    const int launches = 64;
    const size_t span = (a.bytes / slice) * slice;   // whole slices only
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipGraph_t g;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < launches; ++i) {
        const size_t off = ((size_t) i * slice) % span;
        rows_kernel<VEC, UNR, NT><<<(nrows + 7) / 8, 256, 0, s>>>(a.p + off, nrows, RB, a.sink);
    }
    CK(hipStreamEndCapture(s, &g));
    hipGraphExec_t ex;
    CK(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) CK(hipGraphLaunch(ex, s));
    CK(hipStreamSynchronize(s));
    const int reps = 30;
    const double t0 = now_s();
    for (int i = 0; i < reps; ++i) CK(hipGraphLaunch(ex, s));
    CK(hipStreamSynchronize(s));
    const double dt = (now_s() - t0) / reps / launches;
    CK(hipGraphExecDestroy(ex));
    CK(hipGraphDestroy(g));
    CK(hipStreamDestroy(s));
    return {dt * 1e6, (double) slice / dt / 1e9};
}

int main(int argc, char** argv) {
    size_t fr = 0, tot = 0;
    CK(hipMemGetInfo(&fr, &tot));
    hipDeviceProp_t pr;
    CK(hipGetDeviceProperties(&pr, 0));
    std::printf("%s  arch %s  CUs %d  VRAM free %.2f / %.2f GiB  memclk %d kHz bus %d bit  L2 %d KiB\n", pr.name,
                pr.gcnArchName, pr.multiProcessorCount, fr / 1073741824.0, tot / 1073741824.0, pr.memoryClockRate,
                pr.memoryBusWidth, pr.l2CacheSize / 1024);
    size_t bytes = 512ull << 20;
    if (fr < bytes + (400ull << 20)) bytes = 256ull << 20;
    if (fr < bytes + (400ull << 20)) { std::printf("not enough free VRAM (%zu MiB), stop\n", fr >> 20); return 1; }
    Arena a{};
    a.bytes = bytes;
    CK(hipMalloc(&a.p, bytes));
    CK(hipMalloc(&a.sink, 64));
    CK(hipMemset(a.p, 0x5a, bytes));
    CK(hipMemset(a.sink, 0, 64));
    CK(hipDeviceSynchronize());
    const int cus = pr.multiProcessorCount;
    const std::string which = argc > 1 ? argv[1] : "ab";

    if (which.find('a') != std::string::npos) {
        std::printf("\n== A: grid-stride streaming read of %zu MiB (GB/s)\n", bytes >> 20);
        std::printf("%-6s %-4s %-3s", "VEC", "NT", "UNR");
        const int mult[] = {2, 4, 8, 16};
        for (int m : mult) std::printf(" %7s", (std::string("blk") + std::to_string(m * cus)).c_str());
        std::printf("\n");
#define A_ROW(VEC, UNR, NT)                                                                       \
    do {                                                                                          \
        std::printf("%-6d %-4d %-3d", VEC, (int) NT, UNR);                                        \
        for (int m : mult) std::printf(" %7.1f", run_stream<VEC, UNR, NT>(a, bytes, m * cus));    \
        std::printf("\n");                                                                        \
    } while (0)
        A_ROW(4, 1, false); A_ROW(4, 2, false); A_ROW(4, 4, false); A_ROW(4, 8, false);
        A_ROW(8, 1, false); A_ROW(8, 2, false); A_ROW(8, 4, false);
        A_ROW(16, 1, false); A_ROW(16, 2, false); A_ROW(16, 4, false); A_ROW(16, 8, false);
        A_ROW(16, 2, true); A_ROW(16, 4, true);
        A_ROW(4, 4, true);
#undef A_ROW
    }
    if (which.find('b') != std::string::npos) {
        struct Shape { const char* name; int RB, nrows; };
        // IQ4_XS rows: n_in/256 * 136 B.  qkv 2560 -> 1360 B; ssm_out 6144 -> 3264 B; attn_gate 2560 -> 1360 B; head 2560
        const Shape shapes[] = {{"qkv   13.9MB (RB1360 x10240)", 1360, 10240}, {"z     8.4MB  (RB1360 x6144)", 1360, 6144},
                                {"out   8.4MB  (RB3264 x2560)", 3264, 2560}, {"hc    3.4MB  (RB1360 x2560)", 1360, 2560},
                                {"head  322MB  (RB1360 x237000)", 1360, 237000}};
        std::printf("\n== B: wave-per-row matrix read, 64 launches/graph (us per launch | GB/s)\n");
        std::printf("%-32s", "shape");
        std::printf(" %-14s %-14s %-14s %-14s %-14s %-14s\n", "4B u1", "4B u3", "4B u5", "8B u2", "16B u1", "16B u2");
        for (const Shape& s : shapes) {
            std::printf("%-32s", s.name);
            auto pr1 = run_rows<4, 1, false>(a, s.RB, s.nrows);
            auto pr3 = run_rows<4, 3, false>(a, s.RB, s.nrows);
            auto pr5 = run_rows<4, 5, false>(a, s.RB, s.nrows);
            auto p82 = run_rows<8, 2, false>(a, s.RB, s.nrows);
            auto p161 = run_rows<16, 1, false>(a, s.RB, s.nrows);
            auto p162 = run_rows<16, 2, false>(a, s.RB, s.nrows);
            std::printf(" %6.1f|%-7.1f %6.1f|%-7.1f %6.1f|%-7.1f %6.1f|%-7.1f %6.1f|%-7.1f %6.1f|%-7.1f\n", pr1.first,
                        pr1.second, pr3.first, pr3.second, pr5.first, pr5.second, p82.first, p82.second, p161.first,
                        p161.second, p162.first, p162.second);
        }
    }
    CK(hipFree(a.p));
    CK(hipFree(a.sink));
    return 0;
}
