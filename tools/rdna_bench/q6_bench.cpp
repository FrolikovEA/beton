#include "../../engine/src/kernels/cuda/rdna_mmvq.cu"
#include <chrono>
#include <cstring>
#include <vector>
namespace strata::kernels::hip_unsloth {
bool hip_unsloth_dp4a_mmvq(int, const void*, const void*, float*, int, int, int, float, void*) { return false; }
bool hip_unsloth_wmma_q80_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
}
namespace strata::kernels {
namespace {
int g_fmt = 14;
#define CKB(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP error %s line %d: %s\n", #x, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)
template <int UNR> void launch_u3(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
#define PU(N) case N: rdna_kq_kernel<21, N, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); break;
    switch (nc) { PU(1) PU(2) PU(3) PU(4) PU(5) PU(6) PU(7) default: rdna_kq_kernel<21, 8, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); }
#undef PU
}
template <int UNR> void launch_u(int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    if (g_fmt == 21) { launch_u3<UNR>(nc, w, x, y, n_in, n_out, s); return; }
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
#define PU(N) case N: rdna_q6k_kernel<N, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); break;
    switch (nc) { PU(1) PU(2) PU(3) PU(4) PU(5) PU(6) PU(7) default: rdna_q6k_kernel<8, UNR><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); }
#undef PU
}
void launch_v(int v, int nc, const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    if (v == 0 && g_fmt == 21) {
#define PD(N) case N: rdna_kq_kernel<21, N><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); break;
        switch (nc) { PD(1) PD(2) PD(3) PD(4) PD(5) PD(6) PD(7) default: rdna_kq_kernel<21, 8><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); }
#undef PD
        return;
    }
    if (v == 0) {   // production default
#define PD(N) case N: rdna_q6k_kernel<N><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); break;
        switch (nc) { PD(1) PD(2) PD(3) PD(4) PD(5) PD(6) PD(7) default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, nullptr, nullptr, 0); }
#undef PD
        return;
    }
    switch (v) { case 1: launch_u<1>(nc, w, x, y, n_in, n_out, s); break; case 2: launch_u<2>(nc, w, x, y, n_in, n_out, s); break;
        case 3: launch_u<3>(nc, w, x, y, n_in, n_out, s); break; case 4: launch_u<4>(nc, w, x, y, n_in, n_out, s); break;
        case 5: launch_u<5>(nc, w, x, y, n_in, n_out, s); break; default: launch_u<6>(nc, w, x, y, n_in, n_out, s); }
}
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double time_v(int v, int nc, uint8_t* arena, size_t ab, const Q81* x, float* y, int n_in, int n_out) {
    const size_t slice = (size_t) n_out * (n_in / 256) * (g_fmt == 21 ? 110 : 210), span = (ab / slice) * slice;
    hipStream_t s; CKB(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipGraph_t g; CKB(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < 64; ++i) launch_v(v, nc, arena + ((size_t) i * slice) % span, x, y, n_in, n_out, s);
    CKB(hipStreamEndCapture(s, &g)); hipGraphExec_t ex; CKB(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) CKB(hipGraphLaunch(ex, s)); CKB(hipStreamSynchronize(s));
    const double t0 = now_s(); for (int i = 0; i < 20; ++i) CKB(hipGraphLaunch(ex, s)); CKB(hipStreamSynchronize(s));
    const double dt = (now_s() - t0) / 20 / 64;
    CKB(hipGraphExecDestroy(ex)); CKB(hipGraphDestroy(g)); CKB(hipStreamDestroy(s)); return dt * 1e6;
}
}}
int main() {
    using namespace strata::kernels;
    const size_t ab = 512ull << 20; std::vector<uint8_t> hw(ab); uint64_t st = 88172645463325252ull;
    for (size_t i = 0; i < ab; i += 8) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; std::memcpy(&hw[i], &st, 8); }
    for (size_t i = 0; i + 210 <= ab; i += 210) { hw[i + 208] = 0x00; hw[i + 209] = 0x2c; }
    uint8_t* arena; CKB(hipMalloc(&arena, ab)); CKB(hipMemcpy(arena, hw.data(), ab, hipMemcpyHostToDevice));
    std::vector<uint8_t> hx((size_t) 8 * 192 * 36); for (size_t i = 0; i < hx.size(); ++i) hx[i] = (uint8_t) (i * 2654435761u >> 13);
    for (size_t b = 0; b + 36 <= hx.size(); b += 36) { hx[b] = 0x66; hx[b + 1] = 0x20; hx[b + 2] = 0; hx[b + 3] = 0; }
    Q81* x; float *y, *yr; CKB(hipMalloc(&x, hx.size())); CKB(hipMemcpy(x, hx.data(), hx.size(), hipMemcpyHostToDevice));
    CKB(hipMalloc(&y, 8 * 20000 * 4)); CKB(hipMalloc(&yr, 8 * 20000 * 4));
    // bitwise check of every UNR against the production default
    for (int nc = 1; nc <= 8; ++nc) {
        const int n_in = 2560, n_out = 6147; std::vector<float> ref(nc * n_out), got(nc * n_out);
        launch_v(0, nc, arena, x, y, n_in, n_out, nullptr); CKB(hipDeviceSynchronize()); CKB(hipMemcpy(ref.data(), y, ref.size() * 4, hipMemcpyDeviceToHost));
        std::printf("nc=%d:", nc);
        for (int v = 1; v <= 6; ++v) { CKB(hipMemset(y, 0xff, nc * n_out * 4)); launch_v(v, nc, arena, x, y, n_in, n_out, nullptr); CKB(hipDeviceSynchronize());
            CKB(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost)); std::printf(" U%d=%s", v, std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0 ? "same" : "DIFF"); }
        std::printf("\n");
    }
    for (int f_ : {14, 21}) { g_fmt = f_;
    std::printf("\n######## FMT %d (%s)\n", g_fmt, g_fmt == 21 ? "IQ3_S" : "Q6_K");
    if (g_fmt == 21) {
        for (int nc = 1; nc <= 8; ++nc) {
            const int n_in = 2560, n_out = 6147; std::vector<float> ref(nc * n_out), got(nc * n_out);
            launch_v(0, nc, arena, x, y, n_in, n_out, nullptr); CKB(hipDeviceSynchronize()); CKB(hipMemcpy(ref.data(), y, ref.size() * 4, hipMemcpyDeviceToHost));
            std::printf("nc=%d:", nc);
            for (int v = 1; v <= 6; ++v) { CKB(hipMemset(y, 0xff, nc * n_out * 4)); launch_v(v, nc, arena, x, y, n_in, n_out, nullptr); CKB(hipDeviceSynchronize());
                CKB(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost)); std::printf(" U%d=%s", v, std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0 ? "same" : "DIFF"); }
            std::printf("\n");
        }
    }
    struct Sh { const char* n; int n_in, n_out; } shapes[] = {{"gate  2560->6144", 2560, 6144}, {"ssm_out 6144->2560", 6144, 2560}, {"attn_out 4096->2560", 4096, 2560}};
    for (const Sh& sh : shapes) {
        std::printf("-- Q6_K %s (%.1f MB)\nNC   prod        U1          U2          U3          U4          U5          U6\n", sh.n, (double) sh.n_out * (sh.n_in / 256) * (g_fmt == 21 ? 110 : 210) / 1e6);
        for (int nc : {1, 2, 3, 4, 5, 6, 8}) { std::printf("%-4d", nc);
            for (int v = 0; v <= 6; ++v) std::printf(" %8.1f   ", time_v(v, nc, arena, ab, x, y, sh.n_in, sh.n_out));
            std::printf("\n"); }
    }
    }
    return 0;
}
