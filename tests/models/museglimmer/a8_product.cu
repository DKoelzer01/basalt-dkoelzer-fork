// tests/models/museglimmer/a8_product.cu - (fork) an older card's prompt products, A16 (the planes as bf16 or, on Turing, f16
// rows through cuBLAS) against A8 (the planes as ggml NVFP4 blocks, the input as q8_1, llama.cpp's MMQ on the int8 tensor
// cores): Muse Glimmer's layer shapes, random NVFP4 weights, 2048 rows. Prints the relative rms difference of A8 to A16
// and each product's time; a layer's four products give the card's prompt rate for its layers.
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace mq = basalt::prefill::mmq;
namespace np = basalt::kernels::nvfp4p;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("cuda: %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const int T = argc > 1 ? std::atoi(argv[1]) : 2048;
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const bool f16 = major * 10 + minor < 80;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("%s sm_%d%d, %d rows, A16 as %s\n", prop.name, major, minor, T, f16 ? "f16" : "bf16");
    struct Shape { const char* name; int64_t rows, K; } shapes[] = {
        {"qgkv", 8704, 6656}, {"o", 6656, 4096}, {"gate", 19968, 6656}, {"up", 19968, 6656}, {"down", 6656, 19968}};
    std::mt19937 rng(7);
    cublasHandle_t h;
    cublasCreate(&h);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    const size_t kBlk = 32u << 20;
    void *wblk, *ws, *q8;
    CK(cudaMalloc(&wblk, kBlk + 4096));
    CK(cudaMalloc(&ws, 32u << 20));
    cublasSetWorkspace(h, ws, 32u << 20);
    CK(cudaMalloc(&q8, mq::q8_bytes(T, 19968)));
    int32_t *ids, *bounds;
    CK(cudaMalloc(&ids, T * 4));
    CK(cudaMalloc(&bounds, 8));
    float *xs, *zero, *scale;
    CK(cudaMalloc(&xs, (size_t) T * 2048 * 4));
    CK(cudaMalloc(&zero, 4));
    CK(cudaMalloc(&scale, 4));
    const float zf = 0.f, sf = 0.0123f;
    cudaMemcpy(zero, &zf, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(scale, &sf, 4, cudaMemcpyHostToDevice);
    mq::Context ctx;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    double t16_all = 0, t8_all = 0;
    bool ok = true;
    for (const Shape& s : shapes) {
        const size_t wb = np::bytes(s.rows, s.K);
        std::vector<uint8_t> hw(wb);
        std::uniform_int_distribution<int> code(0, 255), sc(0x28, 0x40);
        for (size_t i = 0; i < (size_t) s.rows * s.K / 2; ++i) hw[i] = (uint8_t) code(rng);
        for (size_t i = (size_t) s.rows * s.K / 2; i < wb; ++i) hw[i] = (uint8_t) sc(rng);
        std::vector<uint16_t> ha((size_t) T * s.K);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : ha) { const __nv_bfloat16 b = __float2bfloat16(nd(rng)); v = *reinterpret_cast<const uint16_t*>(&b); }
        uint8_t* w;
        uint16_t *act, *act16;
        float *y16, *y8;
        CK(cudaMalloc(&w, wb));
        CK(cudaMalloc(&act, ha.size() * 2));
        CK(cudaMalloc(&act16, ha.size() * 2));
        CK(cudaMalloc(&y16, (size_t) T * s.rows * 4));
        CK(cudaMalloc(&y8, (size_t) T * s.rows * 4));
        cudaMemcpy(w, hw.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(act, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(act16, act, ha.size() * 2, cudaMemcpyDeviceToDevice);
        if (f16) mg::bf16_to_f16(act16, (int64_t) ha.size(), nullptr);
        auto a16 = [&] {
            const int64_t blk = std::max<int64_t>(128, (int64_t) kBlk / (s.K * 2) / 128 * 128);
            for (int64_t b = 0; b < s.rows; b += blk) {
                const int64_t nb = std::min(blk, s.rows - b);
                if (f16) mg::planes_f16_rows(w, s.rows, s.K, b, nb, (uint16_t*) wblk, nullptr);
                else mg::planes_bf16_rows(w, s.rows, s.K, b, nb, (uint16_t*) wblk, nullptr);
                const cudaDataType_t t = f16 ? CUDA_R_16F : CUDA_R_16BF;
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) nb, T, (int) s.K, scale, wblk, t, (int) s.K, act16, t, (int) s.K, zero,
                             y16 + b, CUDA_R_32F, (int) s.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
        };
        auto a8 = [&] {
            const size_t bs = (mq::q8_bytes(1, 512) - mq::q8_bytes(1, 0)) / 4;
            mg::iota_rows(ids, bounds, T, nullptr);
            for (int64_t c0 = 0; c0 < s.K; c0 += 2048) {
                const int64_t cs = std::min<int64_t>(2048, s.K - c0);
                mg::bf16_cols_f32(act, s.K, T, c0, cs, xs, nullptr);
                mq::quantize(xs, nullptr, (uint8_t*) q8 + (size_t) (c0 / 128) * T * bs, 40, cs, cs, T, nullptr);
            }
            const int64_t rb = s.K / 64 * 36;
            const int64_t blk = std::max<int64_t>(128, ((int64_t) kBlk - 256) / rb / 128 * 128);
            for (int64_t b = 0; b < s.rows; b += blk) {
                const int64_t nb = std::min(blk, s.rows - b);
                mg::planes_nvfp4_rows(w, s.rows, s.K, b, nb, wblk, nullptr);
                mq::Product p;
                p.w = wblk, p.type = 40, p.w_rows = nb, p.w_cols = s.K, p.expert_bytes = (size_t) (nb * rb), p.n = 1;
                p.xq = q8, p.bounds = bounds, p.ids = ids, p.total_rows = T, p.max_rows = T, p.dst = y8 + b, p.ld_dst = s.rows;
                ctx.run(p, nullptr);
            }
            mg::scale_cols(y8, s.rows, T, s.rows, scale, nullptr);
        };
        // warm (tiles loaded), then timed
        const int64_t blk8 = std::max<int64_t>(128, ((int64_t) kBlk - 256) / (s.K / 64 * 36) / 128 * 128);
        mq::load(40, std::min(blk8, s.rows));
        if (s.rows % blk8) mq::load(40, s.rows % blk8);
        a16(); a8();
        CK(cudaDeviceSynchronize());
        const int reps = 3;
        cudaEventRecord(e0);
        for (int i = 0; i < reps; ++i) a16();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms16 = 0;
        cudaEventElapsedTime(&ms16, e0, e1);
        cudaEventRecord(e0);
        for (int i = 0; i < reps; ++i) a8();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms8 = 0;
        cudaEventElapsedTime(&ms8, e0, e1);
        CK(cudaGetLastError());
        ms16 /= reps, ms8 /= reps;
        std::vector<float> h16((size_t) T * s.rows), h8(h16.size());
        cudaMemcpy(h16.data(), y16, h16.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h8.data(), y8, h8.size() * 4, cudaMemcpyDeviceToHost);
        double se = 0, sr = 0;
        for (size_t i = 0; i < h16.size(); ++i) {
            const double d = (double) h8[i] - h16[i];
            se += d * d, sr += (double) h16[i] * h16[i];
        }
        const double rel = std::sqrt(se / std::max(sr, 1e-30));
        const double fl = 2.0 * T * s.rows * s.K;
        std::printf("%-5s %6lldx%-6lld A16 %7.2f ms (%5.1f TFLOP/s)  A8 %7.2f ms (%5.1f TOP/s)  A8 vs A16 rel rms %.3g\n", s.name,
                    (long long) s.rows, (long long) s.K, ms16, fl / ms16 / 1e9, ms8, fl / ms8 / 1e9, rel);
        if (!(rel < 0.05) || !std::isfinite(rel)) ok = false;
        t16_all += ms16, t8_all += ms8;
        cudaFree(w); cudaFree(act); cudaFree(act16); cudaFree(y16); cudaFree(y8);
    }
    std::printf("a layer's products: A16 %.1f ms, A8 %.1f ms (%.2fx); 17 layers at %d rows: A16 %.0f tok/s, A8 %.0f tok/s (products alone)\n",
                t16_all, t8_all, t16_all / t8_all, T, T / (17 * t16_all / 1e3), T / (17 * t8_all / 1e3));
    std::printf("%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
