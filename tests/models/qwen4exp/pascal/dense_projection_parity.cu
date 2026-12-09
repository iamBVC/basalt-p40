#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/q8_mma.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace k = basalt::kernels;

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}

template <typename T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t size) { check(cudaMallocManaged(&p, size * sizeof(T))); }
    ~Buffer() { check(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

float bf16(uint16_t x) { return std::bit_cast<float>((uint32_t) x << 16); }
uint16_t bf16(float x) { return std::bit_cast<uint16_t>(__float2bfloat16(x)); }

bool near(float actual, double expected, const char* operation) {
    if (std::abs(actual - expected) < 3e-5) return true;
    std::fprintf(stderr, "%s: %.8g vs %.8g\n", operation, actual, expected);
    return false;
}

bool packed_i8_projections(std::mt19937& rng) {
    namespace i8 = basalt::prefill::i8;
    constexpr int width = 256, rows = 128, tokens = 19, stride = rows + 2;
    Buffer<int8_t> x(i8::plane_bytes(tokens, width)), w(i8::plane_bytes(rows, width));
    Buffer<float> y0(tokens * stride), y1(tokens * stride);
    Buffer<uint16_t> y16(tokens * stride);
    auto* a_scale = i8::plane_scales(x.p, tokens, width);
    auto* w_scale = i8::plane_scales(w.p, rows, width);
    for (int i = 0; i < tokens * width; ++i) x.p[i] = (int) (rng() % 129) - 64;
    for (int i = 0; i < rows * width; ++i) w.p[i] = (int) (rng() % 129) - 64;
    for (int i = 0; i < tokens; ++i) a_scale[i] = (i % 7 + 1) / 128.0f;
    for (int i = 0; i < rows; ++i) w_scale[i] = (i % 17 + 1) / 512.0f;
    i8::Segment segs[] = {{w.p, rows, y0.p, stride}, {w.p, rows, y1.p, stride, w_scale}};
    i8::gemm_segmented(segs, 2, width, x.p, tokens, i8::Epilogue::Store, nullptr);
    i8::gemm_segmented(segs, 2, width, x.p, tokens, i8::Epilogue::Add, nullptr);
    const i8::Segment seg{w.p, rows, y16.p, stride};
    i8::gemm_segmented(&seg, 1, width, x.p, tokens, i8::Epilogue::StoreBF16, nullptr);
    check(cudaDeviceSynchronize());
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < rows; ++r) {
            int dot = 0;
            for (int i = 0; i < width; ++i) dot += (int) x.p[t * width + i] * w.p[r * width + i];
            const float ref = (float) dot * a_scale[t] * w_scale[r];
            if (y0.p[t * stride + r] != 2 * ref || y1.p[t * stride + r] != 2 * ref || y16.p[t * stride + r] != bf16(ref)) {
                std::fprintf(stderr, "INT8 packed projection differs at token %d row %d\n", t, r);
                return false;
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    constexpr int width = 1024, tokens = 3, heads = 32, rows = 17;
    std::mt19937 rng(219);
    std::uniform_real_distribution<float> value(-0.15f, 0.15f);
    Buffer<float> x(tokens * width), f32(rows * width), out(tokens * (rows + 2)), gate(tokens * heads),
                  beta(tokens * heads), dt(heads), ssm_a(heads);
    Buffer<uint16_t> x16(tokens * width), w(2 * heads * width), scales(rows * width / 32);
    Buffer<int8_t> codes(rows * width);
    for (int i = 0; i < tokens * width; ++i) {
        x.p[i] = value(rng);
        x16.p[i] = bf16(x.p[i]);
    }
    for (int i = 0; i < 2 * heads * width; ++i) w.p[i] = bf16(value(rng));
    for (int i = 0; i < rows * width; ++i) {
        f32.p[i] = value(rng);
        codes.p[i] = (int) (rng() % 129) - 64;
    }
    for (int i = 0; i < rows * width / 32; ++i)
        scales.p[i] = std::bit_cast<uint16_t>(__float2half(0.001f + std::abs(value(rng)) * 0.05f));
    for (int h = 0; h < heads; ++h) {
        dt.p[h] = value(rng);
        ssm_a.p[h] = value(rng);
    }

    k::bf16_rows_dot(x.p, w.p, out.p, tokens, rows, width, nullptr, true);
    check(cudaDeviceSynchronize());
    for (int t = 0; t < tokens; ++t) {
        for (int n = 0; n < rows; ++n) {
            double ref = 0.0;
            for (int i = 0; i < width; ++i) ref += (double) x.p[t * width + i] * bf16(w.p[n * width + i]);
            if (!near(out.p[t * rows + n], ref, "BF16 projection")) return 1;
        }
    }
    k::f32_rows_dot(x.p, f32.p, out.p, tokens, rows, width, nullptr);
    check(cudaDeviceSynchronize());
    for (int t = 0; t < tokens; ++t) {
        for (int n = 0; n < rows; ++n) {
            double ref = 0.0;
            for (int i = 0; i < width; ++i) ref += (double) x.p[t * width + i] * f32.p[n * width + i];
            if (!near(out.p[t * rows + n], ref, "FP32 projection")) return 1;
        }
    }
    for (bool rounded : {false, true}) {
        if (rounded) k::gdn_gating_proj(x16.p, w.p, dt.p, ssm_a.p, gate.p, beta.p, tokens, heads, width, nullptr);
        else k::gdn_gating_proj(x.p, w.p, dt.p, ssm_a.p, gate.p, beta.p, tokens, heads, width, nullptr);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < heads; ++h) {
                double a = dt.p[h], b = 0.0;
                for (int i = 0; i < width; ++i) {
                    const double v = rounded ? bf16(x16.p[t * width + i]) : x.p[t * width + i];
                    a += v * bf16(w.p[h * width + i]);
                    b += v * bf16(w.p[(heads + h) * width + i]);
                }
                if (!near(gate.p[t * heads + h], std::log1p(std::exp(a)) * ssm_a.p[h], "GDN gate") ||
                    !near(beta.p[t * heads + h], 1.0 / (1.0 + std::exp(-b)), "GDN beta")) return 1;
            }
        }
    }

    for (int n_rows : {16, rows}) {
        const k::q8mma::Seg seg{reinterpret_cast<const uint8_t*>(codes.p), reinterpret_cast<const uint8_t*>(scales.p),
                                n_rows, out.p, rows + 2};
        k::q8mma::run(k::q8mma::Table::Split, &seg, 1, width, x16.p, tokens, nullptr);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < tokens; ++t) {
            for (int n = 0; n < n_rows; ++n) {
                double ref = 0.0;
                for (int i = 0; i < width; ++i) {
                    const float scale = __half2float(std::bit_cast<__half>(scales.p[(n * width + i) / 32]));
                    const float wgt = codes.p[n * width + i] * scale;
                    ref += (double) bf16(x16.p[t * width + i]) * (n_rows == 16 ? wgt : bf16(bf16(wgt)));
                }
                if (!near(out.p[t * (rows + 2) + n], ref, "Q8 projection")) return 1;
            }
        }
    }
    if (!packed_i8_projections(rng)) return 1;
    std::puts("FP32, BF16, Q8, GDN and packed INT8 projections match CPU");
}
