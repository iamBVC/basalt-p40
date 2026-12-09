#include "basalt/kernels/mhc.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}
}  // namespace

int main() {
    constexpr int width = 2048, flat = width * k::kHcMult, max_tokens = 517;
    k::HcArgs args;
    args.n_embd = width;
    std::mt19937 rng(9571);
    std::uniform_real_distribution<float> random(-0.2f, 0.2f);
    const auto init = [&](size_t n) {
        float* device = nullptr;
        std::vector<float> values(n);
        for (auto& value : values) value = random(rng);
        check(cudaMalloc(&device, n * sizeof(float)));
        check(cudaMemcpy(device, values.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        return device;
    };
    float* x = init(max_tokens * flat);
    float* weights = init(k::kHcCoef * flat);
    float* scale = init(3);
    float* base = init(k::kHcCoef);
    float *work = nullptr, *out = nullptr;
    check(cudaMalloc(&work, k::hc_mixes_workspace_floats(max_tokens) * sizeof(float)));
    check(cudaMalloc(&out, max_tokens * k::kHcCoef * sizeof(float)));
    bool match = true;
    for (int tokens : {129, max_tokens}) {
        std::vector<float> reference(tokens * k::kHcCoef), tiled(reference.size());
        k::hc_mixes(x, weights, scale, base, tokens, args, work, out, nullptr);
        check(cudaMemcpy(reference.data(), out, reference.size() * sizeof(float), cudaMemcpyDeviceToHost));
        k::hc_mixes_prompt(x, weights, scale, base, tokens, args, work, out, nullptr);
        check(cudaMemcpy(tiled.data(), out, tiled.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float error = 0.0f;
        for (size_t i = 0; i < tiled.size(); ++i) {
            const float delta = std::abs(tiled[i] - reference[i]);
            match &= std::isfinite(delta);
            error = std::max(error, delta);
        }
        std::printf("mHC prompt, %d tokens: max abs error %.3g\n", tokens, error);
        match &= error < 2e-5f;
    }
    for (float* buffer : {out, work, base, scale, weights, x}) check(cudaFree(buffer));
    return match ? 0 : 1;
}
