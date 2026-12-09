#include "basalt/kernels/head_topk.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace head = basalt::kernels::head_topk;

void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(2);
}

template<typename T>
T* upload(const std::vector<T>& data) {
    T* dev;
    check(cudaMalloc(&dev, data.size() * sizeof(T)));
    check(cudaMemcpy(dev, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

void parity(int rows, int columns, int block, int per, bool mapped) {
    constexpr int stride = 2 + 2 * head::kTop + 1;
    const int input_rows = (columns + per - 1) / per * block;
    std::mt19937 rng(3927);
    std::vector<int8_t> codes(size_t(rows) * head::kHidden);
    std::vector<int8_t> activations(size_t(input_rows) * head::kHidden);
    std::vector<uint16_t> bf16(activations.size());
    std::vector<float> scales(rows);
    std::vector<int32_t> ids(rows);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int i = 3; i < rows; i += 13) ids[i] = -1;
    for (auto& code : codes) code = int(rng() % 256) - 128;
    for (size_t i = 0; i < activations.size(); ++i) {
        activations[i] = i < size_t(head::kHidden) ? 0 : int(rng() % 25) - 12;
        bf16[i] = std::bit_cast<uint16_t>(__float2bfloat16(float(activations[i]) / 8.0f));
    }
    for (auto& scale : scales) scale = (rng() % 16 + 1) / 32.0f;
    std::vector<float> output(size_t(input_rows) * stride, 42.0f);
    auto* d_x = upload(bf16);
    auto* d_w = upload(codes);
    auto* d_sc = upload(scales);
    auto* d_ids = mapped ? upload(ids) : nullptr;
    auto* d_out = upload(output);
    void* scratch;
    check(cudaMalloc(&scratch, head::scratch_bytes(rows, columns)));
    head::run(d_x, columns, block, per, d_w, d_sc, d_ids, rows, d_out, stride, scratch, nullptr);
    check(cudaGetLastError());
    check(cudaMemcpy(output.data(), d_out, output.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<bool> written(input_rows);
    for (int c = 0; c < columns; ++c) {
        const int xr = (c / per) * block + (block - per) + c % per;
        written[xr] = true;
        std::vector<std::pair<double, int>> scored;
        const auto* x = activations.data() + size_t(xr) * head::kHidden;
        for (int p = 0; p < rows; ++p) {
            const int r = mapped ? ids[p] : p;
            if (r < 0) continue;
            double dot = 0;
            const auto* w = codes.data() + size_t(r) * head::kHidden;
            for (int i = 0; i < head::kHidden; ++i) dot += int(x[i]) * int(w[i]);
            scored.emplace_back(dot * scales[r] / 8.0, -r);
        }
        std::partial_sort(scored.begin(), scored.begin() + head::kTop, scored.end(), std::greater<>());
        const float* actual = output.data() + size_t(xr) * stride;
        if (actual[0] != 0 || actual[1] != 0) std::exit(3);
        for (int j = 0; j < head::kTop; ++j) {
            if (std::bit_cast<int32_t>(actual[2 + j * 2]) != -scored[j].second || actual[3 + j * 2] != scored[j].first) {
                std::fprintf(stderr, "Mismatch for rows=%d columns=%d col=%d rank=%d: actual %d %.9g, expected %d %.9g\n",
                             rows, columns, c, j, std::bit_cast<int32_t>(actual[2 + j * 2]), actual[3 + j * 2],
                             -scored[j].second, scored[j].first);
                std::exit(4);
            }
        }
        if (actual[stride - 1] != 42.0f) std::exit(5);
    }
    for (int r = 0; r < input_rows; ++r)
        if (!written[r])
            for (int off = 0; off < stride; ++off)
                if (output[size_t(r) * stride + off] != 42.0f) std::exit(6);
    check(cudaFree(d_x));
    check(cudaFree(d_w));
    check(cudaFree(d_sc));
    if (d_ids) check(cudaFree(d_ids));
    check(cudaFree(d_out));
    check(cudaFree(scratch));
    std::printf("CPU parity exact: rows=%d columns=%d block=%d per=%d mapped=%d\n", rows, columns, block, per, mapped);
}

int main() {
    parity(128, 1, 1, 1, true);
    parity(65, 129, 5, 3, true);
    parity(65537, 1, 1, 1, false);
    parity(2051, 3, 3, 3, true);
}
