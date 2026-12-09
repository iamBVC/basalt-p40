#include "basalt/core/cuda_cc.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace model = basalt::models::qwen4exp;

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}

template <typename T> class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& src) : DeviceBuffer(src.size()) {
        check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data = nullptr;
};

bool run_case(bool int8, int cap, const std::vector<int>& widths, bool benchmark = false) {
    auto shape = k::qsa_real_shapes();
    shape.n_head = model::active_shape().heads;
    const int d = (int) shape.head_dim, heads = (int) shape.n_head, kv_heads = (int) shape.n_head_kv;
    const int page_size = (int) shape.page_size, queries = (int) widths.size();
    const size_t count = (size_t) queries * heads * d;
    const int pages = (160 + page_size - 1) / page_size;
    const size_t rows = (size_t) pages * kv_heads * page_size;
    constexpr int group = 64;

    std::mt19937 rng(7619);
    std::uniform_real_distribution<float> activations(-1.f, 1.f);
    std::uniform_real_distribution<float> scales(0.002f, 0.02f);
    std::uniform_int_distribution<int> codes(-127, 127);
    std::vector<float> q(count), q_full(2 * count);
    for (auto& x : q) x = activations(rng);
    for (auto& x : q_full) x = activations(rng);
    std::vector<uint16_t> k_half(rows * d), v_half(rows * d), k_scale(rows * d / group), v_scale(k_scale.size());
    std::vector<int8_t> k_codes(rows * d), v_codes(rows * d);
    for (auto* plane : {&k_half, &v_half})
        for (auto& x : *plane) x = __half_as_ushort(__float2half(activations(rng)));
    for (auto* plane : {&k_scale, &v_scale})
        for (auto& x : *plane) x = __half_as_ushort(__float2half(scales(rng)));
    for (auto* plane : {&k_codes, &v_codes})
        for (auto& x : *plane) x = (int8_t) codes(rng);

    std::vector<int32_t> table(pages), ids((size_t) queries * cap), steps((size_t) queries * k::kStepCount);
    for (int p = 0; p < pages; ++p) table[p] = p % 3 == 2 ? -1 : pages - 1 - p;
    for (int qi = 0; qi < queries; ++qi) {
        auto* step = steps.data() + qi * k::kStepCount;
        step[k::kStepPos] = 159;
        step[k::kStepNKv] = 160;
        step[k::kStepNBid] = (int32_t) (160 / shape.idx_block);
        step[k::kStepWidth] = widths[qi];
        for (int i = 0; i < widths[qi]; ++i) ids[(size_t) qi * cap + i] = 160 - widths[qi] + i;
    }

    DeviceBuffer<float> dq(q), dq_full(q_full), reference(count), fused(count), gated(count), segmented(count), seg_gated(count);
    const size_t scratch_floats = queries * k::qsa_decode_attn_scratch_floats(cap, shape);
    const size_t scratch_bytes = scratch_floats * sizeof(float);
    DeviceBuffer<float> scratch(scratch_floats);
    DeviceBuffer<int32_t> dt(table), di(ids), ds(steps);
    DeviceBuffer<uint16_t> kh(k_half), vh(v_half), ks(k_scale), vs(v_scale);
    DeviceBuffer<int8_t> kc(k_codes), vc(v_codes);
    k::QsaSegSlot slot;
    slot.page_table = dt.data;
    if (int8) {
        slot.k_q = kc.data; slot.v_q = vc.data; slot.k_scale = ks.data; slot.v_scale = vs.data;
    } else {
        slot.k_pool = kh.data; slot.v_pool = vh.data;
    }
    DeviceBuffer<k::QsaSegSlot> slots(std::vector<k::QsaSegSlot>{slot});
    DeviceBuffer<k::QsaSeg> segs(std::vector<k::QsaSeg>{{0, 0, queries, 0}});
    DeviceBuffer<k::QsaSeg> segments(std::vector<k::QsaSeg>(queries, {0, 0, queries, 0}));
    const k::QsaSegTable seg_table{slots.data, segments.data, segs.data, queries, 1};
    const auto pools = slot.pools();

    if constexpr (basalt::core::kCudaCC < 80) {
        // The prefill caller must be told to use its batched FP32 fallback.
        if (k::qsa_prompt_attn_batch(dq.data, pools, di.data, ds.data, cap, shape, reference.data, queries, nullptr) ||
            k::qsa_prompt_attn_gated(dq.data, pools, di.data, ds.data, cap, shape, dq_full.data, kh.data, queries, nullptr) ||
            k::qsa_prompt_attn_union(dq.data, pools, di.data, ds.data, cap, shape, reference.data, nullptr, nullptr,
                                     queries, scratch.data, scratch_bytes, nullptr) ||
            k::qsa_prompt_attn_union_bf16(kh.data, pools, di.data, ds.data, cap, shape, vh.data, kh.data,
                                          queries, scratch.data, scratch_bytes, nullptr)) {
            std::fprintf(stderr, "Tensor Core prefill accepted a Pascal build\n");
            return false;
        }
    }

    k::qsa_decode_attn_batch(dq.data, pools, di.data, ds.data, cap, shape, scratch.data, reference.data, queries, nullptr);
    k::qsa_dec_attn(dq.data, pools, di.data, ds.data, cap, shape, scratch.data, fused.data, queries, nullptr, dq_full.data, gated.data);
    k::qsa_dec_attn_seg(dq.data, seg_table, int8 ? 1 : 0, di.data, ds.data, cap, shape, scratch.data, segmented.data,
                       queries, nullptr, dq_full.data, seg_gated.data);
    check(cudaDeviceSynchronize());

    const auto fetch = [count](const DeviceBuffer<float>& buffer) {
        std::vector<float> out(count);
        check(cudaMemcpy(out.data(), buffer.data, count * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    };
    const auto gpu = fetch(reference), current = fetch(fused), g = fetch(gated);
    const auto segment = fetch(segmented), sg = fetch(seg_gated);
    double absolute = 0, relative = 0, gpu_delta = 0, gate_delta = 0;
    const auto value = [&](bool key, size_t row, int dim) {
        if (!int8) return (double) __half2float(__ushort_as_half((key ? k_half : v_half)[row * d + dim]));
        const auto scale = (key ? k_scale : v_scale)[row * (d / group) + dim / group];
        return (double) (key ? k_codes : v_codes)[row * d + dim] * __half2float(__ushort_as_half(scale));
    };
    for (int qi = 0; qi < queries; ++qi) {
        for (int h = 0; h < heads; ++h) {
            std::vector<double> weighted(d, 0);
            double sum = 0;
            const size_t offset = ((size_t) qi * heads + h) * d;
            for (int i = 0; i < widths[qi]; ++i) {
                const int cell = ids[(size_t) qi * cap + i], page = table[cell / page_size];
                if (page < 0) continue;
                const size_t row = ((size_t) page * kv_heads + h / (heads / kv_heads)) * page_size + cell % page_size;
                double dot = 0;
                for (int j = 0; j < d; ++j) dot += q[offset + j] * value(true, row, j);
                const double weight = std::exp(dot / std::sqrt((double) d));
                sum += weight;
                for (int j = 0; j < d; ++j) weighted[j] += weight * value(false, row, j);
            }
            for (int j = 0; j < d; ++j) {
                const size_t idx = offset + j;
                if (!std::isfinite(current[idx]) || !std::isfinite(gpu[idx]) || !std::isfinite(g[idx])) {
                    std::fprintf(stderr, "Nonfinite attention output at row %d, head %d, dimension %d\n", qi, h, j);
                    return false;
                }
                const double expected = sum > 0 ? weighted[j] / sum : 0;
                const double error = std::abs(current[idx] - expected);
                absolute = std::max(absolute, error);
                relative = std::max(relative, error / std::max(1.0, std::abs(expected)));
                gpu_delta = std::max(gpu_delta, std::abs((double) current[idx] - gpu[idx]));
                const double gate = expected / (1.0 + std::exp(-(double) q_full[2 * offset + d + j]));
                gate_delta = std::max(gate_delta, std::abs(g[idx] - gate));
            }
        }
    }
    const bool segment_ok = std::memcmp(current.data(), segment.data(), count * sizeof(float)) == 0 &&
                            std::memcmp(g.data(), sg.data(), count * sizeof(float)) == 0;
    const bool ok = absolute < 2e-5 && relative < 2e-5 && gpu_delta < 2e-5 && gate_delta < 2e-5 && segment_ok;
    std::printf("%d heads %s, cap %d, queries %d: CPU abs %.3g rel %.3g, GPU ref %.3g, gate %.3g, segments %s\n",
                heads, int8 ? "INT8" : "FP16", cap, queries, absolute, relative, gpu_delta, gate_delta,
                segment_ok ? "identical" : "FAIL");
    if (ok && benchmark) {
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        const auto time = [&](const auto& launch) {
            constexpr int repeats = 40;
            check(cudaEventRecord(start));
            for (int i = 0; i < repeats; ++i) launch();
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, start, stop));
            return 1000.f * ms / repeats;
        };
        const float batch_us = time([&] {
            k::qsa_decode_attn_batch(dq.data, pools, di.data, ds.data, cap, shape, scratch.data, reference.data, queries, nullptr);
        });
        const float chunk_us = time([&] {
            k::qsa_dec_attn(dq.data, pools, di.data, ds.data, cap, shape, scratch.data, fused.data, queries, nullptr);
        });
        std::printf("  attention only: batch %.2f us, fused chunks %.2f us per call\n", batch_us, chunk_us);
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
    }
    return ok;
}
}  // namespace

int main() {
    k::qsa_prompt_union_warm();
    bool ok = true;
    for (int shape : {model::kA3bShape, model::kFlashShape}) {
        model::active_shape_index_ref() = shape;
        ok = run_case(false, 160, {1, 63, 64, 65, 130}, shape == model::kA3bShape) && ok;
        ok = run_case(true, 160, {1, 63, 64, 65, 130}, shape == model::kA3bShape) && ok;
        ok = run_case(true, 8192, {130}) && ok;
    }
    if constexpr (basalt::core::kCudaCC < 80) {
        model::active_shape_index_ref() = model::kA3bShape;
        ok = run_case(true, 524288, {130}) && ok;
    }
    return ok ? 0 : 1;
}
