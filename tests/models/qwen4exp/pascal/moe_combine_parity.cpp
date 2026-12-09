#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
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

template <typename T> class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) { check(cudaMalloc(&data, count * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& src) : DeviceBuffer(src.size()) { upload(src); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& src) {
        check(cudaMemcpy(data, src.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> out(count_);
        check(cudaMemcpy(out.data(), data, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    T* data = nullptr;

private:
    size_t count_;
};

enum class Wait { Ordered, Flags, Dependent, Tags, CpuSeen };

bool run_case(int width, int n_tok, Wait wait, cudaStream_t stream) {
    constexpr int experts = 256, selected = 8;
    const size_t entries = (size_t) n_tok * selected;
    const size_t num_values = (size_t) n_tok * width;
    std::mt19937 rng(4016);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    std::vector<float> logits((size_t) n_tok * experts);
    std::vector<float> gpu(entries * width), peer(gpu.size()), cpu(gpu.size());
    std::vector<float> shared(num_values), gate(n_tok);
    for (auto* values : {&logits, &gpu, &peer, &cpu, &shared, &gate})
        for (auto& x : *values) x = dist(rng);
    // Include a tie for the first two ranks in the real 256-expert geometry.
    logits[17] = logits[113] = 4;

    DeviceBuffer<float> d_logits(logits), d_weights(entries);
    DeviceBuffer<int32_t> d_ids(entries);
    k::native_router_multi(d_logits.data, d_ids.data, d_weights.data, n_tok, experts, selected, stream, true);
    check(cudaStreamSynchronize(stream));
    const auto ids = d_ids.download();
    const auto weights = d_weights.download();
    double route_error = 0;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<int> ranked(experts);
        std::iota(ranked.begin(), ranked.end(), 0);
        const auto* row = logits.data() + (size_t) t * experts;
        std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return row[a] > row[b]; });
        double sum = 0;
        for (int j = 0; j < selected; ++j) sum += std::exp((double) row[ranked[j]]);
        for (int j = 0; j < selected; ++j) {
            const size_t e = (size_t) t * selected + j;
            if (ids[e] != ranked[j] || !std::isfinite(weights[e])) return false;
            route_error = std::max(route_error, std::abs(weights[e] - std::exp((double) row[ranked[j]]) / sum));
        }
    }

    k::DmPlan plan{};
    std::vector<float> gathered(gpu.size()), shared_gated(shared.size());
    for (size_t e = 0; e < entries; ++e) {
        constexpr int kinds[] = {0, 1, 2, -1};
        const int kind = plan.kind[e] = kinds[e % 4];
        ++plan.counts[kind == -1 ? 3 : kind == 2 ? 2 : 1];
        const auto& src = kind < 0 ? cpu : kind == 2 ? peer : gpu;
        std::copy_n(src.data() + e * width, width, gathered.data() + e * width);
    }
    for (size_t i = 0; i < shared.size(); ++i) shared_gated[i] = shared[i] * gate[i / width];

    DeviceBuffer<float> d_gpu(gpu), d_peer(peer), d_cpu(cpu), d_shared(shared), d_gate(gate);
    DeviceBuffer<float> d_gathered(gathered), d_shared_gated(shared_gated), d_reference(num_values), d_combined(num_values);
    DeviceBuffer<k::DmPlan> d_plan(std::vector<k::DmPlan>{plan});
    constexpr uint32_t ring = 7;
    DeviceBuffer<uint32_t> ready(std::vector<uint32_t>{ring}), seen(std::vector<uint32_t>{0});
    k::native_moe_combine_multi(d_gathered.data, d_weights.data, d_shared_gated.data, d_reference.data,
                                width, selected, n_tok, stream);
    const bool flags = wait == Wait::Flags, dep = wait == Wait::Dependent || wait == Wait::Tags;
    const bool tag = wait == Wait::Tags || wait == Wait::CpuSeen, cpu_seen = wait == Wait::CpuSeen;
    k::dec_moe_combine(d_gpu.data, d_peer.data, d_cpu.data, d_plan.data, d_weights.data, d_shared.data,
                      d_combined.data, width, selected, n_tok, flags ? ready.data : nullptr,
                      flags ? ready.data : nullptr, ring, stream, dep, tag ? ready.data : nullptr,
                      cpu_seen ? ready.data : nullptr, cpu_seen ? seen.data : nullptr, d_gate.data);
    check(cudaStreamSynchronize(stream));
    const auto expected = d_reference.download();
    const auto combined = d_combined.download();
    double absolute = 0, relative = 0;
    for (size_t i = 0; i < num_values; ++i) {
        const size_t t = i / width, col = i % width;
        double value = shared_gated[i];
        for (int j = 0; j < selected; ++j) {
            const size_t e = t * selected + j;
            value += (double) weights[e] * gathered[e * width + col];
        }
        if (!std::isfinite(combined[i])) return false;
        const double error = std::abs(combined[i] - value);
        absolute = std::max(absolute, error);
        relative = std::max(relative, error / std::max(1.0, std::abs(value)));
    }
    const bool same = combined == expected;
    const bool ring_ok = !cpu_seen || seen.download()[0] == ring;
    std::printf("width %d, tokens %d, wait %d: route %.3g, CPU abs %.3g rel %.3g, GPU %s, ring %s\n",
                width, n_tok, (int) wait, route_error, absolute, relative, same ? "identical" : "FAIL",
                ring_ok ? "ok" : "FAIL");
    return route_error < 2e-6 && absolute < 2e-6 && relative < 2e-6 && same && ring_ok;
}
}  // namespace

int main() {
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    bool ok = run_case(2048, 1, Wait::Ordered, stream);
    for (Wait wait : {Wait::Ordered, Wait::Flags, Wait::Dependent, Wait::Tags, Wait::CpuSeen})
        ok = run_case(2048, 3, wait, stream) && ok;
    ok = run_case(2051, 3, Wait::Flags, stream) && ok;
    check(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
