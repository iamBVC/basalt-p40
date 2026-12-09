#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    explicit DeviceBuffer(const std::vector<T>& src) : DeviceBuffer(src.size()) {
        check(cudaMemcpy(data, src.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    std::vector<T> download() const {
        std::vector<T> out(count_);
        check(cudaMemcpy(out.data(), data, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    T* data = nullptr;

private:
    size_t count_;
};

bool routing_parity() {
    constexpr int rows = 149, slots = 8, experts = 256, pairs = rows * slots;
    std::vector<int32_t> ids(pairs), expected_dst, expected_tok, expected_exp;
    std::vector<unsigned long long> blobs(experts), expected_ptr;
    for (int i = 0; i < pairs; ++i) {
        ids[i] = i % 23 == 0 ? -1 : ((i / 9) * 13 + (i % 7)) % (experts - 1);
    }

    DeviceBuffer<int32_t> d_ids(ids), dst(pairs), tok(pairs), exp(pairs), bounds(experts + 1);
    DeviceBuffer<uint8_t> scratch(k::moe_sort_scratch(pairs, experts));
    std::vector<int32_t> expected_bounds{0}, expected_start{0};
    for (int e = 0; e < experts; ++e) {
        for (int i = 0; i < pairs; ++i) {
            if (ids[i] != e) continue;
            expected_dst.push_back(i);
            expected_tok.push_back(i / slots);
            expected_exp.push_back(e);
        }
        expected_bounds.push_back(static_cast<int32_t>(expected_dst.size()));
        blobs[e] = e % 4 == 0 ? 0ull : 0x10000ull + 256ull * e;
        if (blobs[e] != 0 && expected_bounds[e] != expected_bounds[e + 1]) {
            expected_ptr.push_back(blobs[e]);
            expected_start.push_back(expected_start.back() + expected_bounds[e + 1] - expected_bounds[e]);
        }
    }
    const auto prefix_matches = [](const auto& expected, const auto& actual) {
        return expected.size() <= actual.size() && std::equal(expected.begin(), expected.end(), actual.begin());
    };
    k::moe_sort(d_ids.data, rows, slots, experts, scratch.data, bounds.data, tok.data, dst.data, exp.data, nullptr);
    if (bounds.download() != expected_bounds || !prefix_matches(expected_dst, dst.download()) ||
        !prefix_matches(expected_tok, tok.download()) || !prefix_matches(expected_exp, exp.download())) {
        std::fprintf(stderr, "moe_sort differs from stable CPU grouping\n");
        return false;
    }

    std::vector<int32_t> resident_dst, resident_tok;
    for (size_t i = 0; i < expected_dst.size(); ++i) {
        if (blobs[expected_exp[i]] == 0) continue;
        resident_dst.push_back(expected_dst[i]);
        resident_tok.push_back(expected_tok[i]);
    }
    DeviceBuffer<unsigned long long> d_blobs(blobs), ptr(pairs);
    DeviceBuffer<int32_t> start(pairs + 2), groups(1);
    k::moe_plan(d_ids.data, rows, slots, experts, d_blobs.data, ptr.data, start.data, groups.data, dst.data, tok.data,
                nullptr);
    const bool match = groups.download()[0] == static_cast<int32_t>(expected_ptr.size()) &&
                       prefix_matches(expected_ptr, ptr.download()) && prefix_matches(expected_start, start.download()) &&
                       prefix_matches(resident_dst, dst.download()) && prefix_matches(resident_tok, tok.download());
    std::printf("moe_plan %s CPU grouping over %d routed pairs\n", match ? "matches" : "differs from", pairs);
    return match;
}

std::vector<float> q8_rows(const uint8_t* src, int width) {
    std::vector<float> out(width);
    for (int i = 0; i < width; i += 32, src += 36) {
        uint16_t half_bits;
        std::memcpy(&half_bits, src, sizeof(half_bits));
        const float scale = __half2float(__ushort_as_half(half_bits));
        for (int j = 0; j < 32; ++j) out[i + j] = scale * static_cast<int8_t>(src[4 + j]);
    }
    return out;
}

double dot(const uint8_t* row, const std::vector<float>& x, float scale) {
    double sum = 0;
    for (size_t i = 0; i < x.size(); i += 64, row += 36) {
        float dequantized[64];
        basalt::dequantize_nvfp4(row, dequantized);
        for (int j = 0; j < 64; ++j) sum += (double) dequantized[j] * x[i + j];
    }
    return sum * scale;
}

bool run_case(const char* fixture) {
    constexpr int n_embd = 2048, n_ff = 512, n_entries = 3, nvfp4 = 40;
    const auto layout = k::native_expert_layout(nvfp4, nvfp4, n_embd, n_ff);
    std::mt19937 rng(3927);
    std::uniform_int_distribution<int> byte(0, 255), subblock_scale(10, 30);
    std::uniform_real_distribution<float> input(-0.2f, 0.2f);
    std::vector<uint8_t> blob(layout.bytes);
    if (fixture) {
        std::ifstream file(fixture, std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(blob.data()), blob.size()) || file.peek() != std::char_traits<char>::eof()) {
            std::fprintf(stderr, "Expected a %zu-byte NVFP4 expert blob\n", blob.size());
            return false;
        }
    } else {
        for (size_t off = 0; off < blob.size() - 16; off += 36) {
            for (int i = 0; i < 4; ++i) blob[off + i] = (uint8_t) subblock_scale(rng);
            for (int i = 4; i < 36; ++i) blob[off + i] = (uint8_t) byte(rng);
        }
        const float scales[] = {0.5f, 0.75f, 0.25f, 0.0f};
        std::memcpy(blob.data() + blob.size() - sizeof(scales), scales, sizeof(scales));
    }
    std::array<float, 4> scales{};
    std::memcpy(scales.data(), blob.data() + blob.size() - sizeof(scales), sizeof(scales));
    std::vector<float> x(n_entries * n_embd);
    for (auto& value : x) value = input(rng);

    DeviceBuffer<uint8_t> d_blob(blob), xq(n_entries * n_embd / 32 * 36);
    DeviceBuffer<float> d_x(x), output(n_entries * n_embd);
    DeviceBuffer<uint8_t> scratch(k::native_expert_scratch_bytes(layout, n_entries));
    DeviceBuffer<unsigned long long> blobs(std::vector<unsigned long long>{(unsigned long long) d_blob.data});
    const std::array<int, n_entries> dest{1, 0, 2}, tokens{2, 0, 1};
    DeviceBuffer<int32_t> start(std::vector<int32_t>{0, n_entries}), count(std::vector<int32_t>{1});
    DeviceBuffer<int32_t> dst(std::vector<int32_t>(dest.begin(), dest.end()));
    DeviceBuffer<int32_t> tok(std::vector<int32_t>(tokens.begin(), tokens.end()));
    k::quantize_q8_1_rows(d_x.data, n_entries, n_embd, xq.data, nullptr);
    const auto run_grouped = [&](bool baseline) {
        k::native_grouped_set_v1(baseline);
        k::native_expert_grouped(layout, blobs.data, start.data, count.data, dst.data, tok.data,
                                 1, n_entries, xq.data, scratch.data, output.data, nullptr);
        return output.download();
    };
    const auto baseline = run_grouped(true), actual = run_grouped(false);
    const auto gpu_work = scratch.download(), gpu_xq = xq.download();
    const size_t float_plane = (n_entries * n_ff * sizeof(float) + 255) & ~size_t(255);
    double gate_error = 0, down_error = 0;
    for (int e = 0; e < n_entries; ++e) {
        const auto q = q8_rows(gpu_xq.data() + (size_t) tokens[e] * (n_embd / 32 * 36), n_embd);
        const auto h = q8_rows(gpu_work.data() + 3 * float_plane + (size_t) e * (n_ff / 32 * 36), n_ff);
        for (int r = 0; r < n_ff; ++r) {
            const auto off = ((size_t) e * n_ff + r) * sizeof(float);
            float gate, up;
            std::memcpy(&gate, gpu_work.data() + off, sizeof(float));
            std::memcpy(&up, gpu_work.data() + float_plane + off, sizeof(float));
            const double gate_ref = dot(blob.data() + (size_t) r * layout.gu_row, q, scales[0]);
            const double up_ref = dot(blob.data() + layout.up_off + (size_t) r * layout.up_row, q, scales[1]);
            if (!std::isfinite(gate) || !std::isfinite(up)) return false;
            gate_error = std::max({gate_error, std::abs(gate - gate_ref), std::abs(up - up_ref)});
        }
        for (int r = 0; r < n_embd; ++r) {
            const double ref = dot(blob.data() + layout.down_off + (size_t) r * layout.d_row, h, scales[2]);
            const float value = actual[(size_t) dest[e] * n_embd + r];
            if (!std::isfinite(value)) return false;
            down_error = std::max(down_error, std::abs(value - ref));
        }
    }
    const bool equivalent = std::memcmp(baseline.data(), actual.data(), actual.size() * sizeof(float)) == 0;
    std::printf("%s NVFP4 expert: CPU max abs gate/up %.3g, down %.3g; GPU baseline %s\n",
                fixture ? "Pack" : "Synthetic", gate_error, down_error, equivalent ? "bitwise identical" : "differs");
    return equivalent && gate_error < 2e-5 && down_error < 2e-5;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--routing") == 0) return routing_parity() ? 0 : 1;
    return run_case(argc > 1 ? argv[1] : nullptr) ? 0 : 1;
}
