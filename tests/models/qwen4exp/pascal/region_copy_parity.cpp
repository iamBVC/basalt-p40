#include "basalt/core/region_copy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}
}  // namespace

int main() {
    constexpr int count = 300, stride = 64;
    std::vector<uint8_t> arena(count * stride, 0), expected;
    uint8_t* device = nullptr;
    check(cudaMalloc(&device, arena.size()));
    std::vector<basalt::core::DeviceRegion> regions;
    for (int r = 0; r < count; ++r) {
        const int offset = r * stride + r % 2;
        const size_t bytes = r % 2 == 0 ? 32 : 29;
        regions.push_back({device + offset, bytes});
        for (size_t i = 0; i < bytes; ++i) arena[offset + i] = static_cast<uint8_t>(r * 3 + i * 7);
        expected.insert(expected.end(), arena.data() + offset, arena.data() + offset + bytes);
    }
    uint8_t* packed = nullptr;
    check(cudaMalloc(&packed, expected.size()));
    check(cudaMemcpy(device, arena.data(), arena.size(), cudaMemcpyHostToDevice));
    check(basalt::core::regions_gather(regions, packed, nullptr));
    std::vector<uint8_t> gathered(expected.size());
    check(cudaMemcpy(gathered.data(), packed, gathered.size(), cudaMemcpyDeviceToHost));
    check(cudaMemset(device, 0, arena.size()));
    check(basalt::core::regions_scatter(regions, packed, nullptr));
    std::vector<uint8_t> restored(arena.size());
    check(cudaMemcpy(restored.data(), device, restored.size(), cudaMemcpyDeviceToHost));
    check(cudaFree(packed));
    check(cudaFree(device));
    const bool match = gathered == expected && restored == arena;
    std::printf("Gather/scatter over %d regions: %s\n", count, match ? "bitwise round trip" : "mismatch");
    return match ? 0 : 1;
}
