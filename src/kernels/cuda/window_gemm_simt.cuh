// The decode window products on CUDA cores. Each warp owns one weight row and
// reuses the decoded weights across a group of activation rows.
#pragma once

#include "window_gemm_kernels.hpp"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"

namespace basalt::kernels::wgemm::detail {

inline constexpr int kSimtWeightRows = 8;

__device__ __forceinline__ float simt_bf16(std::uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

template <Format F>
__device__ __forceinline__ float simt_weight(const Args& a, int matrix, int64_t row, int64_t k) {
    const int64_t index = row * a.K + k;
    if constexpr (F == Format::F8) {
        return kv4_e4m3_value(a.w[matrix][index]);
    } else if constexpr (F == Format::Bf16) {
        return simt_bf16(reinterpret_cast<const std::uint16_t*>(a.w[matrix])[index]);
    } else if constexpr (F == Format::Q8) {
        const auto scale = reinterpret_cast<const __half*>(a.sp[matrix])[index / 32];
        const float rounded_scale = __bfloat162float(__float2bfloat16_rn(__half2float(scale)));
        const int value = static_cast<std::int8_t>(a.w[matrix][index]);
        return __bfloat162float(__float2bfloat16_rn(rounded_scale * value));
    } else {
        const unsigned byte = a.w[matrix][index / 2];
        const unsigned code = (byte >> (4 * (k & 1))) & 15;
        const auto scale = a.sp[matrix][nvfp4p::scale_index(row, k / 16, a.K)];
        return (16384.0f * kv4_e2m1_value14(code)) * kv4_e4m3_value(scale);
    }
}

__device__ __forceinline__ float simt_sum(float v) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) v += __shfl_down_sync(0xffffffffu, v, delta);
    return v;
}

template <Format F, bool SwiGlu>
__global__ void wgemm_simt_kernel(const Args a) {
    const int tile = blockIdx.x / a.groups;
    const int token_base = (blockIdx.x % a.groups) * kSimtTokens;
    const int tokens = min(kSimtTokens, a.T - token_base);
    int mat = 0;
    if constexpr (!SwiGlu)
        while (mat + 1 < a.n && tile >= a.tile0[mat + 1]) ++mat;
    const int64_t row = int64_t(tile - a.tile0[mat]) * kSimtWeightRows + threadIdx.x / 32;
    if (row >= a.rows[mat]) return;   // whole warps own the same row
    const int lane = threadIdx.x & 31;
    float sum[kSimtTokens]{}, up[kSimtTokens]{};
    for (int64_t k = lane; k < a.K; k += 32) {
        const float w = simt_weight<F>(a, mat, row, k);
        float u = 0.0f;
        if constexpr (SwiGlu) u = simt_weight<F>(a, 1, row, k);
#pragma unroll
        for (int t = 0; t < kSimtTokens; ++t) {
            if (t >= tokens) continue;
            const float activation = simt_bf16(a.act[int64_t(token_base + t) * a.K + k]);
            sum[t] = fmaf(w, activation, sum[t]);
            if constexpr (SwiGlu) up[t] = fmaf(u, activation, up[t]);
        }
    }
    const float scale = a.row_scales[mat] ? a.row_scales[mat][row] : a.scale[mat] ? *a.scale[mat] : 1.0f;
#pragma unroll
    for (int t = 0; t < kSimtTokens; ++t) {
        if (t >= tokens) break;
        const float value = simt_sum(sum[t]) * scale;
        float u = 0.0f;
        if constexpr (SwiGlu) u = simt_sum(up[t]);
        if (lane != 0) continue;
        const int64_t token = token_base + t;
        const int64_t out = token * a.ld_y[mat] + row;
        if constexpr (SwiGlu) {
            const float up_scale = a.scale[1] ? *a.scale[1] : 1.0f;
            const float h = (value / (1.0f + expf(-value))) * (u * up_scale);
            if (a.y[0]) a.y[0][out] = h;
            if (a.act_out) a.act_out[token * a.rows[0] + row] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
        } else if (a.epi == int(Epilogue::AddBf16)) {
            auto& dst = a.y16[mat][out];
            dst = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(simt_bf16(dst), value)));
        } else if (a.epi == int(Epilogue::Add)) {
            a.y[mat][out] += value;
        } else {
            a.y[mat][out] = value;
        }
    }
}

template <Format F, int Chunk, bool SwiGlu = false>
Kernel make_simt_kernel() {
    return {wgemm_simt_kernel<F, SwiGlu>, 32 * kSimtWeightRows, 0, kSimtWeightRows, Chunk, SwiGlu ? 2 : 1};
}

}  // namespace basalt::kernels::wgemm::detail
