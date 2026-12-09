// The cluster-based HC and middle-chain kernels are optional dispatch paths.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

#include <stdexcept>

namespace basalt::kernels {

bool hc8_enabled() { return false; }
bool hc8_only() { return false; }
bool hc_fused_q8_rows_ok() { return false; }
unsigned hc_fused_pub_arrivals() { return 0; }
void hc8_prepare(const uint16_t*, int, int) {}
const void* hc8_register(const uint16_t*, int, int, int8_t** q, uint16_t** s) {
    if (q) *q = nullptr;
    if (s) *s = nullptr;
    return nullptr;
}
bool hc8_lookup(const void*, const int8_t**, const uint16_t**, size_t*) { return false; }
size_t hc8_bytes() { return 0; }
const void* hc8_adopt(const uint16_t*, int, int) { return nullptr; }
bool hc8_view(const void*, Hc8View&) { return false; }
void hc8_dequant_bf16(const Hc8View&, int64_t, int64_t, uint16_t*, void*) {
    throw std::runtime_error("HC8 copies are unavailable on this build");
}
bool hc8_gr_read_multi(const FusedGrArgs*, int, int64_t, int64_t, void*) { return false; }

void hc_fused_init() {}
bool hc_fused_supported() { return false; }
void hc_fused_read(const HcFusedArgs& a, void* stream) {
    if (!a.w_router && !a.pub_ctr && hc_fp8_mix_read(a, stream)) return;
    throw std::runtime_error("The fused HC read is unavailable for these weights on this build");
}
void hc_fused_set_debug(unsigned long long*) {}
void hc_test_hold_sms(int, int*, int*, void*) {
    throw std::runtime_error("The fused HC benchmark is unavailable on this build");
}

void mid_chain_init() {}
bool mid_chain_supported(const MidChainArgs&) { return false; }
int mid_chain_ring_slots(int, int, int) { return 0; }
bool mid_chain_out_exact(int, const void*, int, int) { return false; }
void mid_chain(const MidChainArgs&, void*) {
    throw std::runtime_error("The persistent GDN middle chain is unavailable on this build");
}

}  // namespace basalt::kernels
