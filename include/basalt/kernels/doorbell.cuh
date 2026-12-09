#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/core/cuda_cc.hpp"

#include <cuda/atomic>

namespace basalt::kernels {

#if BASALT_CUDA_CC >= 70
using DoorbellWord = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
#endif

__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word) {
#if BASALT_CUDA_CC >= 70
    return DoorbellWord(*const_cast<uint32_t*>(word)).load(cuda::memory_order_relaxed);
#else
    return *reinterpret_cast<const volatile uint32_t*>(word);
#endif
}

__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word) {
#if BASALT_CUDA_CC >= 70
    return DoorbellWord(*const_cast<uint32_t*>(word)).load(cuda::memory_order_acquire);
#else
    const uint32_t value = *reinterpret_cast<const volatile uint32_t*>(word);
    __threadfence_system();
    return value;
#endif
}

__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value) {
#if BASALT_CUDA_CC >= 70
    DoorbellWord(*word).store(value, cuda::memory_order_relaxed);
#else
    *reinterpret_cast<volatile uint32_t*>(word) = value;
#endif
}

__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value) {
#if BASALT_CUDA_CC >= 70
    DoorbellWord(*word).store(value, cuda::memory_order_release);
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(word) = value;
#endif
}

// A non-null abort word takes priority on each designated poll; abort_every is positive.
__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (abort && --until_abort == 0) {
            if (doorbell_load_relaxed(abort)) return false;
            until_abort = abort_every;
        }
        if (doorbell_load_relaxed(flag) == want) {
#if BASALT_CUDA_CC >= 70
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
#else
            __threadfence_system();
#endif
            return true;
        }
        spin_pause();
    }
}

}  // namespace basalt::kernels
