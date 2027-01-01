// src/core/ptab_patch.cu - 1-CTA kernel patching dirty ExpertTier::dev_ptab_ entries from mapped pinned host memory.
#include "basalt/core/ptab_patch.hpp"

#include <cuda_runtime.h>

namespace basalt::core {
namespace {

constexpr int kPatchThreads = 256;

__global__ void __launch_bounds__(kPatchThreads) ptab_patch_kernel(uint64_t* __restrict__ dev_ptab,
                                                                     const PtabPatchEntry* __restrict__ entries,
                                                                     uint32_t count) {
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const PtabPatchEntry e = entries[i];
        dev_ptab[e.idx] = e.ptr;
    }
}

}  // namespace

int launch_ptab_patch(uint64_t* dev_ptab, const PtabPatchEntry* dev_entries, uint32_t count, void* stream) {
    if (count == 0) return static_cast<int>(cudaSuccess);
    ptab_patch_kernel<<<1, kPatchThreads, 0, static_cast<cudaStream_t>(stream)>>>(dev_ptab, dev_entries, count);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace basalt::core
