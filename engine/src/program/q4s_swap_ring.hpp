#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/on_device.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>

namespace strata::program {

// One ring per CUDA layer-split stage. The existing adaptive worker is the
// only producer. Events protect host buffer reuse; the existing stage event
// still determines when a promoted expert is published to the verifier.
class Q4sSwapRing {
    static constexpr size_t depth = 64;
    int device_ = -1;
    size_t stride_ = 0;
    uint8_t* base_ = nullptr;
    cudaEvent_t done_[depth]{};
    size_t count_ = 0;

    static bool check(cudaError_t status, std::string& err) {
        if (status == cudaSuccess) return true;
        err = cudaGetErrorString(status);
        return false;
    }

public:
    Q4sSwapRing() = default;
    Q4sSwapRing(const Q4sSwapRing&) = delete;
    Q4sSwapRing& operator=(const Q4sSwapRing&) = delete;

    ~Q4sSwapRing() {
        strata::core::OnDevice guard(device_);
        for (auto event : done_) {
            if (!event) continue;
            cudaEventSynchronize(event);
            cudaEventDestroy(event);
        }
        if (base_) cudaFreeHost(base_);
    }

    bool init(int device, size_t stride, std::string& err) {
        if (!stride || stride > SIZE_MAX / depth) {
            err = "invalid Q4S swap stride";
            return false;
        }
        device_ = device;
        stride_ = stride;
        strata::core::OnDevice guard(device);
        if (!check(cudaHostAlloc(reinterpret_cast<void**>(&base_), depth * stride,
                                 cudaHostAllocPortable), err)) return false;
        for (auto& event : done_)
            if (!check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), err)) return false;
        std::fprintf(stderr, "strata swap ring: CUDA%d depth=%zu stride=%zu pinned=%zu bytes\n",
                     device, depth, stride, depth * stride);
        return true;
    }

    // Caller has made this stage current. Preserve the cache's size checks,
    // padding rules and fill counter by handing it one contiguous part.
    bool fill(strata::core::ExpertCache& cache, int32_t slot, const strata::core::BlobPart* parts,
              size_t bytes, cudaStream_t stream, std::string& err) {
        if (bytes > stride_ || parts[0].at != 0 || parts[0].n > bytes ||
            parts[1].at != parts[0].n || parts[1].n != bytes - parts[0].n) {
            err = "unexpected Q4S header/body layout";
            return false;
        }
        const size_t i = count_ % depth;
        if (count_ >= depth && !check(cudaEventSynchronize(done_[i]), err)) return false;
        uint8_t* dst = base_ + i * stride_;
        std::memcpy(dst, parts[0].p, parts[0].n);
        std::memcpy(dst + parts[1].at, parts[1].p, parts[1].n);
        const strata::core::BlobPart packed{dst, bytes, 0};
        if (!cache.fill_slot_parts(slot, &packed, 1, stream, err) ||
            !check(cudaEventRecord(done_[i], stream), err)) {
            // An upload may be queued even if padding or event recording failed.
            cudaStreamSynchronize(stream);
            return false;
        }
        if (++count_ == 1 || count_ == depth + 1)
            std::fprintf(stderr, "strata swap ring: CUDA%d staged=%zu\n", device_, count_);
        return true;
    }
};

} // namespace strata::program
