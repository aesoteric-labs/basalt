// src/core/ram_load.cpp - the RAM tier's memory: allocation, pinning and registration.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace basalt::core {

namespace {

struct PrimaryCtxFns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* primary_ctx_state)(CUdevice, unsigned int*, int*) = nullptr;
    bool ok = false;
};

[[maybe_unused]] const PrimaryCtxFns& primary_ctx_fns() {
    static const PrimaryCtxFns f = [] {
        PrimaryCtxFns x;
        x.ok = vmm::driver_entry("cuDeviceGet", x.device_get) &&
               vmm::driver_entry("cuDevicePrimaryCtxGetState", x.primary_ctx_state);
        return x;
    }();
    return f;
}

[[maybe_unused]] bool device_ctx_active(int ordinal) {
    const PrimaryCtxFns& f = primary_ctx_fns();
    if (!f.ok) return false;
    CUdevice cu = 0;
    unsigned int flags = 0;
    int active = 0;
    return f.device_get(&cu, ordinal) == CUDA_SUCCESS &&
           f.primary_ctx_state(cu, &flags, &active) == CUDA_SUCCESS && active != 0;
}

bool query_host_pin_budget(uint64_t& limit, std::string& why, bool current_only,
                           const std::vector<int>* scoped_devices = nullptr) {
    if constexpr (!platform::kBoundHostRegistration) {
        (void) current_only;
        (void) scoped_devices;
        return platform::pin_budget(limit, why);
    } else {
        limit = 0;
        why.clear();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) { (void) cudaGetLastError(); return false; }
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current < 0 || current >= count) {
            (void) cudaGetLastError();
            current = -1;
        }
        std::vector<int> devices;
        if (scoped_devices != nullptr) {
            for (int d : *scoped_devices)
                if (d >= 0 && d < count && std::find(devices.begin(), devices.end(), d) == devices.end())
                    devices.push_back(d);
            if (devices.empty()) devices.push_back(current >= 0 ? current : 0);
        } else if (current_only) {
            devices.push_back(current >= 0 ? current : 0);
        } else {
            for (int d = 0; d < count; ++d)
                if (d == current || device_ctx_active(d)) devices.push_back(d);
            if (devices.empty()) devices.push_back(0);
        }
        std::vector<cudaDeviceProp> props(devices.size());
        std::vector<bool> valid(devices.size(), false);
        for (size_t i = 0; i < devices.size(); ++i) {
            const int d = devices[i];
            if (cudaGetDeviceProperties(&props[i], d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            uint64_t unused = 0;
            std::string note;
            const auto& prop = props[i];
            if (!platform::pin_budget(unused, note, prop.luid, prop.luidDeviceNodeMask)) continue;
            valid[i] = true;
            // Create mapping consumers only on active or selected devices before registering portable pages,
            // without changing the caller's current device.
            const cudaError_t initialized = cudaInitDevice(d, 0, 0);
            if (initialized != cudaSuccess) {
                why = "CUDA" + std::to_string(d) + " context initialization refused: " + cudaGetErrorString(initialized);
                (void) cudaGetLastError();
                return true;
            }
        }
        const bool shared_mapping = !current_only && devices.size() > 1;
        bool known = false;
        for (size_t i = 0; i < devices.size(); ++i) {
            if (!valid[i]) continue;
            const int d = devices[i];
            const auto& prop = props[i];
            uint64_t allowance = 0;
            std::string note;
            if (!platform::pin_budget(allowance, note, prop.luid, prop.luidDeviceNodeMask, shared_mapping)) continue;
            if (!known || allowance < limit) {
                limit = allowance;
                why = "CUDA" + std::to_string(d) + " " + note;
            }
            known = true;
        }
        return known;
    }
}

}  // namespace

bool host_pin_budget(uint64_t& limit, std::string& why) {
    return query_host_pin_budget(limit, why, /*current_only=*/false);
}

bool host_vmm_pin_budget(uint64_t& limit, std::string& why, bool all_devices, const std::vector<int>* devices) {
    const bool known = query_host_pin_budget(limit, why, /*current_only=*/!all_devices, devices);
    if constexpr (platform::kBoundHostRegistration) {
        // WDDM caps shared system-memory commit at 50% of physical RAM even when DXGI Budget reports higher.
        const uint64_t half_ram = platform::total_physical_memory() / 2;
        if (half_ram > 0 && (!known || half_ram < limit)) {
            limit = half_ram;
            if (why.empty()) why = "WDDM 50% physical RAM shared-memory cap";
        }
        return known || half_ram > 0;
    }
    return known;
}

std::vector<uint64_t> ram_pin_slices(std::vector<uint64_t> starts, uint64_t end, uint64_t page, uint64_t target) {
    std::vector<uint64_t> cuts{0};
    if (!end) return cuts;
    page = std::max<uint64_t>(page, 1);
    target = std::max<uint64_t>(target, 1);
    std::sort(starts.begin(), starts.end());
    for (uint64_t at : starts)
        if (at < end && at % page == 0 && at - cuts.back() >= target) cuts.push_back(at);
    cuts.push_back(end);
    return cuts;
}

const uint8_t* ram_pin_alias(const std::vector<uint64_t>& starts,
                             const std::vector<const uint8_t*>& devices, uint64_t off) {
    if (starts.size() != devices.size()) return nullptr;
    const auto next = std::upper_bound(starts.begin(), starts.end(), off);
    if (next == starts.begin()) return nullptr;
    const size_t i = (size_t) (next - starts.begin() - 1);
    return devices[i] ? devices[i] + (size_t) (off - starts[i]) : nullptr;
}

namespace {
constexpr uint64_t kPrefaultMinBytes = 4ull << 20;

void prefault_for_pin(const void* base, uint64_t bytes) {
    if (base != nullptr && bytes >= kPrefaultMinBytes) (void) platform::populate_read(base, bytes);
}

void prefault_spans(const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, size_t n) {
    uint64_t total = 0;
    size_t non_empty = 0;
    for (size_t i = 0; i < n; ++i) {
        if (spans[i] != nullptr && bytes[i] > 0) {
            total += ram_padded(bytes[i]);
            ++non_empty;
        }
    }
    if (non_empty == 0 || total < kPrefaultMinBytes) return;
    if (non_empty == 1) {
        for (size_t i = 0; i < n; ++i)
            if (spans[i] != nullptr && bytes[i] > 0) prefault_for_pin(spans[i], ram_padded(bytes[i]));
        return;
    }
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned threads = (unsigned) std::min<size_t>({8, (size_t) hw, non_empty});
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                if (spans[i] != nullptr && bytes[i] > 0) (void) platform::populate_read(spans[i], ram_padded(bytes[i]), 1);
            }
        });
    }
    for (std::thread& w : pool) w.join();
}

RamPin pin_ram_bounded(void* base, uint64_t bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds,
                        bool mapped, const uint8_t** device, uint64_t remaining = ~uint64_t(0),
                        bool already_prefaulted = false) {
    RamPin p;
    if (device) *device = nullptr;
    uint64_t allowance = 0;
    const bool known = host_pin_budget(allowance, p.cap_why);
    if (known) remaining = std::min(remaining, allowance);
    if (remaining < bytes) {
        p.capped = true;
        p.cap = remaining;
        p.refused = "over the pin budget";
    }
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto register_range = [&](uint64_t off, uint64_t n, const uint8_t*& alias) {
        void* at = (uint8_t*) base + off;
        if (!already_prefaulted) prefault_for_pin(at, n);
        const char* operation = "cudaHostRegister";
        cudaError_t e = cudaHostRegister(at, (size_t) n, flags);
        if (e == cudaSuccess && device) {
            operation = "cudaHostGetDevicePointer";
            void* d = nullptr;
            e = cudaHostGetDevicePointer(&d, at, 0);
            if (e == cudaSuccess && d == nullptr) e = cudaErrorInvalidValue;
            if (e == cudaSuccess) alias = (const uint8_t*) d;
            else (void) cudaHostUnregister(at);
        }
        if (e == cudaSuccess) return true;
        p.refused = cudaGetErrorString(e);
        if (off != 0 || n != bytes)
            basalt::log::warn("RAM registration", "%s at %llu MiB for %llu MiB: %d (%s)", operation,
                (unsigned long long) (off >> 20), (unsigned long long) (n >> 20), (int) e, p.refused.c_str());
        (void) cudaGetLastError();
        return false;
    };
    const uint8_t* alias = nullptr;
    if (bytes && !p.capped && register_range(0, bytes, alias)) {
        p.registered_bytes = bytes;
        if (device) *device = alias;
    } else if (bytes && bounds.size() >= 2) {
        p.sliced = true;
        const uint64_t page = platform::system_page_size();
        for (size_t i = 0; i + 1 < bounds.size(); ++i) {
            const uint64_t off = bounds[i], end = bounds[i + 1];
            if (off != p.registered_bytes || end <= off || end > bytes || !page || off % page || end % page ||
                (p.capped && end > p.cap)) break;
            alias = nullptr;
            if (!register_range(off, end - off, alias)) break;
            p.slice_starts.push_back(off);
            if (device) p.slice_devices.push_back(alias);
            p.registered_bytes = end;
            ++p.slices;
        }
        if (device && !p.slice_devices.empty()) *device = p.slice_devices.front();
        if (p.registered_bytes == bytes) p.refused.clear();
    }
    if (!bytes) p.refused = "over the pin budget";
    if (p.registered_bytes < lock_bytes) {
        if constexpr (platform::kBoundHostRegistration) {
            // Leave the unregistered tail pageable when host registration is bounded by an adapter budget,
            // so working-set locks do not compete for the same physical memory pool.
            p.lock_note = "none (kept pageable)";
        } else {
            p.lock_off = p.registered_bytes;
            const auto lr = platform::lock_resident((uint8_t*) base + p.lock_off, lock_bytes - p.lock_off);
            p.locked_bytes = lr.locked_bytes;
            p.lock_note = lr.note;
        }
    }
    return p;
}
RamPin pin_ram_impl(void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds,
                    bool mapped, const uint8_t** device, bool already_prefaulted) {
    if (platform::kBoundHostRegistration || bounds.size() >= 2)
        return pin_ram_bounded(base, register_bytes, lock_bytes, bounds, mapped, device, ~uint64_t(0),
                               already_prefaulted);
    RamPin p;
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto lock_rest = [&](uint64_t from) {
        const platform::LockResult lr = platform::lock_resident((uint8_t*) base + from, lock_bytes - from);
        p.locked_bytes = lr.locked_bytes;
        p.lock_off = from;
        p.lock_note = lr.note;
    };
    if (register_bytes == 0) {
        p.refused = "over the pin budget";
        lock_rest(0);
        return p;
    }
    if (!already_prefaulted) prefault_for_pin(base, register_bytes);
    const cudaError_t e = cudaHostRegister(base, (size_t) register_bytes, flags);
    if (e == cudaSuccess) {
        if (device == nullptr) {
            p.registered_bytes = register_bytes;
            return p;
        }
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, base, 0) == cudaSuccess && alias != nullptr) {
            *device = (const uint8_t*) alias;
            p.registered_bytes = register_bytes;
            return p;
        }
        (void) cudaHostUnregister(base);
    }
    p.refused = cudaGetErrorString(e);
    // read here: an error left set would be reported by the next unrelated call that checks
    (void) cudaGetLastError();
    lock_rest(0);
    return p;
}
}  // namespace

RamPin pin_ram(void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    return pin_ram_impl(base, register_bytes, lock_bytes, bounds, mapped, device, /*already_prefaulted=*/false);
}

void unpin_ram(void* base, const RamPin& p) {
    if (p.allocation_backed) return;
    if (p.locked_bytes > 0) platform::unlock_resident((uint8_t*) base + p.lock_off, p.locked_bytes);
    if (p.sliced) {
        for (uint64_t off : p.slice_starts) (void) cudaHostUnregister((uint8_t*) base + off);
    } else if (p.registered_bytes > 0) {
        (void) cudaHostUnregister(base);
    }
}

bool hold_ram(void* base, uint64_t bytes, std::string& note) {
    if constexpr (platform::kBoundHostRegistration) {
        const platform::LockResult lr = platform::lock_resident(base, bytes);
        note = lr.note;
        return lr.ok && lr.locked_bytes >= bytes;
    } else {
        // mapped: a card that gathers the table's rows itself reads this one registration (held_ram_device)
        prefault_for_pin(base, bytes);
        const cudaError_t e = cudaHostRegister(base, (size_t) bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e == cudaSuccess) {
            note = "page-locked by the GPU driver";
            return true;
        }
        note = std::string("the GPU driver did not page-lock it: ") + cudaGetErrorString(e);
        // read here: an error left set would be reported by the next unrelated call that checks
        (void) cudaGetLastError();
        return false;
    }
}

void release_ram(void* base, uint64_t bytes) {
    if constexpr (platform::kBoundHostRegistration) {
        platform::unlock_resident(base, bytes);
    } else {
        (void) bytes;
        if (cudaHostUnregister(base) != cudaSuccess) (void) cudaGetLastError();
    }
}

const uint8_t* held_ram_device(const void* base) {
    if constexpr (platform::kBoundHostRegistration) {
        (void) base;
        return nullptr;
    } else {
        void* device = nullptr;
        if (cudaHostGetDevicePointer(&device, const_cast<void*>(base), 0) == cudaSuccess) return (const uint8_t*) device;
        (void) cudaGetLastError();   // not a registered range: huge pages the OS never pages out, held without the driver
        return nullptr;
    }
}

uint64_t ram_padded(uint64_t bytes) {
    constexpr uint64_t kHuge = 2ull << 20;
    return (bytes + kHuge - 1) / kHuge * kHuge;
}

uint8_t* alloc_ram(uint64_t bytes, bool huge) {
    const uint64_t padded = ram_padded(bytes);
    auto* p = (uint8_t*) platform::alloc_aligned((size_t) padded, 2ull << 20);
    if (p != nullptr) (huge ? platform::advise_hugepages : platform::advise_no_hugepages)(p, padded);
    return p;
}

bool pin_reaches_cma(uint64_t bytes, const platform::HostMemory& m) {
    // A CMA area below this moves too few huge pages at the pin to stall it; the tier keeps its huge pages.
    constexpr uint64_t kCmaFloor = 256ull << 20;
    const uint64_t cma = std::max(m.cma_free, m.cma_total);
    if (cma < kCmaFloor) return false;
    // what the pinnable RAM leaves once the fill is in, and what the free pages leave (page cache the fill would
    // reclaim does not keep the kernel out of the CMA pageblocks), each against what lies in them
    const bool by_room =
        m.pinnable < m.available && m.pinnable - std::min(m.pinnable, bytes) < m.available - m.pinnable;
    const uint64_t outside = m.free - std::min(m.free, m.cma_free);
    return by_room || outside - std::min(outside, bytes) < cma;
}

bool pin_reaches_cma(uint64_t bytes) {
    platform::HostMemory m;
    (void) platform::host_available_memory(m);   // a malformed cgroup file still leaves the meminfo figures
    return pin_reaches_cma(bytes, m);
}

namespace {

[[maybe_unused]] uint64_t shared_host_vmm_cap(uint64_t budget) {
    const uint64_t total_ram = platform::total_physical_memory();
    const uint64_t safety =
        total_ram > 0 ? std::clamp<uint64_t>(total_ram / 12, 2ull << 30, 16ull << 30) : (4ull << 30);
    return budget > safety ? budget - safety : 0;
}

struct HostVmmTrack {
    uint64_t pinned = 0;
    uint64_t initial_budget = 0;
    bool budget_known = false;
    bool refused = false;
};
constexpr int kMaxTrackedDevices = 16;
std::mutex g_host_vmm_mu;
HostVmmTrack g_host_vmm_dev[kMaxTrackedDevices]{};
HostVmmTrack g_host_vmm_shared{};

struct HostVmmScope {
    int dev_count = 0;
    int cur_dev = 0;
    bool shared = false;
};

[[maybe_unused]] HostVmmScope resolve_host_vmm_scope(bool all_devices, const std::vector<int>* host_devices) {
    HostVmmScope s;
    const bool multi_gpu = (cudaGetDeviceCount(&s.dev_count) == cudaSuccess && s.dev_count > 1);
    if (!multi_gpu) (void) cudaGetLastError();
    if (cudaGetDevice(&s.cur_dev) != cudaSuccess || s.cur_dev < 0 || s.cur_dev >= kMaxTrackedDevices) {
        (void) cudaGetLastError();
        s.cur_dev = 0;
    }
    const bool mapped_multi =
        host_devices != nullptr
            ? std::any_of(host_devices->begin(), host_devices->end(),
                          [&](int d) { return d >= 0 && d != s.cur_dev; })
            : multi_gpu;
    s.shared = all_devices && mapped_multi;
    return s;
}

[[maybe_unused]] bool query_mapped_vram(const HostVmmScope& scope, const std::vector<int>* host_devices,
                                        uint64_t card_slots, MappedVram& vram) {
    vram = {scope.cur_dev, card_slots};
    if constexpr (!platform::kBoundHostRegistration) {
        (void) host_devices;
        return true;
    } else {
        const auto check_dev = [&](int d) -> bool {
            const bool sw = d != scope.cur_dev;
            if (sw && cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            size_t vf = 0, vt = 0;
            const cudaError_t e = cudaMemGetInfo(&vf, &vt);
            size_t nf = 0, nt = 0;
            const bool nvml_ok = (e == cudaSuccess) && nvml_device_memory(nf, nt);
            if (sw) (void) cudaSetDevice(scope.cur_dev);
            if (e != cudaSuccess) { (void) cudaGetLastError(); return false; }
            vram.add(d, (uint64_t) vf, nvml_ok, (uint64_t) nf);
            return true;
        };
        if (scope.shared) {
            const auto in_scope = [&](int d) {
                if (host_devices != nullptr)
                    return d == scope.cur_dev ||
                           std::find(host_devices->begin(), host_devices->end(), d) != host_devices->end();
                return d == scope.cur_dev || device_ctx_active(d);
            };
            for (int d = 0; d < scope.dev_count; ++d)
                if (in_scope(d) && !check_dev(d)) return false;
            return vram.cuda != ~uint64_t(0);
        }
        return check_dev(scope.cur_dev);
    }
}
}  // namespace

bool host_vmm_available_budget(uint64_t& limit, std::string& why, bool all_devices,
                               const std::vector<int>* host_devices, uint64_t card_slots) {
    limit = 0;
    why.clear();
    if constexpr (!platform::kPreferHostVmm) {
        (void) all_devices;
        (void) host_devices;
        (void) card_slots;
        return false;
    } else {
        if (vmm::host_granularity() == 0) return false;
        std::lock_guard<std::mutex> lk(g_host_vmm_mu);
        const HostVmmScope scope = resolve_host_vmm_scope(all_devices, host_devices);
        const HostVmmTrack& track = scope.shared ? g_host_vmm_shared : g_host_vmm_dev[scope.cur_dev];
        if (track.refused) {
            limit = 0;
            return true;
        }
        uint64_t budget = 0;
        const bool known = host_vmm_pin_budget(budget, why, /*all_devices=*/scope.shared, host_devices);
        const uint64_t host_cap = !known ? ~uint64_t(0) : scope.shared ? shared_host_vmm_cap(budget) : budget;
        uint64_t cur_safe = host_cap;
        if constexpr (platform::kBoundHostRegistration) {
            MappedVram vram;
            if (query_mapped_vram(scope, host_devices, card_slots, vram))
                cur_safe = std::min(cur_safe, vram.pin_limit());
            else
                cur_safe = 0;
        }
        if (track.budget_known) {
            const uint64_t tracked =
                track.initial_budget > track.pinned ? track.initial_budget - track.pinned : 0;
            cur_safe = std::min(cur_safe, tracked);
        }
        if (cur_safe == ~uint64_t(0)) return false;
        limit = cur_safe;
        return true;
    }
}

RamAllocation::~RamAllocation() { reset(); }

RamAllocation::RamAllocation(RamAllocation&& other) noexcept { *this = std::move(other); }

RamAllocation& RamAllocation::operator=(RamAllocation&& other) noexcept {
    if (this == &other) return *this;
    reset();
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
    capacity_ = std::exchange(other.capacity_, 0);
    allocation_pinned_ = std::exchange(other.allocation_pinned_, false);
    vmm_shared_ = std::exchange(other.vmm_shared_, false);
    vmm_device_ = std::exchange(other.vmm_device_, -1);
    return *this;
}

bool RamAllocation::allocate(uint64_t bytes, bool pin, bool huge, bool all_devices,
                             const std::vector<int>* host_devices, uint64_t card_slots) {
    reset();
    if (!bytes) return true;
    if (bytes > SIZE_MAX - ((2ull << 20) - 1)) return false;
    if constexpr (platform::kPreferHostVmm) {
        if (pin && vmm::host_granularity() > 0) {
            std::lock_guard<std::mutex> lk(g_host_vmm_mu);
            const HostVmmScope scope = resolve_host_vmm_scope(all_devices, host_devices);
            HostVmmTrack& track = scope.shared ? g_host_vmm_shared : g_host_vmm_dev[scope.cur_dev];
            uint64_t budget = 0;
            std::string why;
            const bool known = host_vmm_pin_budget(budget, why, /*all_devices=*/scope.shared, host_devices);
            const uint64_t host_cap = !known ? ~uint64_t(0) : scope.shared ? shared_host_vmm_cap(budget) : budget;
            uint64_t cur_safe = host_cap;
            if constexpr (platform::kBoundHostRegistration) {
                MappedVram vram;
                if (query_mapped_vram(scope, host_devices, card_slots, vram))
                    cur_safe = std::min(cur_safe, vram.pin_limit());
                else
                    cur_safe = 0;
            }
            if (track.pinned == 0) {
                track.budget_known = cur_safe != ~uint64_t(0);
                track.initial_budget = cur_safe;
            }
            uint64_t remaining = cur_safe;
            if (track.budget_known) {
                const uint64_t tracked =
                    track.initial_budget > track.pinned ? track.initial_budget - track.pinned : 0;
                remaining = std::min(remaining, tracked);
            }
            vmm_shared_ = scope.shared;
            vmm_device_ = scope.shared ? -1 : scope.cur_dev;
            if (!track.refused && (cur_safe == ~uint64_t(0) || bytes <= remaining)) {
                data_ = vmm::alloc_host(bytes, capacity_);
                if (data_ != nullptr) {
                    allocation_pinned_ = true;
                    track.pinned += capacity_;
                } else {
                    track.refused = true;
                }
            }
        }
    } else {
        (void) all_devices;
        (void) host_devices;
        (void) card_slots;
    }
    if (!data_) {
        data_ = alloc_ram(bytes, huge);
        if (data_) capacity_ = ram_padded(bytes);
    }
    if (!data_) return false;
    bytes_ = bytes;
    return true;
}

void RamAllocation::reset() {
    if (allocation_pinned_) {
        vmm::free_host(data_, capacity_);
        std::lock_guard<std::mutex> lk(g_host_vmm_mu);
        HostVmmTrack& track = vmm_shared_
            ? g_host_vmm_shared
            : g_host_vmm_dev[vmm_device_ >= 0 && vmm_device_ < kMaxTrackedDevices ? vmm_device_ : 0];
        track.pinned = track.pinned > capacity_ ? track.pinned - capacity_ : 0;
        if (track.pinned == 0) {
            track.budget_known = false;
            track.initial_budget = 0;
            track.refused = false;
        }
    } else {
        platform::free_aligned(data_);
    }
    data_ = nullptr;
    bytes_ = capacity_ = 0;
    allocation_pinned_ = false;
    vmm_shared_ = false;
    vmm_device_ = -1;
}

RamPin pin_ram(const RamAllocation& allocation, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (device) *device = nullptr;
    if (!allocation.data()) return {};
    if (allocation.allocation_pinned()) {
        RamPin p;
        p.registered_bytes = allocation.capacity();
        p.allocation_backed = true;
        if (device) *device = allocation.data();
        return p;
    }
    return pin_ram(allocation.data(), allocation.capacity(), allocation.bytes(), bounds, mapped, device);
}

std::vector<RamPin> pin_ram_spans(const std::vector<RamAllocation>& allocations, bool mapped) {
    std::vector<uint8_t*> ordinary;
    std::vector<uint64_t> bytes;
    bool has_ordinary = false;
    for (const auto& a : allocations) {
        ordinary.push_back(a.allocation_pinned() ? nullptr : a.data());
        bytes.push_back(a.bytes());
        has_ordinary = has_ordinary || ordinary.back() != nullptr;
    }
    auto pins = has_ordinary ? pin_ram_spans(ordinary, bytes, mapped) : std::vector<RamPin>(allocations.size());
    for (size_t i = 0; i < allocations.size(); ++i)
        if (allocations[i].allocation_pinned()) pins[i] = pin_ram(allocations[i], {}, mapped);
    return pins;
}

std::vector<RamPin> pin_ram_spans(const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, bool mapped) {
    uint64_t budget = 0;
    std::string why;
    const size_t n = std::min(spans.size(), bytes.size());
    const bool known = platform::kBoundHostRegistration ? host_pin_budget(budget, why) : platform::pin_budget(budget, why);
    std::vector<RamPin> pins(spans.size());
    uint64_t pinned = 0;
    prefault_spans(spans, bytes, n);
    if constexpr (platform::kBoundHostRegistration) {
        {
            std::lock_guard<std::mutex> lk(g_host_vmm_mu);
            const auto apply_track = [&](const HostVmmTrack& t) {
                if (t.budget_known) {
                    const uint64_t tracked = t.initial_budget > t.pinned ? t.initial_budget - t.pinned : 0;
                    if (known) budget = std::min(budget, tracked);
                }
            };
            apply_track(g_host_vmm_shared);
            for (const HostVmmTrack& t : g_host_vmm_dev) apply_track(t);
        }
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            // Adapter usage can lag registration; also charge each span against the initial allowance.
            const uint64_t remaining = known ? (budget > pinned ? budget - pinned : 0) : ~uint64_t(0);
            pins[i] = pin_ram_bounded(spans[i], padded, bytes[i], {}, mapped, nullptr, remaining,
                                      /*already_prefaulted=*/true);
            pinned += pins[i].registered_bytes;
        }
    } else {
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i)
            if (spans[i] != nullptr) total += ram_padded(bytes[i]);
        const bool limited = known && budget < total;
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            const bool room = !limited || (pinned <= budget && padded <= budget - pinned);
            pins[i] = pin_ram_impl(spans[i], room ? padded : 0, bytes[i], {}, mapped, nullptr,
                                   /*already_prefaulted=*/true);
            pinned += pins[i].registered_bytes;
        }
    }
    return pins;
}

}  // namespace basalt::core
