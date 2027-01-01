// src/core/green_ctx.cpp - see include/basalt/core/green_ctx.hpp.
#include "basalt/core/green_ctx.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/system.hpp"

#include <cuda.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace basalt::core {
namespace {

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

int64_t align_down_i64(int64_t v, int64_t a) noexcept {
    return (v / a) * a;
}

int64_t align_up_i64(int64_t v, int64_t a) noexcept {
    return ((v + a - 1) / a) * a;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
struct GreenCtxDriverApi {
    using FnInit = CUresult(CUDAAPI*)(unsigned int);
    using FnDeviceGet = CUresult(CUDAAPI*)(CUdevice*, int);
    using FnDeviceGetAttribute = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
    using FnDeviceGetDevResource = CUresult(CUDAAPI*)(CUdevice, CUdevResource*, CUdevResourceType);
    using FnDevSmResourceSplitByCount = CUresult(CUDAAPI*)(CUdevResource*, unsigned int*, const CUdevResource*,
                                                           CUdevResource*, unsigned int, unsigned int);
    using FnDevResourceGenerateDesc = CUresult(CUDAAPI*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
    using FnGreenCtxCreate = CUresult(CUDAAPI*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
    using FnGreenCtxDestroy = CUresult(CUDAAPI*)(CUgreenCtx);
    using FnGreenCtxStreamCreate = CUresult(CUDAAPI*)(CUstream*, CUgreenCtx, unsigned int, int);
    using FnStreamDestroy = CUresult(CUDAAPI*)(CUstream);
    using FnGetErrorString = CUresult(CUDAAPI*)(CUresult, const char**);

    platform::DynLib lib;
    FnInit init = nullptr;
    FnDeviceGet device_get = nullptr;
    FnDeviceGetAttribute device_get_attribute = nullptr;
    FnDeviceGetDevResource device_get_dev_resource = nullptr;
    FnDevSmResourceSplitByCount dev_sm_resource_split_by_count = nullptr;
    FnDevResourceGenerateDesc dev_resource_generate_desc = nullptr;
    FnGreenCtxCreate green_ctx_create = nullptr;
    FnGreenCtxDestroy green_ctx_destroy = nullptr;
    FnGreenCtxStreamCreate green_ctx_stream_create = nullptr;
    FnStreamDestroy stream_destroy = nullptr;
    FnGetErrorString get_error_string = nullptr;
    bool attempted = false;
    bool ready = false;
    std::string why;

    std::string err_text(CUresult r) const {
        const char* s = nullptr;
        if (get_error_string && get_error_string(r, &s) == CUDA_SUCCESS && s != nullptr) return s;
        return "CUDA driver error " + std::to_string(static_cast<int>(r));
    }
};

GreenCtxDriverApi& driver_api() {
    static GreenCtxDriverApi api;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (api.attempted) return api;
    api.attempted = true;
    api.lib = platform::DynLib::open_cuda_driver();
    if (!api.lib) {
        api.why = "CUDA driver library could not be loaded";
        return api;
    }
    api.init = api.lib.sym<GreenCtxDriverApi::FnInit>("cuInit");
    api.device_get = api.lib.sym<GreenCtxDriverApi::FnDeviceGet>("cuDeviceGet");
    api.device_get_attribute = api.lib.sym<GreenCtxDriverApi::FnDeviceGetAttribute>("cuDeviceGetAttribute");
    api.device_get_dev_resource = api.lib.sym<GreenCtxDriverApi::FnDeviceGetDevResource>("cuDeviceGetDevResource");
    api.dev_sm_resource_split_by_count =
        api.lib.sym<GreenCtxDriverApi::FnDevSmResourceSplitByCount>("cuDevSmResourceSplitByCount");
    api.dev_resource_generate_desc =
        api.lib.sym<GreenCtxDriverApi::FnDevResourceGenerateDesc>("cuDevResourceGenerateDesc");
    api.green_ctx_create = api.lib.sym<GreenCtxDriverApi::FnGreenCtxCreate>("cuGreenCtxCreate");
    api.green_ctx_destroy = api.lib.sym<GreenCtxDriverApi::FnGreenCtxDestroy>("cuGreenCtxDestroy");
    api.green_ctx_stream_create = api.lib.sym<GreenCtxDriverApi::FnGreenCtxStreamCreate>("cuGreenCtxStreamCreate");
    api.stream_destroy = api.lib.sym<GreenCtxDriverApi::FnStreamDestroy>("cuStreamDestroy_v2");
    if (!api.stream_destroy) api.stream_destroy = api.lib.sym<GreenCtxDriverApi::FnStreamDestroy>("cuStreamDestroy");
    api.get_error_string = api.lib.sym<GreenCtxDriverApi::FnGetErrorString>("cuGetErrorString");

    if (!api.init || !api.device_get || !api.device_get_attribute || !api.device_get_dev_resource ||
        !api.dev_sm_resource_split_by_count || !api.dev_resource_generate_desc || !api.green_ctx_create ||
        !api.green_ctx_destroy || !api.green_ctx_stream_create || !api.stream_destroy) {
        api.why = "installed CUDA driver does not expose green context APIs";
        return api;
    }
    api.ready = true;
    return api;
}
#endif

}  // namespace

GreenCtxSplitPlan plan_green_ctx_split(int total_sms, int decode_pct, int min_decode_sms, int min_bg_sms,
                                       int alignment) noexcept {
    GreenCtxSplitPlan p{};
    p.total_sms = total_sms;
    if (total_sms <= 0 || alignment <= 0 || min_decode_sms <= 0 || min_bg_sms <= 0) return p;

    const int64_t tot = total_sms;
    const int64_t aln = alignment;
    const int64_t min_dec = align_up_i64(min_decode_sms, aln);
    const int64_t min_bg = align_up_i64(min_bg_sms, aln);
    const int64_t usable = align_down_i64(tot, aln);
    if (usable < min_dec + min_bg) return p;

    const int64_t pct = std::clamp<int64_t>(decode_pct, 1, 99);
    const int64_t raw_dec = (tot * pct + 50) / 100;
    const int64_t max_dec = usable - min_bg;
    int64_t dec = align_down_i64(raw_dec, aln);
    if (dec < min_dec) dec = min_dec;
    if (dec > max_dec) dec = max_dec;

    const int64_t bg = align_down_i64(tot - dec, aln);
    if (dec < min_dec || bg < min_bg || dec + bg > tot || dec > std::numeric_limits<int>::max() ||
        bg > std::numeric_limits<int>::max()) {
        return p;
    }

    p.decode_sms = static_cast<int>(dec);
    p.bg_sms = static_cast<int>(bg);
    p.unused_sms = static_cast<int>(tot - (dec + bg));
    p.valid = true;
    return p;
}

std::optional<bool> parse_green_ctx_env(const char* env_value) noexcept {
    if (env_value == nullptr) return std::nullopt;
    const std::string_view v = trim_ascii(env_value);
    if (v.empty()) return std::nullopt;
    if (v == "0" || iequals_ascii(v, "false") || iequals_ascii(v, "off") || iequals_ascii(v, "no")) return false;
    if (v == "1" || iequals_ascii(v, "true") || iequals_ascii(v, "on") || iequals_ascii(v, "yes")) return true;
    return std::nullopt;
}

bool green_ctx_requested(bool cli_flag, const char* env_override) noexcept {
    if (const std::optional<bool> ov = parse_green_ctx_env(env_override); ov.has_value()) return *ov;
    return cli_flag;
}

bool green_ctx_enabled() noexcept {
    const std::optional<std::string> env = platform::env_get(kGreenCtxEnvVar);
    return green_ctx_requested(diagnostics().green_ctx, env ? env->c_str() : nullptr);
}

GreenCtxPair::~GreenCtxPair() {
    reset();
}

GreenCtxPair::GreenCtxPair(GreenCtxPair&& other) noexcept
    : device_(other.device_),
      active_(other.active_),
      decode_sms_(other.decode_sms_),
      bg_sms_(other.bg_sms_),
      decode_ctx_(other.decode_ctx_),
      bg_ctx_(other.bg_ctx_),
      decode_stream_(other.decode_stream_),
      bg_stream_(other.bg_stream_),
      status_(std::move(other.status_)) {
    other.device_ = -1;
    other.active_ = false;
    other.decode_sms_ = 0;
    other.bg_sms_ = 0;
    other.decode_ctx_ = nullptr;
    other.bg_ctx_ = nullptr;
    other.decode_stream_ = nullptr;
    other.bg_stream_ = nullptr;
    other.status_ = "moved";
}

GreenCtxPair& GreenCtxPair::operator=(GreenCtxPair&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = other.device_;
        active_ = other.active_;
        decode_sms_ = other.decode_sms_;
        bg_sms_ = other.bg_sms_;
        decode_ctx_ = other.decode_ctx_;
        bg_ctx_ = other.bg_ctx_;
        decode_stream_ = other.decode_stream_;
        bg_stream_ = other.bg_stream_;
        status_ = std::move(other.status_);
        other.device_ = -1;
        other.active_ = false;
        other.decode_sms_ = 0;
        other.bg_sms_ = 0;
        other.decode_ctx_ = nullptr;
        other.bg_ctx_ = nullptr;
        other.decode_stream_ = nullptr;
        other.bg_stream_ = nullptr;
        other.status_ = "moved";
    }
    return *this;
}

void GreenCtxPair::reset() noexcept {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
    if (decode_stream_ || bg_stream_ || decode_ctx_ || bg_ctx_) {
        GreenCtxDriverApi& api = driver_api();
        if (api.ready) {
            if (decode_stream_) (void) api.stream_destroy(reinterpret_cast<CUstream>(decode_stream_));
            if (bg_stream_) (void) api.stream_destroy(reinterpret_cast<CUstream>(bg_stream_));
            if (decode_ctx_) (void) api.green_ctx_destroy(static_cast<CUgreenCtx>(decode_ctx_));
            if (bg_ctx_) (void) api.green_ctx_destroy(static_cast<CUgreenCtx>(bg_ctx_));
        }
    }
#endif
    device_ = -1;
    active_ = false;
    decode_sms_ = 0;
    bg_sms_ = 0;
    decode_ctx_ = nullptr;
    bg_ctx_ = nullptr;
    decode_stream_ = nullptr;
    bg_stream_ = nullptr;
    status_ = "disabled";
}

bool GreenCtxPair::init(int device_ordinal, const GreenCtxConfig& cfg, std::string& note) {
    reset();
    if (!cfg.enabled) {
        status_ = "disabled";
        note = status_;
        return false;
    }
    if (device_ordinal < 0) {
        status_ = "invalid device ordinal " + std::to_string(device_ordinal);
        note = status_;
        return false;
    }
#if !defined(CUDA_VERSION) || CUDA_VERSION < 12040
    status_ = "built without CUDA 12.4+ green context headers";
    note = status_;
    return false;
#else
    GreenCtxDriverApi& api = driver_api();
    if (!api.ready) {
        status_ = api.why;
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    // Ensure the CUDA runtime has bound the device primary context before driver resource queries, while restoring
    // the caller's active device on exit.
    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        prev_dev = -1;
    }
    if (const cudaError_t se = cudaSetDevice(device_ordinal); se != cudaSuccess) {
        (void) cudaGetLastError();
        status_ = std::string("cudaSetDevice failed: ") + cudaGetErrorString(se);
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }
    struct RestoreDevice {
        int prev;
        int cur;
        ~RestoreDevice() {
            if (prev >= 0 && prev != cur) {
                if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
            }
        }
    } restore_dev{prev_dev, device_ordinal};
    if (const CUresult r = api.init(0u); r != CUDA_SUCCESS) {
        status_ = "cuInit failed: " + api.err_text(r);
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    CUdevice dev = 0;
    if (const CUresult r = api.device_get(&dev, device_ordinal); r != CUDA_SUCCESS) {
        status_ = "cuDeviceGet failed: " + api.err_text(r);
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    int cc_major = 0;
    if (const CUresult r = api.device_get_attribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        r != CUDA_SUCCESS) {
        status_ = "cuDeviceGetAttribute(cc_major) failed: " + api.err_text(r);
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }
    if (cc_major < 9) {
        status_ = "compute capability " + std::to_string(cc_major) + ".x does not support 8-SM green context splits";
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    CUdevResource full_sm{};
    if (const CUresult r = api.device_get_dev_resource(dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM); r != CUDA_SUCCESS) {
        status_ = "cuDeviceGetDevResource(SM) failed: " + api.err_text(r);
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    const int total_sms = static_cast<int>(full_sm.sm.smCount);
    const GreenCtxSplitPlan plan =
        plan_green_ctx_split(total_sms, cfg.decode_pct, cfg.min_decode_sms, cfg.min_bg_sms, kGreenCtxSmAlignment);
    if (!plan.valid) {
        status_ = "GPU has " + std::to_string(total_sms) + " SMs, insufficient for disjoint 2-way 8-SM split";
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    // Partition 1: decode SMs carved out of full_sm, leaving strictly disjoint `remaining` for partition 2.
    CUdevResource decode_res{};
    CUdevResource rem_res{};
    unsigned int nb_dec = 1;
    unsigned int split_flags = 0u;
    CUresult sr = api.dev_sm_resource_split_by_count(&decode_res, &nb_dec, &full_sm, &rem_res, split_flags,
                                                     static_cast<unsigned int>(plan.decode_sms));
    auto dec_split_ok = [&](CUresult r) {
        return r == CUDA_SUCCESS && nb_dec == 1u && decode_res.type == CU_DEV_RESOURCE_TYPE_SM &&
               (decode_res.sm.smCount % kGreenCtxSmAlignment) == 0u &&
               rem_res.type == CU_DEV_RESOURCE_TYPE_SM &&
               rem_res.sm.smCount >= static_cast<unsigned int>(plan.bg_sms);
    };
    if (!dec_split_ok(sr)) {
        split_flags = CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING;
        nb_dec = 1;
        decode_res = {};
        rem_res = {};
        sr = api.dev_sm_resource_split_by_count(&decode_res, &nb_dec, &full_sm, &rem_res, split_flags,
                                                static_cast<unsigned int>(plan.decode_sms));
    }
    if (!dec_split_ok(sr)) {
        status_ = sr != CUDA_SUCCESS
                      ? ("cuDevSmResourceSplitByCount(decode) failed: " + api.err_text(sr))
                      : ("cuDevSmResourceSplitByCount(decode) returned unusable partition (groups=" +
                         std::to_string(nb_dec) + ", decode_sms=" + std::to_string(decode_res.sm.smCount) +
                         ", rem_sms=" + std::to_string(rem_res.sm.smCount) + ")");
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    // Partition 2: obtain an 8-SM-aligned background green context strictly from `rem_res` so neither context shares
    // SMs with the primary context or with each other. Never accept an unaligned remainder partition.
    CUdevResource bg_res{};
    bool bg_ok = false;
    if ((rem_res.sm.smCount % kGreenCtxSmAlignment) == 0u &&
        rem_res.sm.smCount >= static_cast<unsigned int>(plan.bg_sms)) {
        bg_res = rem_res;
        bg_ok = true;
    } else {
        CUdevResource bg_split{};
        unsigned int nb_bg = 1;
        const CUresult br = api.dev_sm_resource_split_by_count(&bg_split, &nb_bg, &rem_res, nullptr, split_flags,
                                                               static_cast<unsigned int>(plan.bg_sms));
        if (br == CUDA_SUCCESS && nb_bg == 1u && bg_split.type == CU_DEV_RESOURCE_TYPE_SM &&
            (bg_split.sm.smCount % kGreenCtxSmAlignment) == 0u &&
            bg_split.sm.smCount >= static_cast<unsigned int>(plan.bg_sms)) {
            bg_res = bg_split;
            bg_ok = true;
        }
    }
    if (!bg_ok) {
        status_ = "remainder SM resource (" + std::to_string(rem_res.sm.smCount) +
                  " SMs) could not form an 8-SM-aligned background green context";
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    CUdevResourceDesc dec_desc = nullptr;
    CUdevResourceDesc bg_desc = nullptr;
    if (const CUresult r = api.dev_resource_generate_desc(&dec_desc, &decode_res, 1u); r != CUDA_SUCCESS) {
        status_ = "cuDevResourceGenerateDesc(decode) failed: " + api.err_text(r);
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }
    if (const CUresult r = api.dev_resource_generate_desc(&bg_desc, &bg_res, 1u); r != CUDA_SUCCESS) {
        status_ = "cuDevResourceGenerateDesc(bg) failed: " + api.err_text(r);
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    }

    CUgreenCtx dec_ctx = nullptr;
    CUgreenCtx bg_ctx = nullptr;
    CUstream dec_st = nullptr;
    CUstream bg_st = nullptr;

    auto cleanup_fail = [&](const std::string& msg) {
        if (dec_st) (void) api.stream_destroy(dec_st);
        if (bg_st) (void) api.stream_destroy(bg_st);
        if (dec_ctx) (void) api.green_ctx_destroy(dec_ctx);
        if (bg_ctx) (void) api.green_ctx_destroy(bg_ctx);
        status_ = msg;
        note = status_;
        basalt::log::warn("basalt green_ctx", "device %d fallback to primary context: %s", device_ordinal,
                          status_.c_str());
        return false;
    };

    if (const CUresult r = api.green_ctx_create(&dec_ctx, dec_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
        r != CUDA_SUCCESS) {
        return cleanup_fail("cuGreenCtxCreate(decode) failed: " + api.err_text(r));
    }
    if (const CUresult r = api.green_ctx_create(&bg_ctx, bg_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
        r != CUDA_SUCCESS) {
        return cleanup_fail("cuGreenCtxCreate(bg) failed: " + api.err_text(r));
    }

    int least_prio = 0, greatest_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) != cudaSuccess) {
        (void) cudaGetLastError();
        least_prio = 0;
        greatest_prio = 0;
    }
    if (const CUresult r = api.green_ctx_stream_create(&dec_st, dec_ctx, CU_STREAM_NON_BLOCKING, greatest_prio);
        r != CUDA_SUCCESS) {
        return cleanup_fail("cuGreenCtxStreamCreate(decode) failed: " + api.err_text(r));
    }
    if (const CUresult r = api.green_ctx_stream_create(&bg_st, bg_ctx, CU_STREAM_NON_BLOCKING, least_prio);
        r != CUDA_SUCCESS) {
        return cleanup_fail("cuGreenCtxStreamCreate(bg) failed: " + api.err_text(r));
    }

    device_ = device_ordinal;
    decode_sms_ = static_cast<int>(decode_res.sm.smCount);
    bg_sms_ = static_cast<int>(bg_res.sm.smCount);
    decode_ctx_ = static_cast<void*>(dec_ctx);
    bg_ctx_ = static_cast<void*>(bg_ctx);
    decode_stream_ = reinterpret_cast<cudaStream_t>(dec_st);
    bg_stream_ = reinterpret_cast<cudaStream_t>(bg_st);
    active_ = true;
    status_ = "active (decode=" + std::to_string(decode_sms_) + " SMs, bg=" + std::to_string(bg_sms_) +
              " SMs of " + std::to_string(total_sms) + ")";
    note = status_;
    basalt::log::info("basalt green_ctx", "device %d disjoint 2-way green contexts %s", device_ordinal,
                      status_.c_str());
    return true;
#endif
}

GreenCtxPair* maybe_device_green_ctx(int device_ordinal) {
    if (!green_ctx_enabled() || device_ordinal < 0) return nullptr;
    struct Entry {
        bool attempted = false;
        GreenCtxPair pair;
    };
    static std::mutex mu;
    static std::unordered_map<int, std::unique_ptr<Entry>> by_dev;
    std::lock_guard<std::mutex> lk(mu);
    std::unique_ptr<Entry>& slot = by_dev[device_ordinal];
    if (!slot) slot = std::make_unique<Entry>();
    if (!slot->attempted) {
        slot->attempted = true;
        GreenCtxConfig cfg{};
        cfg.enabled = true;
        std::string note;
        (void) slot->pair.init(device_ordinal, cfg, note);
    }
    return slot->pair.active() ? &slot->pair : nullptr;
}

}  // namespace basalt::core
