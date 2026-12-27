// src/models/deepseek41/batch_graphs.hpp - Per-card bounded LRU CUDA graph cache for DeepSeek-V4.1 batch decode.
//
// Each compute card `c` owns an independent CardBatchGraphs instance (zero cross-card contention under N-stage
// SplitPipe). Captured batch graphs reference only card-shared fixed pointers (WindowRows, CardScratch, SharedTier,
// DsModel dense weights) and device-indirect per-segment attention metadata uploaded once per card per window, so all
// sessions reuse the same cached graphs regardless of which session leads the batch.
#pragma once

#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/dev_moe_policy.hpp"
#include "models/deepseek41/graph_cache_policy.hpp"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <exception>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

struct CardBatchGraphs {
    enum class StageLaunchStatus {
        Launched,
        FallbackPerLayer,
        Error,
    };

    struct LayerSlot {
        cudaGraphExec_t part[2] = {nullptr, nullptr};
        bool oom_skip[2] = {false, false};
        bool with_prev_tail = false;
    };

    struct StageSlot {
        int lo = -1;
        int hi = -1;
        cudaGraphExec_t exec = nullptr;
        bool oom_skip = false;
        bool with_prev_tail = false;
        bool with_pred = false;
        bool with_drafter = false;
    };

    struct Bucket {
        int key = -1;
        std::vector<LayerSlot> layers;
        std::array<StageSlot, (size_t) kDevStageMaxSpans> stages{};
        cudaGraphExec_t head[2] = {nullptr, nullptr};
        bool head_oom_skip[2] = {false, false};
    };

    int dev = 0;
    int il_lo = 0;
    int nl_card = 0;
    BatchGraphLru<kBatchMaxCachedBuckets> lru;
    std::array<Bucket, (size_t) kBatchMaxCachedBuckets> slots{};
    bool pdl_force_off = false;
    bool oom_warned = false;
    int live_count = 0;
    int capture_count = 0;
    int capture_attempts = 0;
    int eviction_count = 0;
    double capture_ms_total = 0.0;

    CardBatchGraphs(int device, int first_layer, int num_layers)
        : dev(device), il_lo(first_layer), nl_card(num_layers) {}

    ~CardBatchGraphs() { clear(); }

    CardBatchGraphs(const CardBatchGraphs&) = delete;
    CardBatchGraphs& operator=(const CardBatchGraphs&) = delete;

    int cached_buckets() const { return lru.size(); }
    int live_graphs() const { return live_count; }

    Bucket* find_bucket(int key) {
        for (Bucket& b : slots)
            if (b.key == key) return &b;
        return nullptr;
    }

    bool destroy_bucket(Bucket& b, cudaStream_t sync_stream) {
        bool any = false;
        for (const LayerSlot& ls : b.layers)
            if (ls.part[0] || ls.part[1]) {
                any = true;
                break;
            }
        if (!any) {
            for (const StageSlot& ss : b.stages)
                if (ss.exec) {
                    any = true;
                    break;
                }
        }
        if (!any && (b.head[0] || b.head[1])) any = true;
        if (any) {
            core::OnDevice here(dev);
            if (sync_stream) (void) cudaStreamSynchronize(sync_stream);
            for (LayerSlot& ls : b.layers) {
                for (cudaGraphExec_t& e : ls.part) {
                    if (e) {
                        (void) cudaGraphExecDestroy(e);
                        e = nullptr;
                        --live_count;
                    }
                }
                ls.oom_skip[0] = ls.oom_skip[1] = false;
                ls.with_prev_tail = false;
            }
            for (StageSlot& ss : b.stages) {
                if (ss.exec) {
                    (void) cudaGraphExecDestroy(ss.exec);
                    ss.exec = nullptr;
                    --live_count;
                }
                ss = StageSlot{};
            }
            for (cudaGraphExec_t& e : b.head) {
                if (e) {
                    (void) cudaGraphExecDestroy(e);
                    e = nullptr;
                    --live_count;
                }
            }
            b.head_oom_skip[0] = b.head_oom_skip[1] = false;
        } else {
            for (LayerSlot& ls : b.layers) {
                ls.oom_skip[0] = ls.oom_skip[1] = false;
                ls.with_prev_tail = false;
            }
            for (StageSlot& ss : b.stages) ss = StageSlot{};
            b.head_oom_skip[0] = b.head_oom_skip[1] = false;
        }
        b.key = -1;
        return any;
    }

    Bucket& touch_bucket(int key, cudaStream_t sync_stream) {
        const int victim = lru.touch(key);
        if (victim >= 0) {
            if (Bucket* vb = find_bucket(victim)) {
                if (destroy_bucket(*vb, sync_stream)) ++eviction_count;
                if ((int) vb->layers.size() != nl_card) vb->layers.assign((size_t) nl_card, LayerSlot{});
                vb->key = key;
                return *vb;
            }
        }
        if (Bucket* hit = find_bucket(key)) return *hit;
        for (Bucket& b : slots) {
            if (b.key == -1) {
                if ((int) b.layers.size() != nl_card) b.layers.assign((size_t) nl_card, LayerSlot{});
                b.key = key;
                return b;
            }
        }
        // Unreachable while lru.size() <= kBatchMaxCachedBuckets; keep total safety anyway.
        Bucket& fallback = slots[0];
        if (destroy_bucket(fallback, sync_stream)) ++eviction_count;
        if ((int) fallback.layers.size() != nl_card) fallback.layers.assign((size_t) nl_card, LayerSlot{});
        fallback.key = key;
        return fallback;
    }

    bool evict_other_buckets(int keep_key, cudaStream_t sync_stream) {
        bool freed = false;
        for (;;) {
            const int victim = lru.pop_lru_other(keep_key);
            if (victim < 0) break;
            if (Bucket* vb = find_bucket(victim)) {
                if (destroy_bucket(*vb, sync_stream)) {
                    freed = true;
                    ++eviction_count;
                }
            }
        }
        return freed;
    }

    StageSlot* find_or_alloc_stage(Bucket& b, int lo, int hi, bool with_prev_tail, bool with_pred, bool with_drafter,
                                   cudaStream_t sync_stream) {
        for (StageSlot& ss : b.stages) {
            if (ss.lo == lo && ss.hi == hi) {
                if (ss.exec && (ss.with_prev_tail != with_prev_tail || ss.with_pred != with_pred ||
                                ss.with_drafter != with_drafter)) {
                    core::OnDevice here(dev);
                    if (sync_stream) (void) cudaStreamSynchronize(sync_stream);
                    (void) cudaGraphExecDestroy(ss.exec);
                    ss.exec = nullptr;
                    --live_count;
                    ss.oom_skip = false;
                }
                ss.with_prev_tail = with_prev_tail;
                ss.with_pred = with_pred;
                ss.with_drafter = with_drafter;
                return &ss;
            }
        }
        for (StageSlot& ss : b.stages) {
            if (ss.lo == -1) {
                ss.lo = lo;
                ss.hi = hi;
                ss.exec = nullptr;
                ss.oom_skip = false;
                ss.with_prev_tail = with_prev_tail;
                ss.with_pred = with_pred;
                ss.with_drafter = with_drafter;
                return &ss;
            }
        }
        return nullptr;
    }

    void reset_layer_part(Bucket& b, int local_il, int part, cudaStream_t sync_stream) {
        LayerSlot& ls = b.layers[(size_t) local_il];
        ls.oom_skip[(size_t) part] = false;
        cudaGraphExec_t& e = ls.part[(size_t) part];
        if (!e) return;
        core::OnDevice here(dev);
        if (sync_stream) (void) cudaStreamSynchronize(sync_stream);
        (void) cudaGraphExecDestroy(e);
        e = nullptr;
        --live_count;
    }

    void clear(cudaStream_t sync_stream = nullptr) {
        if (live_count > 0) {
            core::OnDevice here(dev);
            if (sync_stream) (void) cudaStreamSynchronize(sync_stream);
            for (Bucket& b : slots) {
                for (LayerSlot& ls : b.layers) {
                    for (cudaGraphExec_t& e : ls.part) {
                        if (e) {
                            (void) cudaGraphExecDestroy(e);
                            e = nullptr;
                        }
                    }
                    ls.oom_skip[0] = ls.oom_skip[1] = false;
                    ls.with_prev_tail = false;
                }
                for (StageSlot& ss : b.stages) {
                    if (ss.exec) {
                        (void) cudaGraphExecDestroy(ss.exec);
                        ss.exec = nullptr;
                    }
                    ss = StageSlot{};
                }
                for (cudaGraphExec_t& e : b.head) {
                    if (e) {
                        (void) cudaGraphExecDestroy(e);
                        e = nullptr;
                    }
                }
                b.head_oom_skip[0] = b.head_oom_skip[1] = false;
                b.key = -1;
            }
            live_count = 0;
        } else {
            for (Bucket& b : slots) {
                for (LayerSlot& ls : b.layers) {
                    ls.oom_skip[0] = ls.oom_skip[1] = false;
                    ls.with_prev_tail = false;
                }
                for (StageSlot& ss : b.stages) ss = StageSlot{};
                b.head_oom_skip[0] = b.head_oom_skip[1] = false;
                b.key = -1;
            }
        }
        lru.clear();
    }

    template <class BodyFn, class InstantiatorFn, class EvictExternalFn>
    bool run_slot_impl(cudaGraphExec_t& exec, bool& oom_skip, int key, cudaStream_t stream, bool allow_capture,
                       std::string& err, BodyFn&& body, InstantiatorFn&& instantiate, EvictExternalFn&& evict_external) {
        if (exec) {
            const cudaError_t le = core::window_sync::timed_graph_launch(exec, stream);
            if (le != cudaSuccess) {
                err = std::string("batch graph launch: ") + cudaGetErrorString(le);
                return false;
            }
            return true;
        }
        if (!allow_capture || oom_skip) {
            kernels::PdlScope pdl(!pdl_force_off && kernels::pdl_requested(), /*first_plain=*/true);
            try {
                if (!body()) return false;
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
            const cudaError_t ee = cudaGetLastError();
            if (ee != cudaSuccess) {
                err = std::string("batch eager launch: ") + cudaGetErrorString(ee);
                return false;
            }
            return true;
        }
        const auto cap_t0 = std::chrono::steady_clock::now();
        struct CapTimer {
            double& total;
            std::chrono::steady_clock::time_point t0;
            ~CapTimer() {
                total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        } cap_timer{capture_ms_total, cap_t0};
        for (;;) {
            ++capture_attempts;
            const bool pdl_try = !pdl_force_off && kernels::pdl_requested();
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "cannot begin a batch graph capture";
                return false;
            }
            bool ok = false;
            {
                kernels::PdlScope pdl(pdl_try, /*first_plain=*/true);
                try {
                    ok = body();
                } catch (const std::exception& e) {
                    err = e.what();
                    ok = false;
                }
            }
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(stream, &g);
            if (!ok || ce != cudaSuccess) {
                if (g) cudaGraphDestroy(g);
                if (pdl_try) {
                    const char* why = ok ? cudaGetErrorString(ce) : err.c_str();
                    basalt::log::warn("basalt deepseek41",
                                      "batch graph capture failed with programmatic dependent launch (%s): recapturing without",
                                      why);
                    (void) cudaGetLastError();
                    err.clear();
                    pdl_force_off = true;
                    continue;
                }
                (void) cudaGetLastError();
                if (ok) err = std::string("batch graph capture: ") + cudaGetErrorString(ce);
                return false;
            }
            cudaError_t ci = cudaSuccess;
            const GraphInstantiateResult ir = instantiate_with_oom_fallback(
                oom_warned, ci,
                [&]() {
                    const cudaError_t e = instantiate(&exec, g);
                    if (e != cudaSuccess) {
                        if (exec) {
                            (void) cudaGraphExecDestroy(exec);
                            exec = nullptr;
                        }
                        (void) cudaGetLastError();
                    }
                    return e;
                },
                [](cudaError_t e) { return e == cudaSuccess; },
                [](cudaError_t e) { return e == cudaErrorMemoryAllocation; },
                [&]() {
                    bool freed = evict_other_buckets(key, stream);
                    if (evict_external()) freed = true;
                    return freed;
                });
            cudaGraphDestroy(g);
            if (ir.outcome == GraphInstantiateOutcome::Ready) {
                ++live_count;
                ++capture_count;
                break;
            }
            if (ir.outcome == GraphInstantiateOutcome::FallbackEager) {
                oom_skip = true;
                if (ir.warn_eager) {
                    basalt::log::warn("basalt deepseek41",
                                      "batch graph instantiate out of memory: falling back to eager launch");
                }
                kernels::PdlScope pdl(pdl_try, /*first_plain=*/true);
                try {
                    if (!body()) return false;
                } catch (const std::exception& e) {
                    err = e.what();
                    return false;
                }
                const cudaError_t ee = cudaGetLastError();
                if (ee != cudaSuccess) {
                    err = std::string("batch eager fallback: ") + cudaGetErrorString(ee);
                    return false;
                }
                return true;
            }
            if (pdl_try) {
                basalt::log::warn("basalt deepseek41",
                                  "batch graph instantiate failed with programmatic dependent launch (%s): recapturing without",
                                  cudaGetErrorString(ci));
                (void) cudaGetLastError();
                pdl_force_off = true;
                continue;
            }
            err = std::string("batch graph instantiate: ") + cudaGetErrorString(ci);
            return false;
        }
        const cudaError_t le = core::window_sync::timed_graph_launch(exec, stream);
        if (le != cudaSuccess) {
            err = std::string("batch graph launch: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }

    template <class BodyFn, class EvictExternalFn>
    bool run_slot(cudaGraphExec_t& exec, bool& oom_skip, int key, cudaStream_t stream, bool allow_capture,
                  std::string& err, BodyFn&& body, EvictExternalFn&& evict_external) {
        return run_slot_impl(
            exec, oom_skip, key, stream, allow_capture, err, std::forward<BodyFn>(body),
            [stream](cudaGraphExec_t* out, cudaGraph_t g) {
                const cudaError_t e = cudaGraphInstantiateWithFlags(out, g, cudaGraphInstantiateFlagUseNodePriority);
                if (e != cudaSuccess) return e;
                const cudaError_t ue = cudaGraphUpload(*out, stream);
                if (ue != cudaSuccess) {
                    (void) cudaGraphExecDestroy(*out);
                    *out = nullptr;
                    (void) cudaGetLastError();
                    return ue;
                }
                return cudaSuccess;
            },
            std::forward<EvictExternalFn>(evict_external));
    }

    template <class BodyFn>
    bool run_slot(cudaGraphExec_t& exec, bool& oom_skip, int key, cudaStream_t stream, bool allow_capture,
                  std::string& err, BodyFn&& body) {
        return run_slot(exec, oom_skip, key, stream, allow_capture, err, std::forward<BodyFn>(body),
                        []() { return false; });
    }

    // Whole-stage doorbell graphs fork child streams (mix_st_, row_st_, br_[]) and spin in ds41_dev_moe_miss_wait
    // waiting for an external miss_st stream. On CUDA 12.x, capturing a CE D2H/H2D memcpy, memset, or conditional
    // graph node alongside multi-stream forks inside such a graph deadlocks miss_st. Reject any forbidden node cleanly
    // before instantiate so a whole-stage doorbell graph can never silently wedge production.
    static bool stage_graph_has_forbidden_node(cudaGraph_t g, const char*& kind_out) {
        size_t n = 0;
        if (cudaGraphGetNodes(g, nullptr, &n) != cudaSuccess || n == 0) {
            (void) cudaGetLastError();
            return false;
        }
        std::vector<cudaGraphNode_t> nodes(n);
        if (cudaGraphGetNodes(g, nodes.data(), &n) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            cudaGraphNodeType t = cudaGraphNodeTypeEmpty;
            if (cudaGraphNodeGetType(nodes[i], &t) != cudaSuccess) {
                // On CUDA 12.8, cudaGraphNodeGetType returns cudaErrorUnknown (999) for cudaGraphNodeTypeConditional
                // nodes; fail closed so conditional or unrecognized graph nodes are always rejected safely.
                (void) cudaGetLastError();
                kind_out = "conditional/unknown";
                return true;
            }
            if (t == cudaGraphNodeTypeMemset) {
                kind_out = "memset";
                return true;
            }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            if (t == cudaGraphNodeTypeConditional) {
                kind_out = "conditional";
                return true;
            }
#endif
            if (t == cudaGraphNodeTypeMemcpy) {
                cudaMemcpy3DParms p{};
                if (cudaGraphMemcpyNodeGetParams(nodes[i], &p) != cudaSuccess) {
                    (void) cudaGetLastError();
                    kind_out = "memcpy";
                    return true;
                }
                if (p.kind != cudaMemcpyDeviceToDevice) {
                    kind_out = (p.kind == cudaMemcpyDeviceToHost)   ? "memcpy D2H"
                               : (p.kind == cudaMemcpyHostToDevice) ? "memcpy H2D"
                                                                    : "memcpy";
                    return true;
                }
            }
            if (t == cudaGraphNodeTypeGraph) {
                cudaGraph_t child = nullptr;
                if (cudaGraphChildGraphNodeGetGraph(nodes[i], &child) == cudaSuccess && child &&
                    stage_graph_has_forbidden_node(child, kind_out)) {
                    return true;
                }
                (void) cudaGetLastError();
            }
        }
        return false;
    }

    // Whole-stage graph capture/launch: never executes `body` eagerly on `!allow_capture` or OOM (which would risk
    // saturating the pushbuffer ahead of an active GPU miss doorbell). Instead returns `FallbackPerLayer` with zero
    // work launched so the caller runs the per-layer path cleanly.
    template <class BodyFn, class InstantiatorFn, class EvictExternalFn>
    StageLaunchStatus capture_and_launch_stage_impl(StageSlot& slot, int key, cudaStream_t stream, bool allow_capture,
                                                    std::string& err, BodyFn&& body, InstantiatorFn&& instantiate,
                                                    EvictExternalFn&& evict_external) {
        if (slot.exec) {
            const cudaError_t le = core::window_sync::timed_graph_launch(slot.exec, stream);
            if (le != cudaSuccess) {
                err = std::string("batch stage graph launch: ") + cudaGetErrorString(le);
                return StageLaunchStatus::Error;
            }
            return StageLaunchStatus::Launched;
        }
        if (!allow_capture || slot.oom_skip) return StageLaunchStatus::FallbackPerLayer;
        const auto cap_t0 = std::chrono::steady_clock::now();
        struct CapTimer {
            double& total;
            std::chrono::steady_clock::time_point t0;
            ~CapTimer() {
                total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        } cap_timer{capture_ms_total, cap_t0};
        for (;;) {
            ++capture_attempts;
            const bool pdl_try = !pdl_force_off && kernels::pdl_requested();
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "cannot begin a batch stage graph capture";
                return StageLaunchStatus::Error;
            }
            bool ok = false;
            {
                kernels::PdlScope pdl(pdl_try, /*first_plain=*/true);
                try {
                    ok = body();
                } catch (const std::exception& e) {
                    err = e.what();
                    ok = false;
                }
            }
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(stream, &g);
            if (!ok || ce != cudaSuccess) {
                if (g) cudaGraphDestroy(g);
                if (pdl_try) {
                    const char* why = ok ? cudaGetErrorString(ce) : err.c_str();
                    basalt::log::warn("basalt deepseek41",
                                      "batch stage graph capture failed with programmatic dependent launch (%s): recapturing without",
                                      why);
                    (void) cudaGetLastError();
                    err.clear();
                    pdl_force_off = true;
                    continue;
                }
                (void) cudaGetLastError();
                if (ok) err = std::string("batch stage graph capture: ") + cudaGetErrorString(ce);
                return StageLaunchStatus::Error;
            }
            const char* bad_node = nullptr;
            if (stage_graph_has_forbidden_node(g, bad_node)) {
                cudaGraphDestroy(g);
                slot.oom_skip = true;
                basalt::log::error("basalt deepseek41",
                                   "batch stage graph captured forbidden %s node (unsafe with whole-stage doorbell): "
                                   "falling back to per-layer launch",
                                   bad_node ? bad_node : "unsafe");
                return StageLaunchStatus::FallbackPerLayer;
            }
            cudaError_t ci = cudaSuccess;
            const GraphInstantiateResult ir = instantiate_with_oom_fallback(
                oom_warned, ci,
                [&]() {
                    const cudaError_t e = instantiate(&slot.exec, g);
                    if (e != cudaSuccess) {
                        if (slot.exec) {
                            (void) cudaGraphExecDestroy(slot.exec);
                            slot.exec = nullptr;
                        }
                        (void) cudaGetLastError();
                    }
                    return e;
                },
                [](cudaError_t e) { return e == cudaSuccess; },
                [](cudaError_t e) { return e == cudaErrorMemoryAllocation; },
                [&]() {
                    bool freed = evict_other_buckets(key, stream);
                    if (evict_external()) freed = true;
                    return freed;
                });
            cudaGraphDestroy(g);
            if (ir.outcome == GraphInstantiateOutcome::Ready) {
                ++live_count;
                ++capture_count;
                break;
            }
            if (ir.outcome == GraphInstantiateOutcome::FallbackEager) {
                slot.oom_skip = true;
                if (ir.warn_eager) {
                    basalt::log::warn("basalt deepseek41",
                                      "batch stage graph instantiate out of memory: falling back to per-layer launch");
                }
                return StageLaunchStatus::FallbackPerLayer;
            }
            if (pdl_try) {
                basalt::log::warn("basalt deepseek41",
                                  "batch stage graph instantiate failed with programmatic dependent launch (%s): recapturing without",
                                  cudaGetErrorString(ci));
                (void) cudaGetLastError();
                pdl_force_off = true;
                continue;
            }
            err = std::string("batch stage graph instantiate: ") + cudaGetErrorString(ci);
            return StageLaunchStatus::Error;
        }
        const cudaError_t le = core::window_sync::timed_graph_launch(slot.exec, stream);
        if (le != cudaSuccess) {
            err = std::string("batch stage graph launch: ") + cudaGetErrorString(le);
            return StageLaunchStatus::Error;
        }
        return StageLaunchStatus::Launched;
    }

    template <class BodyFn, class EvictExternalFn>
    StageLaunchStatus capture_and_launch_stage(StageSlot& slot, int key, cudaStream_t stream, bool allow_capture,
                                               std::string& err, BodyFn&& body, EvictExternalFn&& evict_external) {
        return capture_and_launch_stage_impl(
            slot, key, stream, allow_capture, err, std::forward<BodyFn>(body),
            [stream](cudaGraphExec_t* out, cudaGraph_t g) {
                // Avoid cudaGraphInstantiateFlagUseNodePriority on whole-stage doorbell graphs: on sm_86/CUDA 12.8,
                // UseNodePriority can serialize an equal-priority side stream's post-H2D signal_done kernel behind a
                // spinning miss_wait node inside the graph. Plain instantiation keeps miss_st wakeups at ~7 us across
                // both equal-priority and priority-separated streams.
                const cudaError_t e = cudaGraphInstantiateWithFlags(out, g, 0);
                if (e != cudaSuccess) return e;
                const cudaError_t ue = cudaGraphUpload(*out, stream);
                if (ue != cudaSuccess) {
                    (void) cudaGraphExecDestroy(*out);
                    *out = nullptr;
                    (void) cudaGetLastError();
                    return ue;
                }
                return cudaSuccess;
            },
            std::forward<EvictExternalFn>(evict_external));
    }

    template <class BodyFn>
    StageLaunchStatus capture_and_launch_stage(StageSlot& slot, int key, cudaStream_t stream, bool allow_capture,
                                               std::string& err, BodyFn&& body) {
        return capture_and_launch_stage(slot, key, stream, allow_capture, err, std::forward<BodyFn>(body),
                                        []() { return false; });
    }
};

}  // namespace basalt::models::deepseek41
