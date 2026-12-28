// include/basalt/core/spin_wait.hpp - one check of a host spin wait that gives its core away after a while.
//
// A thread that spins without ever yielding keeps its core: a thread woken onto that core (the job the spinner waits
// for, or the spinner's own waker) may wait for the scheduler's next tick.  A wait pauses for its first kYieldAfter,
// then yields the core on every check.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>

#include "basalt/platform/compiler.hpp"

namespace basalt::core {

class SpinWait {
public:
    static constexpr std::chrono::microseconds kYieldAfter{50};

    /// One check: a pause, or a yield once the wait has run past kYieldAfter.  The clock starts at the first check
    /// and is read every 64 checks until the wait yields.
    void operator()() {
        if (yielding_) {
            std::this_thread::yield();
            return;
        }
        if (n_ == 0) t0_ = std::chrono::steady_clock::now();
        basalt::platform::cpu_relax();
        if ((++n_ & 63u) == 0 && std::chrono::steady_clock::now() - t0_ >= kYieldAfter) yielding_ = true;
    }

    bool yielding() const { return yielding_; }

private:
    std::chrono::steady_clock::time_point t0_{};
    bool yielding_ = false;
    uint32_t n_ = 0;
};

/// Bounded lock-free spin-poll before falling back to a cold `condition_variable::wait`.
/// Eliminates OS scheduler / futex wakeup latency on short inter-stage pipeline handoffs while remaining
/// 0% CPU when idle. Both `spin_budget` and `max_polls` bound the spin so even a frozen or coarse clock
/// always falls back to `cv.wait`.
///
/// `fast_ready()` must be lock-free (e.g. acquire loads of atomic state updated under the mutex before
/// `cv.notify_*`) and may return false positives (always re-verified under `lk` by `locked_ready()`),
/// but must never miss a state transition published before notification.
///
/// Returns `true` if `locked_ready()` was satisfied without sleeping in `cv.wait`, `false` if it fell back.
template <class Clock = std::chrono::steady_clock, class FastReady, class LockedReady>
inline bool spin_wait_cv(std::unique_lock<std::mutex>& lk, std::condition_variable& cv, FastReady&& fast_ready,
                         LockedReady&& locked_ready,
                         std::chrono::microseconds spin_budget = std::chrono::microseconds{150},
                         uint32_t max_polls = 4096u) {
    if (locked_ready()) return true;
    if (spin_budget.count() > 0 && max_polls > 0u) {
        lk.unlock();
        const auto t0 = Clock::now();
        uint32_t polls = 0;
        while (polls < max_polls) {
            if (fast_ready()) {
                lk.lock();
                if (locked_ready()) return true;
                lk.unlock();
            }
            basalt::platform::cpu_relax();
            if ((++polls & 63u) == 0u && (Clock::now() - t0) >= spin_budget) break;
        }
        lk.lock();
        if (locked_ready()) return true;
    }
    cv.wait(lk, std::forward<LockedReady>(locked_ready));
    return false;
}

}  // namespace basalt::core
