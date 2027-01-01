"""/proc + NVML 60s deadlock detector for resident engine child processes.

Distinguishes genuine deadlocks (CPU+GPU idle hangs or spinning GPU kernels with zero memory activity and
zero protocol progress for `threshold_s` continuously) from model loading, idle periods, sleep, and legitimate
long prefills (which advance protocol progress, consume CPU ticks, or move HBM memory).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
import sys
import threading
import time

DEFAULT_DEADLOCK_S = 60.0
DEFAULT_POLL_S = 5.0
IDLE_GPU_PCT = 1
SPIN_GPU_PCT = 99
IDLE_MEM_PCT = 0


def read_proc_cpu_ticks(pid: int) -> int | None:
    """Sum utime + stime clock ticks from Linux `/proc/<pid>/stat`; None when unavailable."""
    if not sys.platform.startswith("linux") or pid <= 0:
        return None
    try:
        with open(f"/proc/{int(pid)}/stat", "r", encoding="ascii", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None
    rparen = text.rfind(")")
    if rparen < 0:
        return None
    fields = text[rparen + 2:].split()
    # After `)` + space: fields[0]=state (field 3), ..., fields[11]=utime (field 14), fields[12]=stime (field 15).
    if len(fields) <= 12:
        return None
    try:
        return int(fields[11]) + int(fields[12])
    except ValueError:
        return None


_nvml_handles: dict[int, object] = {}
_nvml_handles_lock = threading.Lock()


def read_nvml_utilization(gpu_indices: Sequence[int]) -> tuple[int, int] | None:
    """Return `(max_gpu_util_pct, max_mem_util_pct)` via `serve.util.telemetry`'s ctypes NVML singleton; else None."""
    if not gpu_indices:
        return None
    try:
        from serve.util.telemetry import _Nvml, _load_nvml
    except Exception:  # noqa: BLE001
        return None
    if _load_nvml() is None:
        return None
    max_gpu = 0
    max_mem = 0
    got_any = False
    for idx in gpu_indices:
        i = int(idx)
        with _nvml_handles_lock:
            nv = _nvml_handles.get(i)
            if nv is None:
                nv = _Nvml(i)
                _nvml_handles[i] = nv
        if not nv.ok():
            continue
        u = nv.Util()
        try:
            if nv.lib.nvmlDeviceGetUtilizationRates(nv.dev, ctypes.byref(u)) == 0:
                max_gpu = max(max_gpu, int(u.gpu))
                max_mem = max(max_mem, int(u.memory))
                got_any = True
        except (AttributeError, OSError):
            continue
    return (max_gpu, max_mem) if got_any else None


class DeadlockDetector:
    """Monitors an engine process for sustained deadlocks using `/proc` CPU ticks and NVML utilization.

    Never fires during model loading, sleep, idle periods, or active prefill/decode. Never fires when NVML
    is unavailable (so a GPU-bound prefill with blocked host thread cannot false-positive). Spin-hang detection
    (`gpu >= 99%` with `mem == 0%`) activates only once positive memory utilization has been observed on the GPU,
    preventing false positives on integrated/unified-memory GPUs whose NVML always reports `memory == 0%`.
    """

    def __init__(
        self,
        *,
        get_pid: Callable[[], int | None],
        is_busy: Callable[[], bool],
        last_progress_at: Callable[[], float],
        on_deadlock: Callable[[str], None],
        is_loading: Callable[[], bool] = lambda: False,
        is_asleep: Callable[[], bool] = lambda: False,
        gpu_indices: Sequence[int] = (0,),
        threshold_s: float = DEFAULT_DEADLOCK_S,
        poll_s: float = DEFAULT_POLL_S,
        read_cpu: Callable[[int], int | None] = read_proc_cpu_ticks,
        read_gpu: Callable[[Sequence[int]], tuple[int, int] | None] = read_nvml_utilization,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._get_pid = get_pid
        self._is_busy = is_busy
        self._last_progress_at = last_progress_at
        self._on_deadlock = on_deadlock
        self._is_loading = is_loading
        self._is_asleep = is_asleep
        self._gpu_indices = tuple(gpu_indices)
        self.threshold_s = float(threshold_s)
        self.poll_s = max(0.05, float(poll_s))
        self._read_cpu = read_cpu
        self._read_gpu = read_gpu
        self._clock = clock

        self._pid: int | None = None
        self._prev_ticks: int | None = None
        self._prev_progress: float = 0.0
        self._stall_since: float | None = None
        self._seen_mem_util: bool = False
        self._fired_pid: int | None = None
        self._fired_progress: float = -1.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _reset_episode(self, pid: int | None = None) -> None:
        self._pid = pid
        self._prev_ticks = None
        self._stall_since = None

    def check_once(self) -> str | None:
        """Sample `/proc` + NVML once. Returns diagnostic reason and triggers `on_deadlock` when deadlocked."""
        if self.threshold_s <= 0.0:
            return None
        pid = self._get_pid()
        if pid is None or pid <= 0 or self._is_loading() or self._is_asleep() or not self._is_busy():
            self._reset_episode(pid)
            return None

        now = self._clock()
        prog = float(self._last_progress_at())
        if pid != self._pid:
            self._reset_episode(pid)
            self._prev_progress = prog
        elif prog > self._prev_progress:
            self._prev_progress = prog
            self._stall_since = None

        if self._fired_pid == pid and self._fired_progress == prog:
            return None

        ticks = self._read_cpu(pid)
        util = self._read_gpu(self._gpu_indices)
        if util is not None and util[1] > IDLE_MEM_PCT:
            self._seen_mem_util = True

        # Without NVML readings we cannot distinguish a host thread blocked in cudaStreamSynchronize during a
        # long GPU prefill from an idle deadlock; stay safe and let the protocol silence watchdog handle it.
        if util is None:
            self._stall_since = None
            return None

        cpu_idle = False
        if ticks is not None:
            if self._prev_ticks is not None:
                cpu_idle = (ticks <= self._prev_ticks)
            self._prev_ticks = ticks
        else:
            # Non-Linux host with live NVML telemetry: rely on NVML idle/spin + protocol silence.
            cpu_idle = True

        gpu_idle = util[0] <= IDLE_GPU_PCT
        gpu_spin_hung = self._seen_mem_util and util[0] >= SPIN_GPU_PCT and util[1] <= IDLE_MEM_PCT
        prog_silent = (now - prog) >= self.threshold_s

        stuck_sample = (cpu_idle and gpu_idle) or gpu_spin_hung
        if not stuck_sample:
            self._stall_since = None
            return None

        if self._stall_since is None:
            self._stall_since = now
            return None

        stalled_s = now - self._stall_since
        if not prog_silent or stalled_s < self.threshold_s:
            return None

        kind = "gpu_spin_deadlock" if gpu_spin_hung else "cpu_gpu_idle_deadlock"
        reason = (f"{kind}: engine pid={pid} made no progress for {stalled_s:.1f}s "
                  f"(protocol_silent={now - prog:.1f}s, gpu={util[0]}% mem={util[1]}%)")
        self._fired_pid = pid
        self._fired_progress = prog
        self._on_deadlock(reason)
        return reason

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def loop() -> None:
            while not self._stop.wait(self.poll_s):
                try:
                    self.check_once()
                except Exception:  # noqa: BLE001
                    pass

        self._thread = threading.Thread(target=loop, name="deadlock-detector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
