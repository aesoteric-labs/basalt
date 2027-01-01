"""Deterministic unit tests for the /proc + NVML 60s deadlock detector (no GPU or sleeps required)."""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

from serve.engine.deadlock import DEFAULT_DEADLOCK_S, DeadlockDetector, read_proc_cpu_ticks


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class DeadlockDetectorTests(unittest.TestCase):
    def _make(self, *, clock, state):
        fired = []
        det = DeadlockDetector(
            get_pid=lambda: state["pid"],
            is_busy=lambda: state["busy"],
            last_progress_at=lambda: state["progress"],
            on_deadlock=fired.append,
            is_loading=lambda: state["loading"],
            is_asleep=lambda: state["asleep"],
            gpu_indices=(0,),
            threshold_s=DEFAULT_DEADLOCK_S,
            read_cpu=lambda pid: state["ticks"],
            read_gpu=lambda gpus: state["util"],
            clock=clock,
        )
        return det, fired

    def test_idle_loading_and_asleep_never_false_positive(self):
        clk = FakeClock(100.0)
        state = {"pid": 4242, "busy": False, "loading": False, "asleep": False,
                 "progress": 100.0, "ticks": 500, "util": (0, 0)}
        det, fired = self._make(clock=clk, state=state)

        # Idle engine for 120s: never fires.
        for _ in range(25):
            det.check_once()
            clk.advance(5.0)
        self.assertEqual(fired, [])

        # Model loading for 120s: never fires.
        state.update(busy=True, loading=True)
        for _ in range(25):
            det.check_once()
            clk.advance(5.0)
        self.assertEqual(fired, [])

        # Engine asleep for 120s: never fires.
        state.update(loading=False, asleep=True)
        for _ in range(25):
            det.check_once()
            clk.advance(5.0)
        self.assertEqual(fired, [])

    def test_long_prefill_never_false_positives(self):
        clk = FakeClock(100.0)
        state = {"pid": 4242, "busy": True, "loading": False, "asleep": False,
                 "progress": 100.0, "ticks": 500, "util": (95, 65)}
        det, fired = self._make(clock=clk, state=state)

        # Case A: active GPU compute + memory traffic (no protocol line yet for 90s).
        for _ in range(20):
            det.check_once()
            clk.advance(5.0)
        self.assertEqual(fired, [])

        # Case B: CPU-bound expert prefill (GPU idle, CPU ticks advancing every poll).
        state["util"] = (0, 0)
        for _ in range(20):
            state["ticks"] += 15
            det.check_once()
            clk.advance(5.0)
        self.assertEqual(fired, [])

        # Case C: protocol progress advancing before threshold resets stall timer.
        for _ in range(20):
            state["progress"] = clk.t
            det.check_once()
            clk.advance(5.0)
        self.assertEqual(fired, [])

    def test_cpu_gpu_idle_deadlock_fires_once_at_60s(self):
        clk = FakeClock(1000.0)
        state = {"pid": 7777, "busy": True, "loading": False, "asleep": False,
                 "progress": 1000.0, "ticks": 1200, "util": (0, 0)}
        det, fired = self._make(clock=clk, state=state)

        # Sample 0 records baseline ticks=1200 (not stuck yet).
        self.assertIsNone(det.check_once())
        clk.advance(5.0)
        # Sample 1 sees delta_ticks==0 and gpu==0 -> starts stall_since=1005.0.
        self.assertIsNone(det.check_once())
        clk.advance(55.0)
        # At t=1060 (stalled 55s < 60s): still must not fire!
        self.assertIsNone(det.check_once())
        self.assertEqual(fired, [])

        # At t=1065 (stalled 60s >= 60s and silent 65s >= 60s): fires once!
        clk.advance(5.0)
        reason = det.check_once()
        self.assertIsNotNone(reason)
        self.assertIn("cpu_gpu_idle_deadlock", reason)
        self.assertEqual(len(fired), 1)

        # Subsequent polls for the same deadlocked episode do not spam callbacks.
        clk.advance(10.0)
        self.assertIsNone(det.check_once())
        self.assertEqual(len(fired), 1)

        # After restart (new PID), detector tracks the new process fresh.
        state["pid"] = 8888
        state["progress"] = clk.t
        self.assertIsNone(det.check_once())
        clk.advance(5.0)
        self.assertIsNone(det.check_once())
        clk.advance(60.0)
        reason2 = det.check_once()
        self.assertIsNotNone(reason2)
        self.assertEqual(len(fired), 2)

    def test_gpu_spin_deadlock_detected_when_sm_100_mem_0(self):
        clk = FakeClock(500.0)
        # Integrated/unified-memory GPUs that never report positive mem util must NOT false-positive on (100, 0).
        state = {"pid": 9001, "busy": True, "loading": False, "asleep": False,
                 "progress": 500.0, "ticks": 100, "util": (100, 0)}
        det, fired = self._make(clock=clk, state=state)
        for _ in range(15):
            det.check_once()
            clk.advance(5.0)
            state["ticks"] += 100
        self.assertEqual(fired, [])

        # Once a discrete GPU observes positive memory util (normal decode/prefill), a subsequent sustained
        # 60s (100% SM, 0% mem, 0 protocol progress) hang triggers gpu_spin_deadlock.
        state["util"] = (85, 42)
        state["progress"] = clk.t
        det.check_once()
        clk.advance(5.0)
        state["util"] = (100, 0)
        self.assertIsNone(det.check_once())   # sets stall_since
        clk.advance(30.0)
        state["ticks"] += 1000
        self.assertIsNone(det.check_once())
        clk.advance(30.0)
        state["ticks"] += 1000
        reason = det.check_once()
        self.assertIsNotNone(reason)
        self.assertIn("gpu_spin_deadlock", reason)
        self.assertEqual(len(fired), 1)

    def test_missing_nvml_never_false_positives_and_self_stop_is_safe(self):
        clk = FakeClock(100.0)
        state = {"pid": 5555, "busy": True, "loading": False, "asleep": False,
                 "progress": 100.0, "ticks": 10, "util": None}
        det, fired = self._make(clock=clk, state=state)
        for _ in range(25):
            det.check_once()
            clk.advance(5.0)
        self.assertEqual(fired, [])

        # Calling stop() from inside on_deadlock on the detector thread must not raise RuntimeError.
        det_ref = []
        done = []

        def on_dl(reason):
            done.append(reason)
            det_ref[0].stop()

        state["util"] = (0, 0)
        det2 = DeadlockDetector(
            get_pid=lambda: state["pid"], is_busy=lambda: True, last_progress_at=lambda: 100.0,
            on_deadlock=on_dl, gpu_indices=(0,), threshold_s=60.0,
            read_cpu=lambda pid: 10, read_gpu=lambda gpus: (0, 0), clock=clk,
        )
        det_ref.append(det2)
        det2._thread = __import__("threading").current_thread()
        det2.check_once()
        clk.advance(5.0)
        det2.check_once()
        clk.advance(60.0)
        det2.check_once()
        self.assertEqual(len(done), 1)

    def test_transient_stall_recovery_resets_timer(self):
        clk = FakeClock(100.0)
        state = {"pid": 1234, "busy": True, "loading": False, "asleep": False,
                 "progress": 100.0, "ticks": 50, "util": (0, 0)}
        det, fired = self._make(clock=clk, state=state)

        det.check_once()
        clk.advance(5.0)
        det.check_once()   # stall_since = 105
        clk.advance(50.0)  # stalled 50s
        det.check_once()
        self.assertEqual(fired, [])

        # Progress resumes -> timer resets cleanly.
        state["progress"] = clk.t
        state["ticks"] += 5
        det.check_once()
        clk.advance(40.0)
        det.check_once()
        self.assertEqual(fired, [])

    def test_proc_stat_parser_handles_comm_with_spaces_and_parens(self):
        fake_stat = "1234 (basalt (worker 1)) S 1 1234 1234 0 -1 4194304 10 0 0 0 42 58 0 0 20 0 4 0 100 0 0\n"
        with mock.patch("sys.platform", "linux"), \
             mock.patch("builtins.open", mock.mock_open(read_data=fake_stat)):
            self.assertEqual(read_proc_cpu_ticks(1234), 100)
        if sys.platform.startswith("linux"):
            self.assertIsNotNone(read_proc_cpu_ticks(os.getpid()))


if __name__ == "__main__":
    unittest.main()
