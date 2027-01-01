"""Tests for burst-gated BGENM micro-wait, short-prompt priority jump, and memfd shared expert arena."""
from __future__ import annotations

import mmap
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from serve.engine.batch_admit import COALESCE_WAIT_MAX_S, should_coalesce_wait, wait_for_coalesce_burst
from serve.engine.process import ProcessEngine
from serve.engine.shared_arena import create_shared_arena_memfd, supports_shared_expert_arena
from serve.engine.slots import AdmissionQueue, LONG_PROMPT_MIN_TOKENS, MAX_SHORT_JUMPS, SHORT_PROMPT_MAX_TOKENS
from serve.server import replica_configs
from serve.tests.test_prefill_batch import FAKE_BGENM


class BurstMicroWaitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = Path(self.tmp.name) / "fake_bgenm.py"
        self.script.write_text(FAKE_BGENM, encoding="utf-8")
        self.log = Path(self.tmp.name) / "ops.log"
        self.engine = None

    def tearDown(self):
        if self.engine is not None:
            self.engine.close()
        self.tmp.cleanup()

    def _start(self):
        wrapper = Path(self.tmp.name) / "run_fake.py"
        wrapper.write_text(
            f"#!{sys.executable}\nimport os, sys\n"
            f"os.execv({sys.executable!r}, [{sys.executable!r}, {str(self.script)!r}, *sys.argv[1:]])\n",
            encoding="utf-8",
        )
        os.chmod(wrapper, 0o755)
        self.engine = ProcessEngine(
            str(wrapper),
            ["--max-running", "4", "--prefill-batch", "4096", "--log", str(self.log)],
        )
        return self.engine

    def test_isolated_request_never_waits(self):
        self.assertFalse(should_coalesce_wait(prompt_pending=0, recent_burst=False, budget=1000, free_slots=2,
                                              room_blocked=False))
        self.assertTrue(should_coalesce_wait(prompt_pending=1, recent_burst=False, budget=1000, free_slots=2,
                                             room_blocked=False))
        self.assertTrue(should_coalesce_wait(prompt_pending=0, recent_burst=True, budget=1000, free_slots=2,
                                             room_blocked=False))
        self.assertFalse(should_coalesce_wait(prompt_pending=1, recent_burst=True, budget=0, free_slots=2,
                                              room_blocked=False))
        self.assertFalse(should_coalesce_wait(prompt_pending=1, recent_burst=True, budget=1000, free_slots=0,
                                              room_blocked=False))
        self.assertFalse(should_coalesce_wait(prompt_pending=1, recent_burst=True, budget=1000, free_slots=2,
                                              room_blocked=True))

    def test_prompt_pending_coalesces_concurrent_arrival_into_bgenm(self):
        eng = self._start()
        eng.coalesce_wait_s = COALESCE_WAIT_MAX_S
        orig_hold = eng._hold_prompt
        first_entered = threading.Event()
        second_started = threading.Event()

        def staggered_hold(ids, embeddings):
            tag = bytes(x & 255 for x in ids).decode("latin1")
            if tag.startswith("A:"):
                first_entered.set()
                # Let B enter generate_batched so _prompt_pending > 0 before A finishes tokenization.
                second_started.wait(timeout=2.0)
                return orig_hold(ids, embeddings)
            second_started.set()
            # Simulate B still finishing tokenization ~1.5 ms behind A (within 5 ms micro-wait).
            time.sleep(0.0015)
            return orig_hold(ids, embeddings)

        eng._hold_prompt = staggered_hold
        results = {}

        def run(name, text):
            ids = list(text.encode("latin1"))
            out = [t for t in eng.generate_batched(ids, 32, {}, threading.Event()) if t is not None]
            results[name] = out

        ta = threading.Thread(target=run, args=("A", "A:hello-burst-leader"))
        tb = threading.Thread(target=run, args=("B", "B:hello-burst-follower"))
        ta.start()
        self.assertTrue(first_entered.wait(timeout=2.0))
        tb.start()
        ta.join(timeout=10.0)
        tb.join(timeout=10.0)
        self.assertIn("A", results)
        self.assertIn("B", results)
        ops = self.log.read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(line.startswith("BGENM 2 ") for line in ops), f"expected BGENM 2, got {ops}")

    def test_micro_wait_is_strictly_bounded(self):
        eng = self._start()
        with eng.slot_cv:
            eng._prompt_pending = 1
        t0 = time.monotonic()
        waited = wait_for_coalesce_burst(eng, budget=2048, wait_s=0.003)
        dt = time.monotonic() - t0
        with eng.slot_cv:
            eng._prompt_pending = 0
        self.assertTrue(waited)
        self.assertLess(dt, 0.05)


class ShortPromptPriorityJumpTests(unittest.TestCase):
    def test_short_prompt_jumps_queued_long_prefill_with_starvation_bound(self):
        q = AdmissionQueue(short_max_tokens=SHORT_PROMPT_MAX_TOKENS,
                           long_min_tokens=LONG_PROMPT_MIN_TOKENS,
                           max_short_jumps=MAX_SHORT_JUMPS)
        long_w = q.join(work=16384)
        short1 = q.join(work=128)
        short2 = q.join(work=256)
        short3 = q.join(work=64)

        # Jump 1: may_go() is pure/read-only (repeated calls must not mutate jumps); claim() records the jump.
        self.assertFalse(q.may_go(long_w))
        self.assertTrue(q.may_go(short1))
        self.assertTrue(q.may_go(short1))
        self.assertTrue(q.may_go(short1))
        self.assertEqual(long_w.jumps, 0)
        q.claim(short1)
        self.assertEqual(long_w.jumps, 1)

        # Jump 2: short2 passes long_w (hits MAX_SHORT_JUMPS == 2).
        self.assertFalse(q.may_go(long_w))
        self.assertTrue(q.may_go(short2))
        q.claim(short2)
        self.assertEqual(long_w.jumps, 2)

        # Starvation guard: long_w MUST go ahead of short3!
        self.assertFalse(q.may_go(short3))
        self.assertTrue(q.may_go(long_w))
        q.claim(long_w)

        # Now short3 is front and goes cleanly.
        self.assertTrue(q.may_go(short3))
        q.claim(short3)

    def test_medium_or_legacy_zero_work_waiters_stay_fifo(self):
        q = AdmissionQueue()
        w1 = q.join()
        w2 = q.join(work=64)
        self.assertTrue(q.may_go(w1))
        self.assertFalse(q.may_go(w2))
        q.leave(w1)
        self.assertTrue(q.may_go(w2))


class SharedExpertArenaMemfdTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux") and hasattr(os, "memfd_create"), "Linux memfd_create only")
    def test_replica_configs_wires_shared_expert_arena_memfd_for_qwen4exp(self):
        base = {
            "model_name": "qwen4",
            "arch": "qwen4exp",
            "log": "/tmp/engine.log",
            "args": ["--ple-io", "ram"],
            "items": ["ctx=32768"],
            "gpu": [0, 1],
            "pool_plans": [
                {"devices": [0], "cards": [{"smi": 0, "visible": 0}], "notes": []},
                {"devices": [1], "cards": [{"smi": 1, "visible": 1}], "notes": []},
            ],
        }
        reps = replica_configs(base)
        self.assertEqual(len(reps), 2)
        memfd0 = reps[0].get("shared_arena_memfd")
        memfd1 = reps[1].get("shared_arena_memfd")
        try:
            self.assertIsNotNone(memfd0)
            self.assertIs(memfd0, memfd1)
            self.assertEqual(reps[0]["pass_fds"], (memfd0.fd,))
            self.assertEqual(reps[1]["pass_fds"], (memfd0.fd,))
            self.assertIn("--shared-expert-arena", reps[0]["args"])
            idx0 = reps[0]["args"].index("--shared-expert-arena")
            idx1 = reps[1]["args"].index("--shared-expert-arena")
            self.assertEqual(reps[0]["args"][idx0 + 1], memfd0.path)
            self.assertEqual(reps[1]["args"][idx1 + 1], memfd0.path)

            # Verify two independent opens of /proc/self/fd/<fd> share the exact same MAP_SHARED RAM pages.
            f0 = os.open(memfd0.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            f1 = os.open(memfd0.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            try:
                os.ftruncate(f0, 4096)
                with mmap.mmap(f0, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE) as m0, \
                     mmap.mmap(f1, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE) as m1:
                    m0[0:8] = b"ARENA-OK"
                    self.assertEqual(m1[0:8], b"ARENA-OK")
            finally:
                os.close(f0)
                os.close(f1)
            # release_pages() truncates the memfd back to 0 so tmpfs RAM is reclaimed on pool unload/swap.
            self.assertEqual(os.fstat(memfd0.fd).st_size, 4096)
            memfd0.release_pages()
            self.assertEqual(os.fstat(memfd0.fd).st_size, 0)
        finally:
            if memfd0 is not None:
                memfd0.close()

    def test_shared_expert_arena_skipped_when_ineligible(self):
        self.assertFalse(supports_shared_expert_arena({"arch": "deepseek41", "args": []}))
        self.assertFalse(supports_shared_expert_arena({"arch": "qwen4exp", "args": ["--mmap-experts"]}))
        self.assertFalse(supports_shared_expert_arena({"arch": "qwen4exp", "args": ["--shared-expert-arena", "/dev/shm/x"]}))
        if sys.platform.startswith("linux") and hasattr(os, "memfd_create"):
            self.assertTrue(supports_shared_expert_arena({"arch": "qwen4exp", "args": ["--ple-io", "ram"]}))
            m = create_shared_arena_memfd("basalt-unit-test")
            self.assertIsNotNone(m)
            m.close()


if __name__ == "__main__":
    unittest.main()
