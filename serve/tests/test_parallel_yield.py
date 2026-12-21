"""Unit tests for progress-gated BYIELD budgets, remaining-work fairness, and warm-prefix skip-ahead."""
import queue
import threading
import time
import unittest

from serve.engine.process import ProcessEngine
from serve.engine.process_slots import SHARED_HEAD_MIN, _prompt_key
from serve.engine.slots import AdmissionQueue
from serve.prompt import PromptText
from serve.util.text import ByteTokenizer


def _stub_engine(batch: int = 2) -> ProcessEngine:
    e = ProcessEngine("missing-executable", [], lazy=True)
    e.ended = False
    e.proc = type("P", (), {"poll": staticmethod(lambda: None), "stdin": None})()
    e.info = {"batch_slots": batch, "slot_cache": 1, "continuous": 1}
    e.batch = batch
    e.max_context = 262144
    e.slot_order = list(range(batch))
    e.slot_q = [queue.Queue() for _ in range(batch)]
    e.slot_busy = [False] * batch
    e.slot_held = [0] * batch
    e.slot_scope = [None] * batch
    e.slot_prompt = [None] * batch
    e.slot_used = [0.0] * batch
    e.slot_epoch = [0] * batch
    e.slot_cancelled = [False] * batch
    e.slot_owner = {}
    e.slot_thread = [None] * batch
    e.slot_ends = 0
    e.batch_progress = 0.0
    e.waiting = 0
    e.admitting = 0
    e.wait_lens = []
    e.ctl_epoch = 0
    e.ctl = threading.Lock()
    e.admission = AdmissionQueue()
    e.gen = 1
    e.lines = queue.Queue()
    e._yielded = None
    e._ctl_erred = False
    e.silence_s = 30.0
    return e


class YieldFairnessUnit(unittest.TestCase):
    def test_estimate_cached_prefix_respects_scope_session_and_cache_flags(self):
        e = _stub_engine(3)
        tok = ByteTokenizer()
        prefix = "p" * 38000
        pt_old = PromptText(tok, prefix)
        pt_new = PromptText(tok, prefix + "n" * 2000)
        e.claim_slot(0, "s1", scope="tenant-a")
        e._hold(0, 38000, scope="tenant-a", prompt=(_prompt_key(pt_old), 38000))

        # Matching session + scope estimates 38K cached -> 2K uncached.
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_new), 40000, session="s1", scope="tenant-a"),
            38000,
        )
        # Different tenant scope must never match.
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_new), 40000, session="s1", scope="tenant-b"),
            0,
        )
        # Different session owning the slot must not match.
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_new), 40000, session="s2", scope="tenant-a"),
            0,
        )
        # no_store disables estimation.
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_new), 40000, session="s1", scope="tenant-a", no_store=True),
            0,
        )
        # Busy slot cannot be reused while active.
        e.slot_busy[0] = True
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_new), 40000, session="s1", scope="tenant-a"),
            0,
        )
        e.slot_busy[0] = False
        # Disabled prompt cache (`slot_cache=0`) disables estimation.
        e.info["slot_cache"] = 0
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_new), 40000, session="s1", scope="tenant-a"),
            0,
        )
        e.info["slot_cache"] = 1
        # Shared head below SHARED_HEAD_MIN does not match unless it continues the full stored prompt.
        short_div = PromptText(tok, "p" * (SHARED_HEAD_MIN - 10) + "q" * 5000)
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(short_div), 6000, session="s1", scope="tenant-a"),
            0,
        )
        # Clearing the slot (`_hold(0, 0)`) drops stored prompt state.
        e._hold(0, 0)
        self.assertIsNone(e.slot_prompt[0])
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_new), 40000, session="s1", scope="tenant-a"),
            0,
        )

    def test_estimate_cached_prefix_works_for_token_id_lists(self):
        e = _stub_engine(2)
        base_ids = list(range(38000))
        e._hold(0, 38000, prompt=(_prompt_key(base_ids), 38000))
        next_ids = base_ids + [99] * 2000
        self.assertEqual(e._estimate_cached_prefix(_prompt_key(next_ids), 40000), 38000)
        cold_ids = [7] * 40000
        self.assertEqual(e._estimate_cached_prefix(_prompt_key(cold_ids), 40000), 0)

    def test_take_control_urgent_caps_passes_so_yielded_read_never_starves(self):
        e = _stub_engine(2)   # pass_limit = max(2, batch) = 2
        order = []

        def take(name, plen, after_epoch=None):
            for _ in e._take_control(threading.Event(), plen, after_epoch=after_epoch):
                pass
            order.append(name)
            e._release_control()

        with e.ctl:
            ep = e.ctl_epoch
            long_th = threading.Thread(target=take, args=("long", 120000, ep))
            s1 = threading.Thread(target=take, args=("s1", 100, None))
            s2 = threading.Thread(target=take, args=("s2", 100, None))
            s3 = threading.Thread(target=take, args=("s3", 100, None))
            for th in (long_th, s1, s2, s3):
                th.start()
            deadline = time.time() + 5
            while len(e.wait_lens) < 4 and time.time() < deadline:
                time.sleep(0.005)
        for th in (long_th, s1, s2, s3):
            th.join(10)
        self.assertFalse(any(th.is_alive() for th in (long_th, s1, s2, s3)))
        # Exactly 2 short requests pass the yielded read, then the yielded read becomes urgent ahead of the 3rd.
        self.assertEqual(order.index("long"), 2, order)
        self.assertEqual((e.waiting, e.wait_lens), (0, []))

    def test_aborted_claim_slot_and_scope_mismatch_cannot_leak_slot_prompt(self):
        e = _stub_engine(2)
        tok = ByteTokenizer()
        prefix = "secret-tenant-a " * 3000
        pt_a = PromptText(tok, prefix)
        pt_b = PromptText(tok, prefix + "probe")
        e.claim_slot(0, "sess-a", scope="tenant-a")
        e._hold(0, 48000, scope="tenant-a", prompt=(_prompt_key(pt_a), 48000))
        self.assertEqual(e.slot_prompt[0][0], "tenant-a")
        # Tenant B claims slot 0 (changing slot_scope) and then aborts without calling _hold(0, 0).
        e.claim_slot(0, "sess-b", scope="tenant-b")
        self.assertIsNone(e.slot_prompt[0])
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_b), 48005, session="sess-b", scope="tenant-b"),
            0,
        )
        # Even if slot_prompt still held a stale tenant-a tuple under a mismatched slot_scope, stored_scope blocks it.
        e.slot_scope[0] = "tenant-b"
        e.slot_prompt[0] = ("tenant-a", _prompt_key(pt_a), 48000)
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_b), 48005, session="sess-b", scope="tenant-b"),
            0,
        )

    def test_take_control_front_cancel_wakes_behind_waiters_without_busy_spin(self):
        e = _stub_engine(2)
        acquired = []
        front_cancel = threading.Event()
        long_cancel = threading.Event()
        acquire_calls = 0
        real_ctl = e.ctl

        class CountingLock:
            def acquire(self, *a, **kw):
                nonlocal acquire_calls
                acquire_calls += 1
                return real_ctl.acquire(*a, **kw)

            def release(self):
                return real_ctl.release()

        e.ctl = CountingLock()

        def run_waiter(name, plen, cancel_ev):
            gen = e._take_control(cancel_ev, plen)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                if stop.value:
                    acquired.append((name, time.monotonic()))
                    e._release_control()

        with real_ctl:
            front = threading.Thread(target=run_waiter, args=("short", 100, front_cancel))
            behind1 = threading.Thread(target=run_waiter, args=("long1", 60000, long_cancel))
            behind2 = threading.Thread(target=run_waiter, args=("long2", 60000, long_cancel))
            front.start()
            deadline = time.time() + 5
            while len(e.wait_lens) < 1 and time.time() < deadline:
                time.sleep(0.005)
            # Start two behind waiters while front is waiting; they must sleep on slot_cv without busy-spinning ctl.
            calls_before = acquire_calls
            behind1.start()
            behind2.start()
            while len(e.wait_lens) < 3 and time.time() < deadline:
                time.sleep(0.005)
            time.sleep(0.08)
            self.assertLessEqual(acquire_calls - calls_before, 1, acquire_calls - calls_before)
            # Cancel front waiter; once it leaves wait_lens, behind waiters wake up promptly on ctl release.
            front_cancel.set()
            front.join(5)
            t_release = time.monotonic()
        behind1.join(5)
        behind2.join(5)
        self.assertFalse(front.is_alive() or behind1.is_alive() or behind2.is_alive())
        self.assertEqual(sorted(name for name, _ in acquired), ["long1", "long2"])
        self.assertLess(min(ts for _, ts in acquired) - t_release, 0.2)
        self.assertEqual((e.waiting, e.wait_lens), (0, []))

    def test_multimodal_embeddings_skip_slot_prompt_and_prefix_estimation(self):
        e = _stub_engine(2)
        seen_wait = []
        orig_take = e._take_control

        def spy_take(cancel, plen, after_epoch=None):
            seen_wait.append(plen)
            return orig_take(cancel, plen, after_epoch=after_epoch)

        e._take_control = spy_take
        img_ids = [259] * 38000 + [1, 2, 3]
        e._hold(0, 38003, prompt=(_prompt_key(img_ids), 38003))

        def fake_send(cmd):
            if cmd.startswith("PMATCH "):
                e.lines.put("PMATCH 1 0:38003 0:0")
            elif cmd.startswith(("BGEN ", "BGENI ")):
                e.lines.put("T 68")
                e.lines.put("DONE 1 40000 10.0 1.0 stop 0 0 0")
                e.lines.put("BADM 1 0")

        e._send = fake_send
        req_ids = [259] * 38000 + [9] * 2000
        out = [t for t in e._generate_batched(req_ids, {"handle": 1, "gen": 1}, 40000, 16, {},
                                              threading.Event(), "/tmp/fake.emb", None, None) if t is not None]
        self.assertEqual(out, [68])
        # Cold multimodal request with identical placeholder IDs must report full 40000 work, not 2000.
        self.assertEqual(seen_wait[0], 40000, seen_wait)
        self.assertIsNone(e.slot_prompt[1])

    def test_remaining_work_prevents_yield_near_finish_and_allows_after_progress(self):
        e = _stub_engine(2)
        sent = []

        def fake_send(cmd):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                e.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("BGEN "):
                # Simulate a 60K prompt already at 58K (2K remaining) while a 1500-token request waits:
                # 1500 * 2 = 3000 > 2000 remaining -> must NOT send BYIELD.
                with e.slot_cv:
                    e.wait_lens.append([1500, None])
                e.lines.put("PP 58000 60000 10 1000")
                e.lines.put("T 65")
                e.lines.put("DONE 1 60000 10.0 1.0 stop 0 0 0")
                e.lines.put("BADM 0 0")

        e._send = fake_send
        out = [t for t in e._generate_batched(list(range(60000)), {"handle": 1, "gen": 1}, 60000, 16, {},
                                              threading.Event(), None, None, None) if t is not None]
        self.assertEqual(out, [65])
        self.assertFalse(any(c.startswith("BYIELD ") for c in sent), sent)
        with e.slot_cv:
            e.wait_lens.clear()

    def test_cold_40k_does_not_interrupt_cold_60k(self):
        e = _stub_engine(2)
        sent = []

        def fake_send(cmd):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                e.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("BGEN "):
                with e.slot_cv:
                    e.wait_lens.append([40000, None])
                e.lines.put("PP 4096 60000 10 1000")
                e.lines.put("T 66")
                e.lines.put("DONE 1 60000 10.0 1.0 stop 0 0 0")
                e.lines.put("BADM 0 0")

        e._send = fake_send
        out = [t for t in e._generate_batched(list(range(60000)), {"handle": 1, "gen": 1}, 60000, 16, {},
                                              threading.Event(), None, None, None) if t is not None]
        self.assertEqual(out, [66])
        self.assertFalse(any(c.startswith("BYIELD ") for c in sent), sent)
        with e.slot_cv:
            e.wait_lens.clear()

    def test_waiting_shorter_request_wakes_active_prefill_for_immediate_byield(self):
        e = _stub_engine(2)
        bgen_started = threading.Event()
        byield_at = []

        def fake_send(cmd):
            if cmd.startswith("PMATCH "):
                e.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("BGEN "):
                bgen_started.set()
            elif cmd.startswith("BYIELD "):
                byield_at.append(time.monotonic())
                e.lines.put("T 67")
                e.lines.put("DONE 1 60000 10.0 1.0 stop 0 0 0")
                e.lines.put("BADM 0 0")

        e._send = fake_send
        out = []
        th = threading.Thread(target=lambda: out.extend(
            e._generate_batched(list(range(60000)), {"handle": 1, "gen": 1}, 60000, 16, {},
                                threading.Event(), None, None, None)
        ))
        th.start()
        self.assertTrue(bgen_started.wait(5))
        time.sleep(0.02)
        t0 = time.monotonic()
        cancel = threading.Event()
        waiter = threading.Thread(target=lambda: list(e._take_control(cancel, 100)))
        waiter.start()
        th.join(5)
        cancel.set()
        waiter.join(5)
        self.assertEqual(out, [67])
        self.assertEqual(len(byield_at), 1)
        # Immediate _WAKE wakeup sends BYIELD well under the 0.5 s idle poll interval.
        self.assertLess(byield_at[0] - t0, 0.25, byield_at[0] - t0)


if __name__ == "__main__":
    unittest.main()
