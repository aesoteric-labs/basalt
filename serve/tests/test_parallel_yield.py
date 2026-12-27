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

    def test_first_time_long_waiter_cannot_starve_under_continuous_short_arrivals(self):
        e = _stub_engine(8)   # pass_limit = min(4, max(2, 8 // 2)) = 4
        order = []

        def take_long():
            for _ in e._take_control(threading.Event(), 68000):
                pass
            order.append(("long", e._ctl_promoted))
            e._release_control()

        def take_short(i):
            for _ in e._take_control(threading.Event(), 3000):
                pass
            order.append((f"s{i}", e._ctl_promoted))
            e._release_control()

        with e.ctl:
            long_th = threading.Thread(target=take_long)
            long_th.start()
            deadline = time.time() + 5
            while len(e.wait_lens) < 1 and time.time() < deadline:
                time.sleep(0.005)
            shorts = [threading.Thread(target=take_short, args=(i,)) for i in range(8)]
            for th in shorts:
                th.start()
            while len(e.wait_lens) < 9 and time.time() < deadline:
                time.sleep(0.005)
        for th in [long_th, *shorts]:
            th.join(10)
        self.assertFalse(any(th.is_alive() for th in [long_th, *shorts]))
        names = [name for name, _ in order]
        # Exactly pass_limit (4) short arrivals pass the first-time 68K waiter, then 68K is promoted ahead of the rest.
        self.assertEqual(names.index("long"), 4, order)
        self.assertTrue(dict(order)["long"])
        self.assertEqual((e.waiting, e.wait_lens), (0, []))

    def test_wait_urgent_s_aging_promotes_first_time_waiter_with_zero_epoch_advance(self):
        e = _stub_engine(8)
        e.WAIT_URGENT_S = 0.08
        order = []

        def take(name, plen):
            for _ in e._take_control(threading.Event(), plen):
                pass
            order.append((name, e._ctl_promoted))
            e._release_control()

        with e.ctl:
            long_th = threading.Thread(target=take, args=("long68k", 68000))
            long_th.start()
            deadline = time.time() + 5
            while len(e.wait_lens) < 1 and time.time() < deadline:
                time.sleep(0.005)
            # Let the first-time waiter age past WAIT_URGENT_S with zero admissions (ctl_epoch unchanged).
            time.sleep(0.12)
            short_th = threading.Thread(target=take, args=("short3k", 3000))
            short_th.start()
            while len(e.wait_lens) < 2 and time.time() < deadline:
                time.sleep(0.005)
        long_th.join(5)
        short_th.join(5)
        self.assertFalse(long_th.is_alive() or short_th.is_alive())
        self.assertEqual([n for n, _ in order], ["long68k", "short3k"], order)
        self.assertTrue(order[0][1])

    def test_multiple_urgent_waiters_drain_strictly_fifo(self):
        e = _stub_engine(8)
        e.WAIT_URGENT_S = 0.08
        order = []

        def take(name, plen):
            for _ in e._take_control(threading.Event(), plen):
                pass
            order.append(name)
            e._release_control()

        with e.ctl:
            threads = []
            for name, plen in (("long68k", 68000), ("mid30k", 30000), ("short3k", 3000)):
                th = threading.Thread(target=take, args=(name, plen))
                th.start()
                threads.append(th)
                target = len(threads)
                deadline = time.time() + 5
                while len(e.wait_lens) < target and time.time() < deadline:
                    time.sleep(0.002)
                time.sleep(0.015)   # distinct arrival timestamps
            # Age all three past WAIT_URGENT_S so all are urgent simultaneously.
            time.sleep(0.10)
        for th in threads:
            th.join(5)
        self.assertFalse(any(th.is_alive() for th in threads))
        self.assertEqual(order, ["long68k", "mid30k", "short3k"])

    def test_shorter_waiting_respects_front_urgent_waiter_and_promoted_progress_gate(self):
        e = _stub_engine(8)
        e.WAIT_URGENT_S = 0.05
        now = time.monotonic()
        # Old urgent 45K waiter ahead of a fresh 3K waiter: running 68K must NOT yield (would hand ctl to 45K).
        with e.slot_cv:
            e.wait_lens = [
                [45000, None, 0, now - 1.0, 1],
                [3000, None, 0, now, 2],
            ]
        self.assertFalse(e._shorter_waiting(68000))
        # If the front urgent waiter itself is short (3K), yielding DOES help it and is allowed.
        with e.slot_cv:
            e.wait_lens = [
                [3000, None, 0, now - 2.0, 1],
                [45000, None, 0, now - 1.0, 2],
            ]
        self.assertTrue(e._shorter_waiting(68000))
        with e.slot_cv:
            e.wait_lens.clear()

        # Promoted waiter with a warm RESUME prefix must prefill YIELD_PROGRESS_TOKENS beyond RESUME before yielding.
        sent = []

        def fake_send(cmd):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                e.lines.put("PMATCH 1 0:0 0:0 0:0 0:0 0:0 0:0 0:0 0:0")
            elif cmd.startswith("BGEN "):
                with e.slot_cv:
                    e.wait_lens.append([1000, None, e.ctl_epoch, time.monotonic(), 99])
                # 50K restored from conversation-cache, only 4K newly prefilled (< YIELD_PROGRESS_TOKENS = 16384).
                e.lines.put("RESUME 50000")
                e.lines.put("PP 54096 68000 10 1000")
                e.lines.put("T 69")
                e.lines.put("DONE 1 68000 10.0 1.0 stop 0 0 50000")
                e.lines.put("BADM 0 0")

        e._send = fake_send
        orig_take = e._take_control

        def promoted_take(cancel, plen, after_epoch=None):
            gen = orig_take(cancel, plen, after_epoch=after_epoch)
            try:
                while True:
                    yield next(gen)
            except StopIteration as stop:
                e._ctl_promoted = True
                return stop.value

        e._take_control = promoted_take
        out = [t for t in e._generate_batched(list(range(68000)), {"handle": 1, "gen": 1}, 68000, 16, {},
                                              threading.Event(), None, None, None) if t is not None]
        self.assertEqual(out, [69])
        self.assertFalse(any(c.startswith("BYIELD ") for c in sent), sent)
        with e.slot_cv:
            e.wait_lens.clear()

    def test_parked_conversation_cache_prefix_estimation_isolation_ttl_clear_and_bounds(self):
        e = ProcessEngine(
            "missing-executable",
            ["--conversation-cache-mib", "4096", "--conversation-cache-slots", "64", "--conversation-cache-ttl-s", "60"],
            lazy=True,
        )
        e.ended = False
        e.proc = type("P", (), {"poll": staticmethod(lambda: None), "stdin": None})()
        e.info = {"batch_slots": 2, "slot_cache": 1, "continuous": 1}
        e.batch = 2
        e.slot_order = [0, 1]
        e.slot_busy = [False, False]
        e.slot_held = [0, 0]
        e.slot_scope = [None, None]
        e.slot_prompt = [None, None]
        e.slot_cancelled = [False, False]
        e.slot_used = [0.0, 0.0]
        e.slot_epoch = [0, 0]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        self.assertTrue(e.conv_cache_enabled)
        self.assertEqual(e.parked_prompts_cap, 64)
        self.assertEqual(e.conv_cache_ttl_s, 60)

        tok = ByteTokenizer()
        prefix_a = "tenant-a-coding-session " * 2800   # ~67K chars
        pt_a1 = PromptText(tok, prefix_a)
        pt_a2 = PromptText(tok, prefix_a + "delta" * 150)

        # Populate slot 0 with Tenant A's 67K conversation, then displace it with Tenant B's 3K prompt.
        with e.slot_cv:
            e.claim_slot(0, "sess-a", scope="tenant-a")
        e._hold(0, 67784, scope="tenant-a", prompt=(_prompt_key(pt_a1), 67784))
        with e.slot_cv:
            e.claim_slot(0, "sess-b", scope="tenant-b")
        e._hold(0, 0)
        self.assertIsNone(e.slot_prompt[0])
        # Mark all live slots busy to prove estimation comes from parked conversation cache.
        e.slot_busy = [True, True]
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_a2), 68538, session="sess-a", scope="tenant-a"),
            67784,
        )
        # Tenant B and unscoped requests must never match Tenant A's parked prompt.
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_a2), 68538, session="sess-b", scope="tenant-b"),
            0,
        )
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_a2), 68538, session="sess-b", scope=None),
            0,
        )
        # no_store disables estimation and never parks.
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_a2), 68538, session="sess-a", scope="tenant-a", no_store=True),
            0,
        )
        e.slot_busy = [False, False]
        secret_ns = PromptText(tok, "no-store-secret " * 1000)
        with e.slot_cv:
            e.claim_slot(1, "sess-ns", scope="tenant-ns", no_store=True)
        e._hold(1, 0, scope=None, prompt=None)
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(secret_ns), 16000, scope="tenant-ns"),
            0,
        )

        # TTL expiration prunes stale parked entries.
        e.conv_cache_ttl_s = 1
        with e.slot_cv:
            for k, v in list(e.parked_prompts.items()):
                e.parked_prompts[k] = (v[0], v[1], v[2], v[3], time.monotonic() - 5.0, v[5], v[6])
        self.assertEqual(
            e._estimate_cached_prefix(_prompt_key(pt_a2), 68538, session="sess-a", scope="tenant-a"),
            0,
        )
        self.assertEqual(len(e.parked_prompts), 0)
        self.assertEqual(e.parked_prompts_bytes, 0)

        # Re-park and verify _clear_parked_prompts() (called on CACHE CLEAR) empties parked state.
        e.conv_cache_ttl_s = 0
        e._hold(0, 67784, scope="tenant-a", prompt=(_prompt_key(pt_a1), 67784))
        e._hold(0, 0)
        self.assertEqual(e._estimate_cached_prefix(_prompt_key(pt_a2), 68538, scope="tenant-a"), 67784)
        e._clear_parked_prompts()
        self.assertEqual(e._estimate_cached_prefix(_prompt_key(pt_a2), 68538, scope="tenant-a"), 0)
        self.assertEqual(e.parked_prompts_bytes, 0)

        # Entry-count and byte-budget LRU eviction bounds hold strictly.
        e.parked_prompts_cap = 3
        e.PARKED_PROMPTS_MAX_BYTES = 10000
        for idx in range(5):
            key = f"conv-{idx}-" + ("x" * 2000)
            e._hold(0, 2000, scope="t", prompt=(key, 2000))
            e._hold(0, 0)
        self.assertLessEqual(len(e.parked_prompts), 3)
        self.assertLessEqual(e.parked_prompts_bytes, 10000)
        # Oldest entry (conv-0) was evicted; newest entry (conv-4) remains warm.
        self.assertEqual(e._estimate_cached_prefix("conv-0-" + ("x" * 2000) + "z", 2050, scope="t"), 0)
        self.assertEqual(e._estimate_cached_prefix("conv-4-" + ("x" * 2000) + "z", 2050, scope="t"), 2000)
        # Oversized single entry (> PARKED_PROMPTS_MAX_BYTES) is skipped rather than exceeding the budget.
        huge = "huge-" + ("y" * 12000)
        e._hold(0, 12000, scope="t", prompt=(huge, 12000))
        e._hold(0, 0)
        self.assertLessEqual(e.parked_prompts_bytes, 10000)
        self.assertEqual(e._estimate_cached_prefix(huge + "z", 12050, scope="t"), 0)

        # Continuing a conversation in place (`park=False`) does NOT self-park its superseded prefix.
        e._clear_parked_prompts()
        e.PARKED_PROMPTS_MAX_BYTES = 1024 * 1024
        e._hold(0, 2000, scope="t", prompt=("turn1-" + ("m" * 2000), 2000))
        e._hold(0, 0, park=False)
        self.assertEqual(len(e.parked_prompts), 0)
        self.assertEqual(e._estimate_cached_prefix("turn1-" + ("m" * 2000) + "z", 2050, scope="t"), 0)

        # Distinct prompts with identical head, tail, and length do not overwrite each other in parked_prompts.
        e.parked_prompts_cap = 8
        p_mid1 = ("H" * 100) + ("A" * 2000) + ("T" * 100)
        p_mid2 = ("H" * 100) + ("B" * 2000) + ("T" * 100)
        e._hold(0, 2200, scope="t", prompt=(p_mid1, 2200))
        e._hold(0, 0)
        e._hold(0, 2200, scope="t", prompt=(p_mid2, 2200))
        e._hold(0, 0)
        self.assertEqual(len(e.parked_prompts), 2)
        self.assertEqual(e._estimate_cached_prefix(p_mid1 + "z", 2250, scope="t"), 2200)
        self.assertEqual(e._estimate_cached_prefix(p_mid2 + "z", 2250, scope="t"), 2200)

        # Expired idle slot is not re-parked with a refreshed TTL clock on displacement.
        e._clear_parked_prompts()
        e.slot_held_at = [0.0, 0.0]
        e.conv_cache_ttl_s = 1
        e._hold(0, 2200, scope="t", prompt=(p_mid1, 2200))
        e.slot_held_at[0] = time.monotonic() - 5.0
        e._hold(0, 0)
        self.assertEqual(len(e.parked_prompts), 0)

        # RAM-only flag sizing respects --conversation-cache-slots 0 (disabled) and C++ default 4 slots.
        e_zero = ProcessEngine("missing-executable", ["--conversation-cache-mib", "4096", "--conversation-cache-slots", "0"], lazy=True)
        self.assertFalse(e_zero.conv_cache_enabled)
        e_def = ProcessEngine("missing-executable", ["--conversation-cache-mib", "4096"], lazy=True)
        self.assertTrue(e_def.conv_cache_enabled)
        self.assertEqual(e_def.parked_prompts_cap, 4)
        e_neg = ProcessEngine("missing-executable", ["--conversation-cache-mib", "-10"], lazy=True)
        self.assertFalse(e_neg.conv_cache_enabled)
        e_disk = ProcessEngine("missing-executable", ["--conversation-cache-disk-mib", "32768"], lazy=True)
        self.assertTrue(e_disk.conv_cache_enabled)
        self.assertEqual(e_disk.parked_prompts_cap, 64)

    def test_yield_progress_ready_time_quantum_bounds_slow_monolith_and_respects_resume(self):
        e = _stub_engine(4)
        e.YIELD_PROGRESS_S = 2.0
        # Below YIELDS_MAX, yielding is allowed immediately without waiting on progress or time.
        self.assertTrue(e._yield_progress_ready(0, 0, 0, 100.0, now=100.0))
        self.assertTrue(e._yield_progress_ready(e.YIELDS_MAX - 1, 0, 0, 100.0, now=100.0))

        # At YIELDS_MAX with zero forward progress past RESUME/last_yield_at, time alone must NOT trigger a yield.
        e._reset_read()
        e._note_resume("RESUME 50000")
        self.assertFalse(e._yield_progress_ready(e.YIELDS_MAX, 50000, 50000, 100.0, now=120.0))

        # After one 512-token slice (well under YIELD_PROGRESS_TOKENS=16384), wait until YIELD_PROGRESS_S elapses.
        e._note_read(["PP", "50512", "564819", "1000", "512.0"])
        resume_t = e._resume_monotonic()
        self.assertNotIn("resume_t", e.prompt_progress())
        self.assertFalse(e._yield_progress_ready(e.YIELDS_MAX, 50000, 50000, resume_t - 5.0, now=resume_t + 1.0))
        # Restore latency before RESUME must not burn the prefill quantum, and once YIELD_PROGRESS_S passes after
        # RESUME with forward progress, yielding unlocks immediately.
        self.assertTrue(e._yield_progress_ready(e.YIELDS_MAX, 50000, 50000, resume_t - 5.0, now=resume_t + 2.0))

        # Fast hardware reaching YIELD_PROGRESS_TOKENS unlocks immediately even before YIELD_PROGRESS_S.
        e._note_read(["PP", str(50000 + e.YIELD_PROGRESS_TOKENS), "564819", "50", "327680.0"])
        self.assertTrue(e._yield_progress_ready(e.YIELDS_MAX, 50000, 50000, resume_t, now=resume_t + 0.05))

    def test_short_prompt_preempts_slow_500k_monolith_within_time_quantum(self):
        """A short prompt arriving while a 565K monolith is mid-prefill past YIELDS_MAX finishes within 1-2 slices
        instead of waiting for 16,384 tokens."""
        e = _stub_engine(4)
        e.max_context = 1048576
        e.YIELD_PROGRESS_S = 0.06
        e.YIELD_PROGRESS_TOKENS = 16384
        # Pre-seed slot 1 with 1058 tokens (tiny cached prompt) and slot 2 with 277444 tokens (warm cached prompt).
        e._hold(1, 1058, prompt=(_prompt_key(list(range(1058))), 1058))
        e._hold(2, 277444, prompt=(_prompt_key(list(range(277444))), 277444))
        monolith_n = 564819
        monolith_slice = 512
        slice_delay_s = 0.03
        # Monolith starts already past YIELDS_MAX (as after 2 prior yields or urgent promotion) at pos=100000.
        e._hold(0, 100000)
        monolith_pos = 100000
        monolith_yield_positions = []
        finish_times = {}
        short_started = threading.Event()
        monolith_running = threading.Event()
        byield_ev = threading.Event()
        state_lock = threading.Lock()
        active_cmd = [None]

        def drive_monolith(slot: int):
            nonlocal monolith_pos
            e.lines.put(f"RESUME {monolith_pos}")
            monolith_running.set()
            slices_this_turn = 0
            while monolith_pos < monolith_n:
                time.sleep(slice_delay_s)
                with state_lock:
                    monolith_pos = min(monolith_n, monolith_pos + monolith_slice)
                    pos = monolith_pos
                slices_this_turn += 1
                e.lines.put(f"PP {pos} {monolith_n} {int(slices_this_turn * slice_delay_s * 1000)} 512.0")
                if byield_ev.is_set() and pos < monolith_n:
                    byield_ev.clear()
                    monolith_yield_positions.append(pos)
                    e.lines.put(f"YIELDED {slot} {pos}")
                    e.lines.put(f"DONE 0 {monolith_n} 10.0 0.0 cancel 0 0 100000")
                    e.lines.put(f"BADM {slot} 0")
                    return
                # Cap the mock monolith after yielding twice so the test finishes quickly once short prompts complete.
                if len(monolith_yield_positions) >= 2 and slices_this_turn >= 2:
                    monolith_pos = monolith_n
            e.lines.put("T 70")
            e.lines.put(f"DONE 1 {monolith_n} 10.0 1.0 stop 0 0 100000")
            e.lines.put(f"BADM {slot} 0")

        def fake_send(cmd: str):
            if cmd.startswith("PMATCH "):
                h = int(cmd.split()[1])
                if h == 10:
                    e.lines.put(f"PMATCH 10 {monolith_pos}:{monolith_pos} 0:1058 0:277444 0:0")
                elif h == 11:
                    e.lines.put(f"PMATCH 11 0:{monolith_pos} 1058:1058 0:277444 0:0")
                elif h == 12:
                    e.lines.put(f"PMATCH 12 0:{monolith_pos} 0:1058 277444:277444 0:0")
            elif cmd.startswith("BYIELD "):
                byield_ev.set()
            elif cmd.startswith("BGEN "):
                parts = cmd.split()
                slot = int(parts[1])
                ref = parts[-1]
                active_cmd[0] = (slot, ref)
                if ref == "#10":
                    threading.Thread(target=drive_monolith, args=(slot,), daemon=True).start()
                elif ref == "#11":
                    e.lines.put("RESUME 1058")
                    e.lines.put("T 71")
                    e.lines.put("DONE 1 1059 1.0 1.0 stop 0 0 1058")
                    e.lines.put(f"BADM {slot} 0")
                elif ref == "#12":
                    e.lines.put("RESUME 277444")
                    e.lines.put("T 72")
                    e.lines.put("DONE 1 277764 2.0 1.0 stop 0 0 277444")
                    e.lines.put(f"BADM {slot} 0")

        e._send = fake_send
        # Force the monolith to start as promoted (yields == YIELDS_MAX), exercising the post-YIELDS_MAX time gate.
        orig_take = e._take_control

        def promote_monolith(cancel, plen, after_epoch=None, **kw):
            gen = orig_take(cancel, plen, after_epoch=after_epoch, **kw)
            try:
                while True:
                    yield next(gen)
            except StopIteration as stop:
                if plen > 400000:
                    e._ctl_promoted = True
                return stop.value

        e._take_control = promote_monolith
        outs = {}
        errors = []

        def run_req(name, handle, req_ids):
            try:
                t0 = time.monotonic()
                toks = [t for t in e._generate_batched(req_ids, {"handle": handle, "gen": 1}, len(req_ids), 16, {},
                                                       threading.Event(), None, None, None) if t is not None]
                outs[name] = toks
                finish_times[name] = time.monotonic() - t0
            except BaseException as exc:  # noqa: BLE001
                errors.append((name, exc))

        mono_ids = [5] * monolith_n
        s1_ids = list(range(1058)) + [999]
        s4_ids = list(range(277444)) + [888] * 320

        t_mono = threading.Thread(target=run_req, args=("monolith", 10, mono_ids))
        t_mono.start()
        self.assertTrue(monolith_running.wait(5))

        t_s1 = threading.Thread(target=run_req, args=("s1", 11, s1_ids))
        t_s1.start()
        t_s1.join(5)
        self.assertFalse(t_s1.is_alive())
        short_started.set()

        # Second short prompt arrives after monolith resumes past YIELDS_MAX -> still yields within YIELD_PROGRESS_S.
        time.sleep(0.02)
        t_s4 = threading.Thread(target=run_req, args=("s4", 12, s4_ids))
        t_s4.start()
        t_s4.join(5)
        self.assertFalse(t_s4.is_alive())
        t_mono.join(10)
        self.assertFalse(t_mono.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(outs, {"s1": [71], "s4": [72], "monolith": [70]})
        # Both short prompts preempted the monolith after far fewer than YIELD_PROGRESS_TOKENS (16,384) tokens!
        self.assertGreaterEqual(len(monolith_yield_positions), 2, monolith_yield_positions)
        self.assertLess(monolith_yield_positions[0] - 100000, 4096, monolith_yield_positions)
        self.assertLess(monolith_yield_positions[1] - monolith_yield_positions[0], 4096, monolith_yield_positions)
        self.assertLess(finish_times["s1"], 1.0, finish_times)
        self.assertLess(finish_times["s4"], 1.0, finish_times)
        self.assertFalse(any(e.slot_busy))
        self.assertEqual((e.waiting, e.wait_lens), (0, []))

    def test_continuous_short_prompts_cannot_starve_long_monolith_under_time_quantum(self):
        """Under nonstop short-prompt arrivals, a long prompt promoted past YIELDS_MAX makes strictly positive
        forward progress (>= YIELD_PROGRESS_S) on every resumed turn and completes without starving."""
        e = _stub_engine(4)
        e.YIELD_PROGRESS_S = 0.05
        e.YIELD_PROGRESS_TOKENS = 16384
        e.WAIT_URGENT_S = 0.15
        long_n = 8192
        slice_rows = 512
        long_pos = 0
        yield_positions = []
        turn_durations = []
        byield_ev = threading.Event()
        long_done = threading.Event()
        state_lock = threading.Lock()

        def drive_long(slot: int):
            nonlocal long_pos
            t0 = time.monotonic()
            e.lines.put(f"RESUME {long_pos}")
            while long_pos < long_n:
                time.sleep(0.02)
                with state_lock:
                    long_pos = min(long_n, long_pos + slice_rows)
                    pos = long_pos
                e.lines.put(f"PP {pos} {long_n} 20 512.0")
                if byield_ev.is_set() and pos < long_n:
                    byield_ev.clear()
                    yield_positions.append(pos)
                    turn_durations.append(time.monotonic() - t0)
                    e.lines.put(f"YIELDED {slot} {pos}")
                    e.lines.put(f"DONE 0 {long_n} 10.0 0.0 cancel 0 0 0")
                    e.lines.put(f"BADM {slot} 0")
                    return
            e.lines.put("T 80")
            e.lines.put(f"DONE 1 {long_n} 10.0 1.0 stop 0 0 0")
            e.lines.put(f"BADM {slot} 0")

        def fake_send(cmd: str):
            if cmd.startswith("PMATCH "):
                h = int(cmd.split()[1])
                if h == 1:
                    e.lines.put(f"PMATCH 1 {long_pos}:{long_pos} 0:0 0:0 0:0")
                else:
                    e.lines.put(f"PMATCH {h} 0:{long_pos} 0:0 0:0 0:0")
            elif cmd.startswith("BYIELD "):
                byield_ev.set()
            elif cmd.startswith("BGEN "):
                parts = cmd.split()
                slot, ref = int(parts[1]), parts[-1]
                if ref == "#1":
                    threading.Thread(target=drive_long, args=(slot,), daemon=True).start()
                else:
                    e.lines.put("RESUME 0")
                    e.lines.put("T 81")
                    e.lines.put("DONE 1 64 1.0 1.0 stop 0 0 0")
                    e.lines.put(f"BADM {slot} 0")

        e._send = fake_send
        errors = []
        short_done = []

        def run_long():
            try:
                toks = [t for t in e._generate_batched([3] * long_n, {"handle": 1, "gen": 1}, long_n, 16, {},
                                                       threading.Event(), None, None, None) if t is not None]
                self.assertEqual(toks, [80])
            except BaseException as exc:  # noqa: BLE001
                errors.append(("long", exc))
            finally:
                long_done.set()

        def run_short(idx: int):
            try:
                toks = [t for t in e._generate_batched([7] * 64, {"handle": idx, "gen": 1}, 64, 16, {},
                                                       threading.Event(), None, None, None) if t is not None]
                short_done.append((idx, toks))
            except BaseException as exc:  # noqa: BLE001
                errors.append((f"short-{idx}", exc))

        t_long = threading.Thread(target=run_long)
        t_long.start()
        short_threads = []
        for idx in range(2, 18):
            if long_done.is_set():
                break
            th = threading.Thread(target=run_short, args=(idx,))
            th.start()
            short_threads.append(th)
            time.sleep(0.025)
        t_long.join(15)
        for th in short_threads:
            th.join(10)
        self.assertFalse(t_long.is_alive())
        self.assertFalse(any(th.is_alive() for th in short_threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(short_done), len(short_threads))
        # Past YIELDS_MAX, every subsequent yield required strictly forward progress AND >= YIELD_PROGRESS_S wall time.
        self.assertGreater(len(yield_positions), e.YIELDS_MAX, yield_positions)
        for prev, cur in zip(yield_positions[e.YIELDS_MAX - 1:], yield_positions[e.YIELDS_MAX:]):
            self.assertGreater(cur, prev, yield_positions)
        for dt in turn_durations[e.YIELDS_MAX:]:
            self.assertGreaterEqual(dt, e.YIELD_PROGRESS_S * 0.9, turn_durations)
        self.assertFalse(any(e.slot_busy))
        self.assertEqual((e.waiting, e.wait_lens), (0, []))


if __name__ == "__main__":
    unittest.main()
