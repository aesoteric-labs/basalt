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
        started = threading.Event()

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
            started.set()
        for th in (long_th, s1, s2, s3):
            th.join(10)
        self.assertFalse(any(th.is_alive() for th in (long_th, s1, s2, s3)))
        # Exactly 2 short requests pass the yielded read, then the yielded read becomes urgent ahead of the 3rd.
        self.assertEqual(order.index("long"), 2, order)
        self.assertEqual((e.waiting, e.wait_lens), (0, []))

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
