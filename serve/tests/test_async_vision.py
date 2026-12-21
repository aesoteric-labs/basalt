"""Non-blocking multi-image vision encoding, batch-mode FIFO decoupling, cancellation, and cleanup."""
from __future__ import annotations

import base64
import queue
import shutil
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.engine.errors import ClientGone
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_control import WakeEvent
from serve.engine.vision import EngineVision, Vision
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def _make_data_url(tag: int) -> str:
    return "data:image/png;base64," + base64.b64encode(PNG + bytes([tag])).decode("ascii")


def _bare_batch_engine(batch: int = 8) -> ProcessEngine:
    e = ProcessEngine.__new__(ProcessEngine)
    e.batch = batch
    e.lines = queue.Queue()
    e.slot_cv = threading.Condition()
    e.slot_busy = [False] * batch
    e.ctl = threading.Lock()
    e.waiting = 0
    e.wait_lens = []
    e.admitting = 0
    e.ctl_epoch = 0
    e.ended = False
    e.unloaded = False
    e.starting = False
    e.silence_s = 30.0
    e.silent_note = None
    e.info = {}
    e.proc = SimpleNamespace(poll=lambda: None, kill=lambda: None, wait=lambda timeout=None: 0)
    return e


class AsyncVisionTests(unittest.TestCase):
    def test_engine_vision_splits_per_image_when_batch_slots_are_active(self):
        eng = _bare_batch_engine(batch=8)
        eng.slot_busy = [True] * 8
        calls: list[int] = []
        interleaved = threading.Event()
        after_first = threading.Event()

        def fake_send(cmd: str):
            parts = cmd.split()[1:]
            calls.append(len(parts) // 2)
            for idx in range(0, len(parts), 2):
                Path(parts[idx + 1]).write_bytes(b"SVE1DATA")
                eng.lines.put("ENC OK 8 2 4 12\n")
            if len(calls) == 1:
                after_first.set()
                # Wait deterministically until short_waiter has registered in wait_lens before releasing ctl.
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    with eng.slot_cv:
                        if eng.waiting > 0:
                            break
                    time.sleep(0.002)

        eng._send = fake_send

        # A waiting shorter text request on self.ctl must cut in between image 1 and image 2.
        def short_waiter():
            self.assertTrue(after_first.wait(5))
            turn = eng._take_control(threading.Event(), 32)
            try:
                while True:
                    next(turn)
            except StopIteration as done:
                self.assertTrue(done.value)
            try:
                self.assertLess(len(calls), 6)
                interleaved.set()
            finally:
                eng._release_control()

        t = threading.Thread(target=short_waiter, daemon=True)
        t.start()

        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(eng)
        imgs = [PNG + bytes([i]) for i in range(6)]
        combined, counts = v.encode(imgs)
        combined.unlink(missing_ok=True)
        t.join(5)

        self.assertEqual(counts, [8] * 6)
        self.assertEqual(calls, [1] * 6)
        self.assertTrue(interleaved.is_set(), "short text waiter did not interleave between images")
        self.assertEqual(v.pinned, {})
        self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".part")], [])

    def test_engine_vision_stays_single_enc_when_idle(self):
        eng = _bare_batch_engine(batch=8)
        calls: list[int] = []

        def fake_send(cmd: str):
            parts = cmd.split()[1:]
            calls.append(len(parts) // 2)
            for idx in range(0, len(parts), 2):
                Path(parts[idx + 1]).write_bytes(b"SVE1IDLE")
                eng.lines.put("ENC OK 6 2 3 5\n")

        eng._send = fake_send
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(eng)
        combined, counts = v.encode([PNG + bytes([i]) for i in range(5)])
        combined.unlink(missing_ok=True)
        self.assertEqual(counts, [6] * 5)
        self.assertEqual(calls, [5])

    def test_engine_vision_no_cache_splits_when_batch_active_and_cleans_up(self):
        eng = _bare_batch_engine(batch=4)
        eng.slot_busy[0] = True
        calls: list[int] = []

        def fake_send(cmd: str):
            parts = cmd.split()[1:]
            calls.append(len(parts) // 2)
            for idx in range(0, len(parts), 2):
                Path(parts[idx + 1]).write_bytes(b"SVE1NC")
                eng.lines.put("ENC OK 4 2 2 3\n")

        eng._send = fake_send
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(eng)
        combined, counts = v.encode([PNG + bytes([i]) for i in range(4)], no_cache=True)
        combined.unlink(missing_ok=True)
        self.assertEqual(counts, [4] * 4)
        self.assertEqual(calls, [1] * 4)
        self.assertEqual(list(v.dir.iterdir()), [])

    def test_batch_mode_encode_media_does_not_hold_fifo_and_blocks_lifecycle_ops(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        eng = MockEngine(tok, "ok", max_context=4096, batch=8)
        eng.alive = lambda: True
        eng.unload = lambda: None
        eng.can_sleep = lambda: True
        eng.sleep = lambda **kw: {}
        started = threading.Event()
        release = threading.Event()

        v = Vision.__new__(Vision)
        v._init_workdir("basalt-vision")
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v._init_cache({})
        v.stopped = False
        v.proc = SimpleNamespace(poll=lambda: None)

        def slow_enc(img: Path, out: Path, cancel=None) -> str:
            started.set()
            release.wait(5)
            out.write_bytes(b"SVE1SLOW")
            return "OK 5 1 5 20"

        v._enc = slow_enc
        svc = Service(eng, tok, tpl, vision=v)
        msgs = [{"role": "user", "content": [{"type": "image", "source": _make_data_url(1)},
                                             {"type": "text", "text": "hi"}]}]
        out: list = []

        def worker():
            ids, _, _ = svc.prepare(msgs, None, {}, 32)
            if svc.embeddings.path:
                Path(svc.embeddings.path).unlink(missing_ok=True)
            out.append(len(ids))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.assertTrue(started.wait(5))

        # Service FIFO is free for concurrent text requests / ensure_loaded() while sidecar encodes.
        acquired = svc.fifo.acquire(blocking=False)
        if acquired:
            svc.fifo.release()
        self.assertTrue(acquired, "batch-mode _encode_media must not hold self.fifo across vision encoding")
        self.assertEqual(svc.unload(), "busy")
        self.assertEqual(svc.sleep(), "busy")
        svc.vram_queued = {"reserve_mib": 1024}
        self.assertIsNone(svc._apply_vram(0))
        svc.vram_queued = None

        release.set()
        t.join(5)
        self.assertEqual(len(out), 1)
        self.assertFalse(svc._media_busy())

    def test_engine_vision_cancellation_aborts_remaining_images_and_cleans_temp_files(self):
        eng = _bare_batch_engine(batch=8)
        eng.slot_busy[0] = True
        cancel = WakeEvent()
        encoded: list[int] = []

        def fake_send(cmd: str):
            if cmd == "STOP":
                return
            parts = cmd.split()[1:]
            for idx in range(0, len(parts), 2):
                Path(parts[idx + 1]).write_bytes(b"SVE1C")
                eng.lines.put("ENC OK 4 2 2 5\n")
            encoded.append(len(parts) // 2)
            if len(encoded) == 2:
                cancel.set()

        eng._send = fake_send
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(eng)
        with self.assertRaises(ClientGone):
            v.encode([PNG + bytes([i]) for i in range(8)], cancel=cancel)

        self.assertEqual(encoded, [1, 1])
        self.assertEqual(v.pinned, {})
        self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".part")], [])
        self.assertTrue(eng.ctl.acquire(blocking=False))
        eng.ctl.release()

    def test_process_encode_cancellation_while_waiting_and_inflight(self):
        # 1. Cancelled while waiting for self.ctl: never sends ENC and releases cleanly.
        eng = _bare_batch_engine(batch=4)
        sent: list[str] = []
        eng._send = sent.append
        cancel = WakeEvent()
        eng.ctl.acquire()

        def trigger():
            time.sleep(0.05)
            cancel.set()

        threading.Thread(target=trigger, daemon=True).start()
        try:
            with self.assertRaises(ClientGone):
                eng.encode_images([("/a.img", "/a.part")], cancel=cancel)
        finally:
            eng.ctl.release()
        self.assertEqual(sent, [])

        # 2. Cancelled while ENC is in flight: sends STOP, drains ENC ERR, keeps stream synced.
        eng2 = _bare_batch_engine(batch=4)
        sent2: list[str] = []
        cancel2 = WakeEvent()

        def fake_send2(cmd: str):
            sent2.append(cmd)
            if cmd.startswith("ENC "):
                threading.Thread(target=lambda: (time.sleep(0.03), cancel2.set()), daemon=True).start()
            elif cmd == "STOP":
                eng2.lines.put("ENC ERR cancelled\n")

        eng2._send = fake_send2
        with self.assertRaises(ClientGone):
            eng2.encode_images([("/a.img", "/a.part"), ("/b.img", "/b.part")], cancel=cancel2)
        self.assertEqual(sent2, ["ENC /a.img /a.part /b.img /b.part", "STOP"])
        self.assertTrue(eng2.lines.empty())
        self.assertTrue(eng2.ctl.acquire(blocking=False))
        eng2.ctl.release()

    def test_sidecar_cancellation_under_contention_auto_restarts_for_waiting_peer(self):
        v = Vision.__new__(Vision)
        v._init_workdir("basalt-vision")
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v._init_cache({})
        v.stopped = False
        v.spawn = (["basalt-vision"], None, None)

        in_read = threading.Event()
        unblock = threading.Event()
        restarts = 0

        class HungProc:
            def __init__(self):
                self.killed = False
                self.stdin = SimpleNamespace(write=lambda _: None, flush=lambda: None, close=lambda: None)
                self.stdout = SimpleNamespace(readline=self._readline, close=lambda: unblock.set())
                self.stderr = None
            def _readline(self):
                in_read.set()
                unblock.wait(5)
                return ""
            def poll(self):
                return 0 if self.killed else None
            def kill(self):
                self.killed = True
                unblock.set()
            def wait(self, timeout=None):
                return 0

        class HealthyProc:
            def __init__(self):
                self.out_q: queue.Queue = queue.Queue()
                self.stdin = SimpleNamespace(write=self._write, flush=lambda: None, close=lambda: None)
                self.stdout = SimpleNamespace(readline=lambda: self.out_q.get(timeout=5), close=lambda: None)
                self.stderr = None
            def _write(self, cmd: str):
                parts = cmd.strip().split()
                Path(parts[2]).write_bytes(b"SVE1OK")
                self.out_q.put("OK 4 2 2 3\n")
            def poll(self):
                return None
            def kill(self):
                pass
            def wait(self, timeout=None):
                return 0

        def fake_start():
            nonlocal restarts
            restarts += 1
            v.proc = HealthyProc()
            v.stopped = False

        v.proc = HungProc()
        v._start = fake_start

        cancel_a = WakeEvent()
        err_a: list[Exception] = []
        res_b: list = []

        def req_a():
            try:
                v.encode([PNG + b"req_a"], cancel=cancel_a)
            except Exception as e:
                err_a.append(e)

        def req_b():
            combined, counts = v.encode([PNG + b"req_b"])
            combined.unlink(missing_ok=True)
            res_b.append(counts)

        ta = threading.Thread(target=req_a, daemon=True)
        ta.start()
        self.assertTrue(in_read.wait(5))
        tb = threading.Thread(target=req_b, daemon=True)
        tb.start()
        time.sleep(0.03)
        cancel_a.set()
        ta.join(5)
        tb.join(5)

        self.assertEqual(len(err_a), 1)
        self.assertIsInstance(err_a[0], ClientGone)
        self.assertEqual(restarts, 1)
        self.assertEqual(res_b, [[4]])
        self.assertEqual(v.pinned, {})
        self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".part")], [])

    def test_engine_vision_video_does_not_hold_cache_lock_across_encv(self):
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        in_encv = threading.Event()
        release_encv = threading.Event()

        class FakeEng:
            def encode_images(self, jobs):
                for _, out in jobs:
                    out.write_bytes(b"SVE1IMG")
                return ["OK 4 2 2 2"] * len(jobs)
            def encode_video(self, vid, out, words, cancel=None):
                in_encv.set()
                release_encv.wait(5)
                Path(out).write_bytes(b"SVE1VID")
                return "OK 1 2 2 10 0.5"

        v.attach(FakeEng())
        # Pre-cache one image.
        c0, _ = v.encode([PNG + b"cached"])
        c0.unlink(missing_ok=True)

        vid_done = []
        t = threading.Thread(target=lambda: vid_done.append(v.encode_media([("video", b"mp4", {})])), daemon=True)
        t.start()
        self.assertTrue(in_encv.wait(5))

        # Cached image encode must complete immediately while ENCV is in flight (lock is NOT held).
        c1, counts = v.encode([PNG + b"cached"])
        c1.unlink(missing_ok=True)
        self.assertEqual(counts, [4])

        release_encv.set()
        t.join(5)
        self.assertEqual(len(vid_done), 1)
        vid_done[0][0].unlink(missing_ok=True)

    def test_concurrent_same_key_encode_preserves_cache_bytes_accounting(self):
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        barrier = threading.Barrier(2)

        class FakeEng:
            def encode_images(self, jobs):
                barrier.wait(5)
                for _, out in jobs:
                    out.write_bytes(b"SVE1SAME")
                return ["OK 4 2 2 2"] * len(jobs)

        v.attach(FakeEng())
        out_paths = []
        threads = [
            threading.Thread(target=lambda: out_paths.append(v.encode([PNG + b"dup"])[0]), daemon=True)
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        for p in out_paths:
            p.unlink(missing_ok=True)
        self.assertEqual(len(out_paths), 2)
        self.assertEqual(v.cache_bytes, len(b"SVE1SAME"))

    def test_error_cleanup_on_engine_vision(self):
        eng = _bare_batch_engine(batch=4)
        eng.slot_busy[0] = True
        calls = 0

        def fake_send(cmd: str):
            nonlocal calls
            calls += 1
            parts = cmd.split()[1:]
            if calls == 1:
                Path(parts[1]).write_bytes(b"SVE1OK")
                eng.lines.put("ENC OK 4 2 2 5\n")
            else:
                eng.lines.put("ENC ERR corrupt image\n")

        eng._send = fake_send
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(eng)
        with self.assertRaisesRegex(ValueError, "corrupt image"):
            v.encode([PNG + bytes([i]) for i in range(4)])
        self.assertEqual(calls, 2)
        self.assertEqual(v.pinned, {})
        self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".part")], [])


if __name__ == "__main__":
    unittest.main()
