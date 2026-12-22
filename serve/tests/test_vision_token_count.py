"""Tests for token-count cancellation, encode_waiting isolation from slot_stats, and deepseek41 fast image counting."""
from __future__ import annotations

import base64
import io
import json
import os
import queue
import shutil
import socket
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from PIL import Image  # noqa: E402
except ImportError:
    Image = None

from serve.engine.errors import ClientGone  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.process_control import WakeEvent  # noqa: E402
from serve.engine.process_lines import info_facts  # noqa: E402
from serve.engine.slots import AdmissionQueue  # noqa: E402
from serve.engine.vision import EngineVision, Vision  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.models import parse_vision_plan  # noqa: E402
from serve.models.deepseek41 import plan_image_tokens  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
TINY_PNG = PNG_MAGIC + b"0" * 32


def _png_bytes(w: int, h: int, color=(12, 34, 56)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _exif_rotated_jpeg(w: int, h: int, orientation: int = 6) -> bytes:
    img = Image.new("RGB", (w, h), (90, 100, 110))
    exif = img.getexif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def _oversized_png_header(w: int, h: int) -> bytes:
    """Minimal PNG header claiming w x h (> 64 MP) with an empty IDAT."""
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    import zlib
    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)
    return PNG_MAGIC + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def _bare_batch_engine(batch: int = 4) -> ProcessEngine:
    e = ProcessEngine.__new__(ProcessEngine)
    e.batch = batch
    e.max_context = 4096
    e.lines = queue.Queue()
    e.slot_cv = threading.Condition()
    e.slot_busy = [False] * batch
    e.slot_order = list(range(batch))
    e.slot_q = [queue.Queue() for _ in range(batch)]
    e.slot_held = [0] * batch
    e.slot_held_at = [0.0] * batch
    e.slot_epoch = [0] * batch
    e.slot_used = [0.0] * batch
    e.slot_owner = {}
    e.slot_thread = [None] * batch
    e.slot_ends = 0
    e.ctl = threading.Lock()
    e.waiting = 0
    e.encode_waiting = 0
    e.wait_lens = []
    e.admitting = 0
    e.ctl_epoch = 0
    e._wait_seq = 0
    e._ctl_promoted = False
    e.admission = AdmissionQueue()
    e.ended = False
    e.unloaded = False
    e.starting = False
    e.silence_s = 30.0
    e.silent_note = None
    e.info = {}
    e.gen = 1
    e.proc = SimpleNamespace(poll=lambda: None, kill=lambda: None, wait=lambda timeout=None: 0)
    return e


def _http_post(port: int, path: str, body: dict) -> tuple[int, dict]:
    raw = json.dumps(body).encode("utf-8")
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        req = (f"POST {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n").encode() + raw
        s.sendall(req)
        chunks = []
        while part := s.recv(4096):
            chunks.append(part)
    resp = b"".join(chunks).decode("utf-8")
    head, _, payload = resp.partition("\r\n\r\n")
    code = int(head.splitlines()[0].split()[1])
    return code, json.loads(payload)


class VisionTokenCountCancelTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")

    def _run_disconnect_test(self, path: str, body: dict):
        eng = MockEngine(self.tok, "ok", max_context=4096, batch=4)
        entered = threading.Event()
        cancelled = threading.Event()
        exited = threading.Event()
        encode_calls = []

        class BlockingVision:
            mode = "dynamic"

            def read(self, sources, allowed=None, *, no_cache=False, cancel=None):
                return [b"img" for _ in sources]

            def encode(self, datas, *, no_cache=False, cancel=None):
                encode_calls.append(len(datas))
                entered.set()
                if cancel is not None and cancel.wait(5.0):
                    cancelled.set()
                    exited.set()
                    raise ClientGone
                exited.set()
                raise AssertionError("cancel event was not set after client disconnect")

        svc = Service(eng, self.tok, self.tpl, vision=BlockingVision())
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        raw = json.dumps(body).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        try:
            sock.sendall((f"POST {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
                          f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n").encode() + raw)
            self.assertTrue(entered.wait(5.0), f"{path} never entered vision.encode")
        finally:
            sock.close()

        self.assertTrue(cancelled.wait(5.0), f"{path} did not propagate client disconnect cancel")
        self.assertTrue(exited.wait(5.0))
        self.assertEqual(encode_calls, [1])
        self.assertEqual(svc.images_waiting, 0)

    def test_openai_input_tokens_cancels_on_client_disconnect(self):
        img_url = _data_url(TINY_PNG)
        body = {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "count"},
                {"type": "image_url", "image_url": {"url": img_url}},
            ]}],
        }
        self._run_disconnect_test("/v1/chat/completions/input_tokens", body)

    def test_anthropic_count_tokens_cancels_on_client_disconnect(self):
        b64 = base64.b64encode(TINY_PNG).decode("ascii")
        body = {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "count"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            ]}],
        }
        self._run_disconnect_test("/v1/messages/count_tokens", body)

    @unittest.skipIf(Image is None, "Pillow not installed")
    def test_fast_image_count_checks_cancel_between_images(self):
        eng = MockEngine(self.tok, "ok", max_context=4096)
        eng.info = {"vision_plan": "deepseek41:14:3:3136:1024"}
        v = Vision.__new__(Vision)
        v._init_cache({})
        svc = Service(eng, self.tok, self.tpl, vision=v)
        cancel = WakeEvent()
        urls = [_data_url(_png_bytes(32 + i, 32)) for i in range(4)]
        msgs = [{"role": "user", "content": [{"type": "image", "source": u} for u in urls]}]
        seen = []

        orig_read = v.read
        def spy_read(sources, allowed=None, *, no_cache=False, cancel=None):
            res = orig_read(sources, allowed, no_cache=no_cache, cancel=cancel)
            return res

        from serve import service_prompt as sp_mod
        orig_measure = sp_mod.measure_image
        def spy_measure(data):
            seen.append(len(data))
            if len(seen) == 1:
                cancel.set()
            return orig_measure(data)

        with mock.patch.object(v, "read", spy_read), mock.patch.object(sp_mod, "measure_image", spy_measure):
            with self.assertRaises(ClientGone):
                svc.count_input_tokens(msgs, None, {}, cancel=cancel)
        self.assertEqual(len(seen), 1)


class EncodeWaitingStatsTests(unittest.TestCase):
    def test_encode_waiters_do_not_corrupt_slot_stats_or_queue_depth(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        eng = _bare_batch_engine(batch=4)
        svc = Service(eng, tok, tpl)
        # Simulate 2 active generation requests in live_reqs.
        svc.live_reqs = {
            1: ({"busy": True, "started": time.time(), "first_token": time.time(), "generated": 10}, []),
            2: ({"busy": True, "started": time.time(), "first_token": time.time(), "generated": 5}, []),
        }
        eng.ctl.acquire()
        cancel = WakeEvent()
        errors: list[BaseException] = []

        def enc_worker():
            try:
                eng.encode_images([("/tmp/a.img", "/tmp/a.part")], cancel=cancel)
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=enc_worker, daemon=True) for _ in range(3)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with eng.slot_cv:
                if eng.encode_waiting == 3:
                    break
            time.sleep(0.005)

        try:
            self.assertEqual(eng.encode_waiting, 3)
            self.assertEqual(eng.waiting, 0)
            self.assertEqual(eng.queue_depth(), 0)
            self.assertEqual(svc.slot_stats(), {"total": 4, "active": 2, "queue_depth": 0})
            self.assertEqual(svc.scheduler()["running"], 2)
            self.assertEqual(svc.scheduler()["queued"], 0)
            # Solo mode must NOT be entered while encode waiters exist.
            eng.info = {"slot_cache": 1}
            eng.slot_busy[0] = True
            self.assertFalse(eng._may_go_solo(left=100, times=0, embeddings=None))
            # Two concurrent image encodes without active slots or generation waiters do not force 1-by-1 yielding.
            eng.slot_busy[0] = False
            v = EngineVision({})
            self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
            v.attach(eng)
            self.assertFalse(v._yield_between_images())
        finally:
            cancel.set()
            eng.ctl.release()
            for t in threads:
                t.join(5.0)

        self.assertEqual(len(errors), 3)
        self.assertTrue(all(isinstance(e, ClientGone) for e in errors))
        self.assertEqual((eng.waiting, eng.encode_waiting, eng.wait_lens), (0, 0, []))

    def test_solo_mode_yields_to_encode_waiter(self):
        eng = _bare_batch_engine(batch=2)
        eng.info = {"slot_cache": 1}
        eng.slot_busy = [False, False]
        eng.encode_waiting = 1
        # With encode_waiting > 0, _may_go_solo returns False even when 1 slot is busy and waiting == 0.
        eng.slot_busy[0] = True
        self.assertFalse(eng._may_go_solo(left=64, times=0, embeddings=None))
        eng.encode_waiting = 0
        self.assertTrue(eng._may_go_solo(left=64, times=0, embeddings=None))

    def test_solo_run_stops_when_encode_waiter_arrives(self):
        eng = _bare_batch_engine(batch=2)
        eng.info = {"slot_cache": 1, "slot0_solo": 0}
        sent: list[str] = []

        def fake_send(cmd: str):
            sent.append(cmd)
            if cmd.startswith("PMATCH "):
                eng.lines.put("PMATCH 1 0:0 0:0\n")
            elif cmd.startswith("GEN "):
                eng.lines.put("T 10\n")
                # An ENC waiter arrives while solo run is decoding.
                with eng.slot_cv:
                    eng.encode_waiting = 1
                eng.lines.put("T 11\n")
            elif cmd == "STOP":
                eng.lines.put("DONE 2 stop 1.0\n")
            elif cmd.startswith("BGEN "):
                eng.lines.put("BADM 0 0\n")

        eng._send = fake_send
        eng._hold_prompt = lambda ids, emb: (1, len(ids))
        eng._parse_done = lambda line: setattr(eng, "last", {"finish": "cancel"})

        tokens = [t for t in eng.generate_batched([1, 2, 3], 10, {}, WakeEvent()) if t is not None]
        self.assertIn("STOP", sent)
        self.assertTrue(any(c.startswith("GEN ") for c in sent))
        self.assertTrue(any(c.startswith("BGEN ") and "more=1" not in c for c in sent))
        self.assertEqual(tokens, [10, 11])


class DeepSeek41FastImageCountTests(unittest.TestCase):
    def test_info_facts_parses_vision_plan_string(self):
        facts = info_facts("INFO kv=fp8+fp4 vision_plan=deepseek41:14:3:3136:1024 media_cache=1\n")
        self.assertEqual(facts["vision_plan"], "deepseek41:14:3:3136:1024")
        self.assertEqual(facts["media_cache"], 1)

    def test_parse_vision_plan_validation(self):
        fn = parse_vision_plan("deepseek41:14:3:3136:1024")
        self.assertIsNotNone(fn)
        self.assertEqual(fn(224, 224), 44)
        for bad in (None, "", "other:14:3:3136:1024", "deepseek41:14:3:3136",
                    "deepseek41:0:3:3136:1024", "deepseek41:14:0:3136:1024",
                    "deepseek41:14:3:-1:1024", "deepseek41:14:3:3136:3", "deepseek41:a:b:c:d"):
            self.assertIsNone(parse_vision_plan(bad), f"expected None for {bad!r}")

    def test_plan_image_tokens_matches_cpp_plan_image(self):
        # Reference values verified directly against src/models/deepseek41/vision/plan.cpp:
        # 224x224 -> bw=224, bh=224, gx=16, gy=16, lw=6, lh=6 -> 6*(6+1)+2 = 44
        self.assertEqual(plan_image_tokens(224, 224, 14, 3, 3136, 1024), 44)
        # 10x10 -> min_pixels=3136 upscale to 56x56 -> gx=4, gy=4, lw=2, lh=2 -> 2*3+2 = 8
        self.assertEqual(plan_image_tokens(10, 10, 14, 3, 3136, 1024), 8)
        # 4000x3000 -> downscaled within 1024 tokens
        self.assertEqual(plan_image_tokens(4000, 3000, 14, 3, 3136, 1024), 1001)
        # 1920x1080 -> 968 tokens
        self.assertEqual(plan_image_tokens(1920, 1080, 14, 3, 3136, 1024), 968)
        # Tall/wide images inside the else-branch clamp
        self.assertEqual(plan_image_tokens(100, 10000, 14, 3, 3136, 1024), 958)
        self.assertEqual(plan_image_tokens(10000, 100, 14, 3, 3136, 1024), 722)
        # Extreme portrait hitting max_w < 1.0: bw=42 (lw=1), bh=511*42 (lh=511) -> 511*2+2 = 1024
        self.assertEqual(plan_image_tokens(10, 30000, 14, 3, 3136, 1024), 1024)
        # Extreme landscape hitting max_h < 1.0: bh=42 (lh=1), bw=1021*42 (lw=1021) -> 1*1022+2 = 1024
        self.assertEqual(plan_image_tokens(50000, 10, 14, 3, 3136, 1024), 1024)
        # Degenerate merge <= 0 clamped to 1
        self.assertEqual(plan_image_tokens(128, 96, 14, 0, 3136, 1024),
                         plan_image_tokens(128, 96, 14, 1, 3136, 1024))
        self.assertEqual(plan_image_tokens(128, 96, 14, -5, 3136, 1024),
                         plan_image_tokens(128, 96, 14, 1, 3136, 1024))
        # Degenerate max_tokens < 4 clamped to 4 -> 1x1 merged block = 4 tokens
        for mt in (-10, 0, 1, 2, 3):
            self.assertEqual(plan_image_tokens(1024, 768, 14, 3, 0, mt), 4)
        # Else-branch floor-to-zero edge case (merge=1, max_tokens=6)
        self.assertGreaterEqual(plan_image_tokens(10000, 5100, 14, 1, 0, 6), 4)
        # Non-positive w / h clamped safely
        for w, h in ((0, 0), (-10, -10), (-5, 20), (20, -5)):
            self.assertGreaterEqual(plan_image_tokens(w, h, 14, 3, 3136, 1024), 4)

    @unittest.skipIf(Image is None, "Pillow not installed")
    def test_endpoints_skip_gpu_enc_and_reject_bad_images(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        eng = MockEngine(tok, "ok", max_context=4096)
        eng.info = {"vision_plan": "deepseek41:14:3:3136:1024"}

        v = Vision.__new__(Vision)
        v._init_cache({})
        v.mode = "dynamic"
        v.encode = mock.Mock(side_effect=AssertionError("GPU ENC must not be called when vision_plan is available"))
        svc = Service(eng, tok, tpl, vision=v)

        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        # Text-only baseline with 1 image placeholder replaced by 1 token, then compare with 224x224 (44 tokens)
        img224 = _png_bytes(224, 224)
        img10 = _png_bytes(10, 10)
        oai_body = {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": _data_url(img224)}},
                {"type": "image_url", "image_url": {"url": _data_url(img10)}},
            ]}],
        }
        status, res_oai = _http_post(port, "/v1/chat/completions/input_tokens", oai_body)
        self.assertEqual(status, 200, res_oai)
        v.encode.assert_not_called()

        # Compare against Anthropic /v1/messages/count_tokens with the exact same images
        ant_body = {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(img224).decode("ascii")}},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(img10).decode("ascii")}},
            ]}],
        }
        status, res_ant = _http_post(port, "/v1/messages/count_tokens", ant_body)
        self.assertEqual(status, 200, res_ant)
        v.encode.assert_not_called()

        # Verify exact token expansion matches plan_image_tokens(224, 224)=44 + plan_image_tokens(10, 10)=8
        # Swap a single 10x10 image for 224x224: delta must be 44 - 8 = 36 tokens.
        one_small = {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": _data_url(img10)}},
            ]}],
        }
        one_med = {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": _data_url(img224)}},
            ]}],
        }
        s1, r1 = _http_post(port, "/v1/chat/completions/input_tokens", one_small)
        s2, r2 = _http_post(port, "/v1/chat/completions/input_tokens", one_med)
        self.assertEqual((s1, s2), (200, 200))
        self.assertEqual(r2["input_tokens"] - r1["input_tokens"], 44 - 8)

        # EXIF-rotated JPEG (100x400 with Orientation=6 -> upright 400x100) uses transposed dimensions
        rot_jpeg = _exif_rotated_jpeg(100, 400, orientation=6)
        upright_png = _png_bytes(400, 100)
        s_rot, r_rot = _http_post(port, "/v1/chat/completions/input_tokens", {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _data_url(rot_jpeg, "image/jpeg")}},
            ]}],
        })
        s_up, r_up = _http_post(port, "/v1/chat/completions/input_tokens", {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _data_url(upright_png)}},
            ]}],
        })
        self.assertEqual((s_rot, s_up), (200, 200))
        self.assertEqual(r_rot["input_tokens"], r_up["input_tokens"])

        # Corrupt PNG bytes -> HTTP 400
        corrupt = PNG_MAGIC + b"not-valid-png-chunks"
        s_bad, r_bad = _http_post(port, "/v1/chat/completions/input_tokens", {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _data_url(corrupt)}},
            ]}],
        })
        self.assertEqual(s_bad, 400, r_bad)

        # Oversized PNG (> 64 MP) -> HTTP 400 mentioning megapixels
        huge = _oversized_png_header(9000, 9000)
        s_big, r_big = _http_post(port, "/v1/chat/completions/input_tokens", {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _data_url(huge)}},
            ]}],
        })
        self.assertEqual(s_big, 400, r_big)
        self.assertIn("megapixels", r_big["error"]["message"])
        v.encode.assert_not_called()

    def test_falls_back_to_encode_when_pillow_unavailable(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        eng = MockEngine(tok, "ok", max_context=4096)
        eng.info = {"vision_plan": "deepseek41:14:3:3136:1024"}
        called = []

        class StubVision:
            mode = "cpu"

            def read(self, sources, allowed=None, *, no_cache=False, cancel=None):
                return [b"raw" for _ in sources]

            def encode(self, datas, *, no_cache=False, cancel=None):
                called.append((len(datas), no_cache, cancel))
                return Path("/tmp/nonexistent-fallback.sve"), [17 for _ in datas]

        svc = Service(eng, tok, tpl, vision=StubVision())
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image", "source": _data_url(TINY_PNG)},
        ]}]
        cancel = WakeEvent()
        from serve import service_prompt as sp_mod
        with mock.patch.object(sp_mod, "can_measure_images", return_value=False):
            n = svc.count_input_tokens(msgs, None, {}, cancel=cancel)
        self.assertGreater(n, 17)
        self.assertEqual(called, [(1, True, cancel)])


if __name__ == "__main__":
    unittest.main()
