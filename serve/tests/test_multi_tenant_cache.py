"""Tests for multi-tenant KV cache scope isolation, no_store, TTL expiry, vision cache disable,
/basalt/private/capabilities, /v1/chat/completions/input_tokens, /v1/completions cached_tokens,
and no-scope-in-logs security invariants."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import queue
import struct
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.config import (
    build_parser,
    effective_cache_ttl_seconds,
    effective_disable_vision_cache,
    parse_settings,
)
from serve.engine.mock import MockEngine
from serve.engine.process import (
    CACHE_NO_STORE_KEY,
    CACHE_SCOPE_FIELD,
    CACHE_SCOPE_KEY,
    ProcessEngine,
    hash_cache_scope,
)
from serve.engine.vision import EngineVision, Vision
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer


def _http_json(url: str, method: str = "GET", body: dict | None = None, headers: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw


def _http_sse(url: str, body: dict):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    events = []
    with urllib.request.urlopen(req, timeout=10) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    break
                events.append(json.loads(payload))
    return events


def _make_1x1_png() -> bytes:
    """Minimal valid 1x1 RGB PNG (so Vision.normalize passes it through without Pillow)."""
    import zlib

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


class ScopedPrefixEngine(MockEngine):
    """Stateful mock engine that mirrors C++ scope + no_store + TTL prefix cache semantics."""

    def __init__(self, tok, *, ttl_s: float = 0.0, clock=None):
        super().__init__(tok, ["OK."], max_context=8192)
        self.ttl_s = ttl_s
        self.clock = clock or time.monotonic
        self.entries: list[tuple[str, list[int], float]] = []
        self.seen_sampling: list[dict] = []
        self.generate_calls = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                 pin_session=False):
        self.generate_calls += 1
        sampling = dict(sampling or {})
        self.seen_sampling.append(sampling)
        prompt_ids = list(ids.ids() if isinstance(ids, PromptText) else ids)
        scope = sampling.get(CACHE_SCOPE_KEY) or ""
        no_store = bool(sampling.get(CACHE_NO_STORE_KEY))
        now = self.clock()
        reused = 0
        if not no_store:
            for e_scope, e_ids, e_ts in self.entries:
                if e_scope != scope:
                    continue
                if self.ttl_s > 0 and (now - e_ts) > self.ttl_s:
                    continue
                limit = min(len(prompt_ids) - 1, len(e_ids))
                common = 0
                while common < limit and prompt_ids[common] == e_ids[common]:
                    common += 1
                if common > reused:
                    reused = common
        out_ids = list(self.tok.encode("OK.", parse_special=True))[:max(1, int(max_new))]
        for t in out_ids:
            yield t
        if not no_store:
            self.entries.append((scope, prompt_ids + out_ids, now))
        self.last = {
            "generated": len(out_ids),
            "prompt_tokens": len(prompt_ids),
            "prompt_ms": 1.0,
            "decode_ms": 1.0,
            "finish": "stop",
            "reused": reused,
        }


class FakeEncoderVision(EngineVision):
    """EngineVision with an in-memory fake encoder counting how many times encode_images runs."""

    def __init__(self, *, disable_cache: bool = False, media_cache: bool = False):
        super().__init__({"disable_cache": disable_cache, "media_cache": media_cache})
        self.encode_calls = 0

        class _FakeEng:
            info = {"media_cache": 1}

            def __init__(self, outer):
                self.outer = outer

            def encode_images(self, jobs, register=False):
                self.outer.encode_calls += 1
                out = []
                for idx, (_, part) in enumerate(jobs):
                    Path(part).write_bytes(b"SVE1FAKE" + bytes([idx]))
                    suffix = f" media=h-{self.outer.encode_calls}-{idx}" if register else ""
                    out.append(f"OK 16 4 4 1.0{suffix}")
                return out

        self.attach(_FakeEng(self))


class TestConfigFlags(unittest.TestCase):
    def test_cache_ttl_cli_and_env(self):
        ap = build_parser()
        prev = os.environ.pop("BASALT_PREFIX_CACHE_TTL_SECONDS", None)
        try:
            a, _, file_words, cli_words = parse_settings(ap, ["--cache-ttl-seconds", "180"])
            self.assertEqual(a.cache_ttl_seconds, 180)
            self.assertEqual(effective_cache_ttl_seconds(a, file_words + cli_words), 180)
            self.assertIn("--conversation-cache-ttl-s", cli_words)
            idx = cli_words.index("--conversation-cache-ttl-s")
            self.assertEqual(cli_words[idx + 1], "180")

            os.environ["BASALT_PREFIX_CACHE_TTL_SECONDS"] = "90"
            a2, _, fw2, cw2 = parse_settings(ap, [])
            self.assertIsNone(a2.cache_ttl_seconds)
            self.assertEqual(effective_cache_ttl_seconds(a2, fw2 + cw2), 90)
            self.assertIn("--conversation-cache-ttl-s", fw2)
            self.assertEqual(fw2[fw2.index("--conversation-cache-ttl-s") + 1], "90")

            # CLI --cache-ttl-seconds overrides env
            a3, _, fw3, cw3 = parse_settings(ap, ["--cache-ttl-seconds", "30"])
            self.assertEqual(effective_cache_ttl_seconds(a3, fw3 + cw3), 30)
            self.assertEqual(cw3[cw3.index("--conversation-cache-ttl-s") + 1], "30")

            # CLI --conversation-cache-ttl-s overrides BASALT_PREFIX_CACHE_TTL_SECONDS
            os.environ["BASALT_PREFIX_CACHE_TTL_SECONDS"] = "120"
            a4, _, fw4, cw4 = parse_settings(ap, ["--conversation-cache-ttl-s", "600"])
            self.assertIsNone(a4.cache_ttl_seconds)
            self.assertEqual(effective_cache_ttl_seconds(a4, fw4 + cw4), 600)
            self.assertEqual(effective_cache_ttl_seconds(a4, []), 120)
        finally:
            if prev is not None:
                os.environ["BASALT_PREFIX_CACHE_TTL_SECONDS"] = prev
            else:
                os.environ.pop("BASALT_PREFIX_CACHE_TTL_SECONDS", None)

    def test_disable_vision_cache_cli_and_env(self):
        ap = build_parser()
        prev = os.environ.pop("BASALT_DISABLE_VISION_CACHE", None)
        try:
            a0, _, _, _ = parse_settings(ap, [])
            self.assertFalse(effective_disable_vision_cache(a0))

            a1, _, _, _ = parse_settings(ap, ["--disable-vision-cache"])
            self.assertTrue(effective_disable_vision_cache(a1))

            os.environ["BASALT_DISABLE_VISION_CACHE"] = "1"
            a2, _, _, _ = parse_settings(ap, [])
            self.assertTrue(effective_disable_vision_cache(a2))
        finally:
            if prev is not None:
                os.environ["BASALT_DISABLE_VISION_CACHE"] = prev
            else:
                os.environ.pop("BASALT_DISABLE_VISION_CACHE", None)


class TestProcessEngineScopeAndSlots(unittest.TestCase):
    def test_domain_prefixed_hash_and_sampling_keys(self):
        raw = "tool:secret-tenant-xyz"
        expected = hashlib.sha256(b"aikek-basalt-cache-v1\0" + raw.encode()).hexdigest()[:32]
        unprefixed = hashlib.sha256(raw.encode()).hexdigest()[:32]
        h = hash_cache_scope(raw)
        self.assertEqual(h, expected)
        self.assertNotEqual(h, unprefixed)
        self.assertNotIn(raw, h)

        keys = ProcessEngine.sampling_keys({CACHE_SCOPE_KEY: h, CACHE_NO_STORE_KEY: True})
        self.assertIn(f" scope={h}", keys)
        self.assertIn(" no_store=1", keys)

    def _bare_engine(self, batch: int = 3) -> ProcessEngine:
        eng = object.__new__(ProcessEngine)
        eng.batch = batch
        eng.slot_order = list(range(batch))
        eng.slot_busy = [False] * batch
        eng.slot_held = [0] * batch
        eng.slot_scope = [None] * batch
        eng.slot_used = [0.0] * batch
        eng.slot_epoch = [0] * batch
        eng.slot_cancelled = [False] * batch
        eng.slot_owner = {}
        eng.slot_thread = [None] * batch
        eng.slot_cv = threading.Condition()
        eng.lines = queue.Queue()
        eng.gen = 1
        eng.silence_s = 5.0
        eng.proc = None
        return eng

    def test_meet_forwards_scope_to_pmatch(self):
        eng = self._bare_engine(2)
        sent: list[str] = []
        eng._send = sent.append
        eng.alive = lambda: True

        valid_scope = "a" * 32
        eng.lines.put("PMATCH 7 500:500:turn 0:0\n")
        meet, turns = eng._meet(7, 1, scope=valid_scope)
        self.assertEqual(sent[-1], f"PMATCH 7 scope={valid_scope}")
        self.assertEqual(meet, [500, 0])
        self.assertEqual(turns, {0})

        eng.lines.put("PMATCH 8 0:500 0:0\n")
        meet2, turns2 = eng._meet(8, 1, scope=None)
        self.assertEqual(sent[-1], "PMATCH 8")
        self.assertEqual(meet2, [0, 0])
        self.assertEqual(turns2, set())

    def test_malformed_scope_rejected_by_sampling_keys_and_meet(self):
        eng = self._bare_engine(2)
        sent: list[str] = []
        eng._send = sent.append
        eng.alive = lambda: True

        bad_scopes = [
            "deadbeef\nQUIT",
            "a" * 32 + "\n",
            "a" * 31,
            "a" * 33,
            "A" * 32,
            "g" * 32,
            " " * 32,
            "0123456789abcdef 0123456789abcde",
            "0123456789abcdef\r0123456789abcde",
            12345,
        ]
        for bad in bad_scopes:
            with self.assertRaises(ValueError, msg=f"sampling_keys accepted {bad!r}"):
                ProcessEngine.sampling_keys({CACHE_SCOPE_KEY: bad})
            with self.assertRaises(ValueError, msg=f"_meet accepted {bad!r}"):
                eng._meet(9, 1, scope=bad)
        self.assertEqual(sent, [])

    def test_pick_slot_isolates_scopes_and_no_store(self):
        eng = self._bare_engine(3)
        # Slot 0 holds 500 tokens owned by tenant A with session "sess-1"
        eng.claim_slot(0, "sess-1", scope="scope_a")
        eng._hold(0, 500, scope="scope_a")
        eng.slot_used[0] = 100.0
        eng.slot_used[1] = 10.0
        eng.slot_used[2] = 20.0

        # Same scope + same session reuses slot 0
        self.assertEqual(eng.pick_slot([500, 0, 0], 600, session="sess-1", scope="scope_a"), 0)

        # Different scope (even with same session and matching PMATCH) must NOT reuse slot 0; picks empty slot 1
        self.assertEqual(eng.pick_slot([500, 0, 0], 600, session="sess-1", scope="scope_b"), 1)

        # no_store=True must NOT reuse slot 0 even for same scope/session; picks empty slot 1
        self.assertEqual(eng.pick_slot([500, 0, 0], 600, session="sess-1", scope="scope_a", no_store=True), 1)

        # claim_slot with no_store=True clears slot_scope and slot_owner
        eng.claim_slot(0, "sess-1", scope="scope_a", no_store=True)
        self.assertIsNone(eng.slot_scope[0])
        self.assertNotIn(0, eng.slot_owner)


class TestVisionCacheDisable(unittest.TestCase):
    def test_disable_vision_cache_bypasses_and_cleans_temp_files(self):
        png = _make_1x1_png()
        data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        vis = FakeEncoderVision(disable_cache=True, media_cache=True)
        try:
            self.assertFalse(vis.media_cache)
            for _ in range(2):
                imgs = vis.read([data_url])
                emb_path, counts = vis.encode(imgs)
                self.assertEqual(counts, [16])
                Path(emb_path).unlink(missing_ok=True)
            # Encoded twice (no cross-request reuse), caches remain empty, no leftover files
            self.assertEqual(vis.encode_calls, 2)
            self.assertEqual(vis.cache, {})
            self.assertEqual(vis.raw_keys, {})
            self.assertEqual(vis._verified_blobs, {})
            self.assertEqual(vis._media_handles, {})
            self.assertEqual(list(vis.dir.iterdir()), [])
        finally:
            vis.close()

    def test_sidecar_vision_disable_cache(self):
        png = _make_1x1_png()
        vis = object.__new__(Vision)
        vis.dir = Path(tempfile.mkdtemp(prefix="basalt-vis-test-"))
        vis.lock = threading.Lock()
        vis.cache = {}
        vis.cache_bytes = 0
        vis.disable_cache = True
        vis.media_cache = False
        vis._verified_blobs = {}
        vis._media_handles = {}
        vis.pinned = {}
        vis.videos = {}
        vis.raw_keys = {}
        calls = 0

        def fake_enc(img_path, part_path):
            nonlocal calls
            calls += 1
            Path(part_path).write_bytes(b"SVE1SIDE")
            return "OK 12 3 4 1.0"

        vis._enc = fake_enc
        try:
            for _ in range(2):
                emb, counts = vis.encode([png])
                self.assertEqual(counts, [12])
                Path(emb).unlink(missing_ok=True)
            self.assertEqual(calls, 2)
            self.assertEqual(vis.cache, {})
            self.assertEqual(list(vis.dir.iterdir()), [])
        finally:
            import shutil
            shutil.rmtree(vis.dir, ignore_errors=True)


class TestEndToEndMultiTenantHTTP(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.tok = ByteTokenizer()
        tpl_path = Path(__file__).resolve().parents[1] / "chat_template.jinja"
        self.tpl = ChatTemplate(tpl_path.read_text(encoding="utf-8"))
        self.engine = ScopedPrefixEngine(self.tok, ttl_s=60.0, clock=lambda: self.now)
        self.vision = FakeEncoderVision(disable_cache=False, media_cache=True)
        self.svc = Service(self.engine, self.tok, self.tpl, model_name="test-qwen", vision=self.vision)
        self.svc.cache_ttl_seconds = 60
        self.svc.disable_vision_cache = False
        self.httpd = serve(self.svc, host="127.0.0.1", port=0)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.vision.close()

    def test_capabilities_contract(self):
        self.svc.disable_vision_cache = True
        self.svc.cache_ttl_seconds = 300
        status, body = _http_json(f"{self.base}/basalt/private/capabilities")
        self.assertEqual(status, 200)
        self.assertEqual(body, {
            "cache_policy_version": 1,
            "cache_ttl_seconds": 300,
            "no_store": True,
            "prefix_cache_enabled": True,
            "multimodal_cache_disabled": True,
            "multimodal_cache_scoped": True,
            "max_num_seqs": 1,
            "max_model_len": 8192,
            "model_id": "test-qwen",
        })

        self.svc.disable_vision_cache = False
        self.vision.disable_cache = False
        status2, body2 = _http_json(f"{self.base}/basalt/private/capabilities")
        self.assertEqual(status2, 200)
        self.assertEqual(body2["multimodal_cache_disabled"], False)
        self.assertEqual(body2["multimodal_cache_scoped"], True)

        self.vision.disable_cache = True
        try:
            status3, body3 = _http_json(f"{self.base}/basalt/private/capabilities")
            self.assertEqual(status3, 200)
            self.assertEqual(body3["multimodal_cache_disabled"], True)
            self.assertEqual(body3["multimodal_cache_scoped"], True)
        finally:
            self.vision.disable_cache = False

    def test_scope_isolation_no_store_ttl_and_completions_usage(self):
        shared_prefix = "Shared system context " * 25
        scope_a = "tool:tenant-alpha-secret-9876"
        scope_b = "a" * 64

        # 1. Tenant A warms cache
        s1, r1 = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "turn one"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: scope_a,
        })
        self.assertEqual(s1, 200)
        self.assertEqual(r1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # 2. Tenant A reuses prefix -> cached_tokens > 0
        s2, r2 = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "turn two"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: scope_a,
        })
        self.assertEqual(s2, 200)
        self.assertGreater(r2["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # 3. Tenant B with identical prefix -> cached_tokens == 0
        s3, r3 = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "turn two"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: scope_b,
        })
        self.assertEqual(s3, 200)
        self.assertEqual(r3["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # 4. Tenant A with prompt_cache_retention="none" (no_store=1) -> cached_tokens == 0 and stores nothing
        entries_before = len(self.engine.entries)
        s4, r4 = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "secret no store prompt"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: scope_a,
            "prompt_cache_retention": "none",
        })
        self.assertEqual(s4, 200)
        self.assertEqual(r4["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(len(self.engine.entries), entries_before)

        # 5. TTL expiry invalidates Tenant A's cached prefix
        self.now += 61.0
        s5, r5 = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "after ttl"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: scope_a,
        })
        self.assertEqual(s5, 200)
        self.assertEqual(r5["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # 6. /v1/completions returns prompt_tokens_details.cached_tokens (non-streaming and streaming)
        prompt_text = "Complete this long text " * 20
        sc1, rc1 = _http_json(f"{self.base}/v1/completions", "POST", {
            "model": "test-qwen",
            "prompt": prompt_text + "one",
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: scope_a,
        })
        self.assertEqual(sc1, 200)
        self.assertEqual(rc1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        sc2, rc2 = _http_json(f"{self.base}/v1/completions", "POST", {
            "model": "test-qwen",
            "prompt": prompt_text + "two",
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: scope_a,
        })
        self.assertEqual(sc2, 200)
        self.assertGreater(rc2["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # Streaming /v1/completions also carries prompt_tokens_details.cached_tokens
        events = _http_sse(f"{self.base}/v1/completions", {
            "model": "test-qwen",
            "prompt": prompt_text + "three",
            "max_tokens": 4,
            "stream": True,
            CACHE_SCOPE_FIELD: scope_a,
        })
        usage_events = [e for e in events if "usage" in e]
        self.assertTrue(usage_events)
        self.assertGreater(usage_events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

    def test_input_tokens_endpoint_text_and_multimodal_no_cache_mutation(self):
        # Text count matches /v1/chat/completions prompt_tokens exactly and touches no KV state
        messages = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Count these exact prompt tokens please."},
        ]
        s_cnt, r_cnt = _http_json(f"{self.base}/v1/chat/completions/input_tokens", "POST", {
            "model": "test-qwen",
            "messages": messages,
            CACHE_SCOPE_FIELD: "tool:count-check",
        })
        self.assertEqual(s_cnt, 200)
        self.assertIsInstance(r_cnt["input_tokens"], int)
        self.assertEqual(self.engine.generate_calls, 0)
        self.assertEqual(len(self.engine.entries), 0)

        s_gen, r_gen = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": messages,
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: "tool:count-check",
        })
        self.assertEqual(s_gen, 200)
        self.assertEqual(r_cnt["input_tokens"], r_gen["usage"]["prompt_tokens"])
        # Because input_tokens stored no KV, the subsequent generation must be a cache miss
        self.assertEqual(r_gen["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # Multimodal count expands image tokens identically without populating vision cache
        png_url = "data:image/png;base64," + base64.b64encode(_make_1x1_png()).decode("ascii")
        mm_messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_url}},
                {"type": "text", "text": "Describe the image."},
            ],
        }]
        s_mm, r_mm = _http_json(f"{self.base}/v1/chat/completions/input_tokens", "POST", {
            "model": "test-qwen",
            "messages": mm_messages,
        })
        self.assertEqual(s_mm, 200)
        self.assertEqual(self.vision.cache, {})
        self.assertEqual(self.vision.raw_keys, {})
        self.assertEqual(list(self.vision.dir.iterdir()), [])
        self.assertGreater(r_mm["input_tokens"], 16)

    def test_no_scope_in_logs_monitor_or_errors(self):
        scopes = ["tool:validation-secret-abc123", "f" * 64]
        forms = {f for s in scopes for f in (s, s.removeprefix("tool:"))}
        forbidden = {t for f in forms for t in (f, hashlib.sha256(f.encode()).hexdigest()[:32])}

        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            for sc in scopes:
                st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                    "model": "test-qwen",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 4,
                    CACHE_SCOPE_FIELD: sc,
                })
                self.assertEqual(st, 200)
            # Also trigger a 400 validation error on strata_cache_scope
            st_bad, err_bad = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                "model": "test-qwen",
                "messages": [{"role": "user", "content": "Hello"}],
                CACHE_SCOPE_FIELD: "",
            })
            self.assertEqual(st_bad, 400)

        _, mon = _http_json(f"{self.base}/api/monitor")
        log_lines, _ = self.svc.logs.since(0, 1000)
        haystack = "\n".join([
            buf_out.getvalue(),
            buf_err.getvalue(),
            json.dumps(mon),
            json.dumps(err_bad),
            "\n".join(str(x) for x in log_lines),
        ])
        for trace in forbidden:
            self.assertNotIn(trace, haystack, f"Forbidden scope trace leaked into logs/monitor!")

    def test_private_routes_and_tokenize_contract(self):
        # Private POST routes mirror public routes for the port-8001 adapter transport
        for p in ("/basalt/private/v1/chat/completions", "/basalt/private/v1/chat/completions/input_tokens",
                  "/basalt/private/v1/completions", "/basalt/private/tokenize"):
            st, _ = _http_json(f"{self.base}{p}", "GET")
            self.assertEqual(st, 405, f"GET {p} should return 405")

        st, tok = _http_json(f"{self.base}/basalt/private/tokenize", "POST", {
            "model": "test-qwen",
            "prompt": "Hello private tokenize!",
            "add_special_tokens": False,
        })
        self.assertEqual(st, 200)
        self.assertIsInstance(tok["tokens"], list)
        self.assertEqual(tok["count"], len(tok["tokens"]))
        self.assertGreater(tok["count"], 0)

        st_cnt, cnt = _http_json(f"{self.base}/basalt/private/v1/chat/completions/input_tokens", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": "Hello private count"}],
            CACHE_SCOPE_FIELD: "tool:private-route",
        })
        self.assertEqual(st_cnt, 200)
        self.assertGreater(cnt["input_tokens"], 0)

        st_chat, chat = _http_json(f"{self.base}/basalt/private/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": "Hello private chat"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: "tool:private-route",
        })
        self.assertEqual(st_chat, 200)
        self.assertEqual(chat["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        st_cmp, cmp_body = _http_json(f"{self.base}/basalt/private/v1/completions", "POST", {
            "model": "test-qwen",
            "prompt": "Hello private completion",
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: "tool:private-route",
        })
        self.assertEqual(st_cmp, 200)
        self.assertIn("cached_tokens", cmp_body["usage"]["prompt_tokens_details"])

    def test_client_supplied_internal_cache_keys_stripped(self):
        victim_scope = "tool:victim-tenant"
        victim_hash = hash_cache_scope(victim_scope)
        shared_prefix = "Confidential tenant prefix " * 20

        # Victim warms the cache under its real scope
        st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "v1"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: victim_scope,
        })
        self.assertEqual(st, 200)

        # Attacker 1 attempts to spoof victim's scope hash and inject protocol tokens via _basalt_cache_scope
        # and _basalt_cache_no_store (top-level and inside extra_body). Both must be stripped -> cache miss
        # against victim, and neither internal key appears in engine sampling.
        st_a1, body_a1 = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "a1"}],
            "max_tokens": 4,
            CACHE_SCOPE_KEY: "deadbeef\nQUIT",
            CACHE_NO_STORE_KEY: True,
            "extra_body": {CACHE_SCOPE_KEY: victim_hash, CACHE_NO_STORE_KEY: True},
        })
        self.assertEqual(st_a1, 200)
        self.assertEqual(body_a1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        seen_a1 = self.engine.seen_sampling[-1]
        self.assertNotIn(CACHE_SCOPE_KEY, seen_a1)
        self.assertNotIn(CACHE_NO_STORE_KEY, seen_a1)

        # Attacker 2 sends its own strata_cache_scope while also trying to spoof victim_hash via _basalt_cache_scope
        attacker_scope = "tool:attacker-tenant"
        st_a2, body_a2 = _http_json(f"{self.base}/v1/chat/completions", "POST", {
            "model": "test-qwen",
            "messages": [{"role": "user", "content": shared_prefix + "a2"}],
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: attacker_scope,
            CACHE_SCOPE_KEY: victim_hash,
        })
        self.assertEqual(st_a2, 200)
        self.assertEqual(body_a2["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        seen_a2 = self.engine.seen_sampling[-1]
        self.assertEqual(seen_a2.get(CACHE_SCOPE_KEY), hash_cache_scope(attacker_scope))
        self.assertNotIn(CACHE_NO_STORE_KEY, seen_a2)

        # Raw /v1/completions route: victim warms raw prefix, attacker attempts injection & scope spoofing
        raw_prefix = "Raw confidential completion prefix " * 20
        st_vr, _ = _http_json(f"{self.base}/v1/completions", "POST", {
            "model": "test-qwen",
            "prompt": raw_prefix + "v1",
            "max_tokens": 4,
            CACHE_SCOPE_FIELD: victim_scope,
        })
        self.assertEqual(st_vr, 200)
        st_raw, body_raw = _http_json(f"{self.base}/v1/completions", "POST", {
            "model": "test-qwen",
            "prompt": raw_prefix + "raw",
            "max_tokens": 4,
            CACHE_SCOPE_KEY: "deadbeef\nQUIT",
            CACHE_NO_STORE_KEY: True,
            "extra_body": {CACHE_SCOPE_KEY: victim_hash, CACHE_NO_STORE_KEY: True},
        })
        self.assertEqual(st_raw, 200)
        self.assertEqual(body_raw["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        seen_raw = self.engine.seen_sampling[-1]
        self.assertNotIn(CACHE_SCOPE_KEY, seen_raw)
        self.assertNotIn(CACHE_NO_STORE_KEY, seen_raw)

    def test_no_store_bypasses_vision_cache(self):
        png_url = "data:image/png;base64," + base64.b64encode(_make_1x1_png()).decode("ascii")
        mm_messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_url}},
                {"type": "text", "text": "Describe this sensitive image."},
            ],
        }]
        observed_no_cache: list[bool] = []
        orig_encode_media = self.svc._encode_media

        def spy_encode_media(*args, no_cache: bool = False, **kwargs):
            observed_no_cache.append(no_cache)
            return orig_encode_media(*args, no_cache=no_cache, **kwargs)

        self.svc._encode_media = spy_encode_media
        try:
            self.assertFalse(self.svc.disable_vision_cache)
            st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                "model": "test-qwen",
                "messages": mm_messages,
                "max_tokens": 4,
                "prompt_cache_retention": "none",
            })
            self.assertEqual(st, 200)
            self.assertEqual(observed_no_cache, [True])
            self.assertEqual(self.vision.cache, {})
            self.assertEqual(self.vision.raw_keys, {})
            self.assertEqual(self.vision._verified_blobs, {})
            self.assertEqual(self.vision._media_handles, {})
            self.assertEqual(list(self.vision.dir.iterdir()), [])
        finally:
            self.svc._encode_media = orig_encode_media


if __name__ == "__main__":
    unittest.main()
