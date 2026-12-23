"""Tests for tenant-scoped vision caching (sidecar Vision & in-engine EngineVision):
strict scope isolation across disk cache, raw_keys normalization fast-path, _verified_blobs,
ENCM media_cache handles, video cache, TTL expiry, byte-budget eviction, bypass/no_store,
error cleanup, and zero scope leakage into filenames or logs."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import shutil
import struct
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from unittest import mock

from serve.engine import vision as vision_mod
from serve.engine.mock import MockEngine
from serve.engine.process import CACHE_SCOPE_FIELD, hash_cache_scope
from serve.engine.vision import EngineVision, MediaManifest, Vision, vision_cache_key
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


def _make_png(rgb: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """Minimal valid 1x1 RGB PNG (passthrough without Pillow)."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, *rgb]))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _http_json(url: str, method: str = "POST", body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw


class _CountingEngine:
    """Fake in-engine vision backend recording every ENC/ENCM/ENCV call and input bytes."""

    info = {"media_cache": 1}
    video = "on test"

    def __init__(self, *, fail_on: bytes | None = None):
        self._lock = threading.Lock()
        self.image_calls = 0
        self.video_calls = 0
        self.seen_bytes: list[bytes] = []
        self.handles: list[str] = []
        self.fail_on = fail_on

    def encode_images(self, jobs, *, register=False):
        with self._lock:
            out = []
            for img, part in jobs:
                raw = Path(img).read_bytes()
                if self.fail_on is not None and raw == self.fail_on:
                    raise ValueError("the image could not be read: bad image")
                self.image_calls += 1
                self.seen_bytes.append(raw)
                Path(part).write_bytes(f"SVE1-IMG-{self.image_calls:04d}".encode("ascii"))
                if register:
                    h = f"epoch:{self.image_calls}"
                    self.handles.append(h)
                    out.append(f"OK 16 4 4 1.0 media={h}")
                else:
                    out.append("OK 16 4 4 1.0")
            return out

    def encode_video(self, video, out, words=""):
        with self._lock:
            self.video_calls += 1
            Path(out).write_bytes(f"SVE1-VID-{self.video_calls:04d}".encode("ascii"))
            return "OK 2 2 2 5 0.5,1.5"


def _make_sidecar(*, disable_cache: bool = False, cache_ttl_seconds: float = 0.0, clock=None):
    v = Vision.__new__(Vision)
    v._init_workdir("basalt-vision")
    v._init_cache({"disable_cache": disable_cache, "cache_ttl_seconds": cache_ttl_seconds})
    if clock is not None:
        v._clock = clock
    v.video = "on test"
    counts = {"images": 0, "videos": 0}
    seen_bytes: list[bytes] = []

    def fake_enc(img, part):
        raw = Path(img).read_bytes()
        counts["images"] += 1
        seen_bytes.append(raw)
        Path(part).write_bytes(f"SVE1-SIDE-{counts['images']:04d}".encode("ascii"))
        return "OK 16 4 4 1.0"

    def fake_encv(vid, part, words):
        counts["videos"] += 1
        Path(part).write_bytes(f"SVE1-SVID-{counts['videos']:04d}".encode("ascii"))
        return "OK 2 2 2 5 0.5,1.5"

    v._enc = fake_enc
    v._encv = fake_encv
    return v, counts, seen_bytes


def _make_dynamic(*, disable_cache: bool = False, media_cache: bool = True,
                  cache_ttl_seconds: float = 0.0, clock=None, fail_on: bytes | None = None):
    v = EngineVision({"disable_cache": disable_cache, "media_cache": media_cache,
                      "cache_ttl_seconds": cache_ttl_seconds})
    if clock is not None:
        v._clock = clock
    eng = _CountingEngine(fail_on=fail_on)
    v.attach(eng)
    return v, eng


class TestVisionCacheKeyDomainSeparation(unittest.TestCase):
    def test_key_isolation_and_no_scope_leakage(self):
        img = _make_png((10, 20, 30))
        scope_a = hash_cache_scope("tool:tenant-alpha")
        scope_b = hash_cache_scope("tool:tenant-beta")

        k_none = vision_cache_key(img, None)
        k_a = vision_cache_key(img, scope_a)
        k_b = vision_cache_key(img, scope_b)

        self.assertEqual(k_none, hashlib.sha256(img).hexdigest()[:32])
        self.assertEqual(len({k_none, k_a, k_b}), 3)
        self.assertFalse(k_none.startswith("s-"))
        self.assertTrue(k_a.startswith("s-") and len(k_a) == 34)
        self.assertTrue(k_b.startswith("s-") and len(k_b) == 34)
        self.assertNotIn(scope_a, k_a)
        self.assertNotIn(scope_b, k_b)
        self.assertNotIn("tenant-alpha", k_a)

        # Even attacker-crafted unscoped bytes matching the internal preimage cannot alias a scoped key.
        crafted = b"basalt-vision-scope-v1\0" + f"{len(scope_a)}:".encode() + scope_a.encode() + b"\0i:\0" + img
        self.assertNotEqual(vision_cache_key(crafted, None), k_a)

        # Video vs image under the same scope are strictly separated even with empty video_words.
        kv_empty = vision_cache_key(img, scope_a, video_words="")
        kv_fps = vision_cache_key(img, scope_a, video_words="fps=2")
        self.assertEqual(len({k_a, kv_empty, kv_fps}), 3)

        # Unscoped video vs unscoped image are also strictly separated even for crafted image bytes.
        kv_unscoped = vision_cache_key(b"clip", None, video_words="fps=2")
        self.assertTrue(kv_unscoped.startswith("v-"))
        self.assertNotEqual(vision_cache_key(b"clip\0fps=2", None), kv_unscoped)

        # Invalid scopes are rejected.
        for bad in ("", 123, []):
            with self.assertRaises(ValueError):
                vision_cache_key(img, bad)

    def test_vision_engine_can_be_imported_directly_without_circular_import(self):
        proc = subprocess.run(
            [sys.executable, "-B", "-c", "import serve.engine.vision_engine as ve; assert ve.EngineVision"],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class TestScopedVisionCachePaths(unittest.TestCase):
    def test_sidecar_and_dynamic_scope_isolation_and_same_tenant_hit(self):
        img = _make_png((1, 2, 3))
        scope_a = hash_cache_scope("tenant-a")
        scope_b = hash_cache_scope("tenant-b")

        for mode in ("sidecar", "dynamic"):
            with self.subTest(mode=mode):
                if mode == "sidecar":
                    v, counts, _ = _make_sidecar()
                    get_calls = lambda: counts["images"]
                else:
                    v, eng = _make_dynamic(media_cache=True)
                    get_calls = lambda: eng.image_calls
                try:
                    # Tenant A miss -> encode #1
                    p1, c1 = v.encode([img], cache_scope=scope_a)
                    self.assertEqual(c1, [16])
                    self.assertEqual(get_calls(), 1)
                    Path(p1).unlink(missing_ok=True)

                    # Tenant A repeat -> cache HIT (0 new encodes)
                    p2, c2 = v.encode([img], cache_scope=scope_a)
                    self.assertEqual(c2, [16])
                    self.assertEqual(get_calls(), 1)
                    Path(p2).unlink(missing_ok=True)

                    # Tenant B same image -> cache MISS (encode #2)
                    p3, c3 = v.encode([img], cache_scope=scope_b)
                    self.assertEqual(c3, [16])
                    self.assertEqual(get_calls(), 2)
                    Path(p3).unlink(missing_ok=True)

                    # Tenant B repeat -> cache HIT (still 2 encodes)
                    p4, c4 = v.encode([img], cache_scope=scope_b)
                    self.assertEqual(c4, [16])
                    self.assertEqual(get_calls(), 2)
                    Path(p4).unlink(missing_ok=True)

                    # Unscoped same image -> cache MISS (encode #3)
                    p5, c5 = v.encode([img], cache_scope=None)
                    self.assertEqual(c5, [16])
                    self.assertEqual(get_calls(), 3)
                    Path(p5).unlink(missing_ok=True)

                    # Separate disk files; no scope material in any filename
                    sve_names = sorted(p.name for p in v.dir.glob("*.sve"))
                    self.assertEqual(len(sve_names), 3)
                    for name in sve_names:
                        self.assertNotIn(scope_a, name)
                        self.assertNotIn(scope_b, name)
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_engine_media_cache_handles_isolated_per_scope(self):
        img = _make_png((4, 5, 6))
        scope_a = hash_cache_scope("tenant-a")
        scope_b = hash_cache_scope("tenant-b")
        v, eng = _make_dynamic(media_cache=True)
        try:
            m_a1, _ = v.encode([img], cache_scope=scope_a)
            self.assertIsInstance(m_a1, MediaManifest)
            self.assertEqual(Path(m_a1).read_bytes(), b"SVM1\nepoch:1\n")

            # Tenant A repeat reuses epoch:1 without re-encoding
            m_a2, _ = v.encode([img], cache_scope=scope_a)
            self.assertIsInstance(m_a2, MediaManifest)
            self.assertEqual(Path(m_a2).read_bytes(), b"SVM1\nepoch:1\n")
            self.assertEqual(eng.image_calls, 1)

            # Tenant B gets its own ENCM handle epoch:2
            m_b1, _ = v.encode([img], cache_scope=scope_b)
            self.assertIsInstance(m_b1, MediaManifest)
            self.assertEqual(Path(m_b1).read_bytes(), b"SVM1\nepoch:2\n")
            self.assertEqual(eng.image_calls, 2)

            # Invalidating Tenant B's manifest drops only epoch:2; Tenant A still uses epoch:1
            fallback_b = m_b1.legacy_path()
            self.assertEqual(fallback_b.read_bytes(), b"SVE1-IMG-0002")
            m_a3, _ = v.encode([img], cache_scope=scope_a)
            self.assertIsInstance(m_a3, MediaManifest)
            self.assertEqual(Path(m_a3).read_bytes(), b"SVM1\nepoch:1\n")
            self.assertEqual(eng.image_calls, 2)

            # Tenant B next turn falls back to verified bytes (since epoch:2 was invalidated) without touching A
            p_b2, _ = v.encode([img], cache_scope=scope_b)
            self.assertIsInstance(p_b2, Path)
            self.assertEqual(p_b2.read_bytes(), b"SVE1-IMG-0002")
            self.assertEqual(eng.image_calls, 2)

            for p in (m_a1, m_a2, m_b1, m_a3, p_b2):
                Path(p).unlink(missing_ok=True)
        finally:
            v.close()

    def test_raw_keys_normalization_fast_path_isolated_and_safe_on_tamper(self):
        scope_a = hash_cache_scope("tenant-a")
        scope_b = hash_cache_scope("tenant-b")

        for mode in ("sidecar", "dynamic"):
            with self.subTest(mode=mode):
                if mode == "sidecar":
                    v, counts, seen_bytes = _make_sidecar()
                    get_calls = lambda: counts["images"]
                else:
                    v, eng = _make_dynamic(media_cache=False)
                    seen_bytes = eng.seen_bytes
                    get_calls = lambda: eng.image_calls
                norm_calls = []

                def fake_norm(raw):
                    norm_calls.append(raw)
                    return b"norm:" + raw

                v.normalize = fake_norm
                try:
                    with mock.patch.object(vision_mod, "load_image", side_effect=lambda src, allowed: src.encode()):
                        # Tenant A turn 1: normalizes + encodes
                        imgs_a1 = v.read(["webp-photo"], allowed=True, cache_scope=scope_a)
                        self.assertEqual(imgs_a1, [b"norm:webp-photo"])
                        self.assertEqual(len(norm_calls), 1)
                        p, _ = v.encode(imgs_a1, cache_scope=scope_a)
                        Path(p).unlink(missing_ok=True)
                        self.assertEqual(get_calls(), 1)

                        # Tenant A turn 2: skips normalize AND skips encode
                        imgs_a2 = v.read(["webp-photo"], allowed=True, cache_scope=scope_a)
                        self.assertEqual(imgs_a2, [b"webp-photo"])
                        self.assertEqual(len(norm_calls), 1)
                        p, _ = v.encode(imgs_a2, cache_scope=scope_a)
                        Path(p).unlink(missing_ok=True)
                        self.assertEqual(get_calls(), 1)

                        # Tenant B same raw bytes: MUST NOT hit Tenant A's raw_keys (no timing shortcut!)
                        imgs_b1 = v.read(["webp-photo"], allowed=True, cache_scope=scope_b)
                        self.assertEqual(imgs_b1, [b"norm:webp-photo"])
                        self.assertEqual(len(norm_calls), 2)
                        p, _ = v.encode(imgs_b1, cache_scope=scope_b)
                        Path(p).unlink(missing_ok=True)
                        self.assertEqual(get_calls(), 2)

                        # Tamper Tenant A's disk .sve: raw fast-path must re-normalize before re-encoding!
                        k_a = vision_cache_key(b"norm:webp-photo", scope_a)
                        (v.dir / f"{k_a}.sve").write_bytes(b"corrupted")
                        imgs_a3 = v.read(["webp-photo", "webp-photo"], allowed=True, cache_scope=scope_a)
                        p, _ = v.encode(imgs_a3, cache_scope=scope_a)
                        Path(p).unlink(missing_ok=True)
                        self.assertEqual(get_calls(), 3)
                        self.assertEqual(seen_bytes[-1], b"norm:webp-photo")
                        self.assertTrue(all(b == b"norm:webp-photo" for b in seen_bytes))
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_raw_fast_path_re_normalizes_after_ttl_expiry_or_eviction_between_read_and_encode(self):
        scope_a = hash_cache_scope("tenant-a")
        scope_b = hash_cache_scope("tenant-b")
        now = [1000.0]

        for mode in ("sidecar", "dynamic"):
            with self.subTest(mode=mode):
                now[0] = 1000.0
                if mode == "sidecar":
                    v, counts, seen_bytes = _make_sidecar(cache_ttl_seconds=60.0, clock=lambda: now[0])
                    get_calls = lambda: counts["images"]
                else:
                    v, eng = _make_dynamic(media_cache=False, cache_ttl_seconds=60.0, clock=lambda: now[0])
                    seen_bytes = eng.seen_bytes
                    get_calls = lambda: eng.image_calls
                v.normalize = lambda raw: b"norm:" + raw
                try:
                    with mock.patch.object(vision_mod, "load_image", side_effect=lambda src, allowed: src.encode()):
                        # Warm Tenant A's cache
                        imgs1 = v.read(["raw-webp"], allowed=True, cache_scope=scope_a)
                        p, _ = v.encode(imgs1, cache_scope=scope_a)
                        Path(p).unlink(missing_ok=True)
                        self.assertEqual(get_calls(), 1)

                        # Turn 2: read() hits raw_keys at t=1059 (returns _RawImageBytes), then TTL expires before encode()!
                        now[0] = 1059.0
                        imgs2 = v.read(["raw-webp"], allowed=True, cache_scope=scope_a)
                        now[0] = 1062.0
                        p, _ = v.encode(imgs2, cache_scope=scope_a)
                        Path(p).unlink(missing_ok=True)
                        self.assertEqual(get_calls(), 2)
                        self.assertEqual(seen_bytes[-1], b"norm:raw-webp")

                        # Turn 3: read() hits raw_keys, then Tenant B evicts Tenant A's entry before encode()!
                        imgs3 = v.read(["raw-webp"], allowed=True, cache_scope=scope_a)
                        entry_size = len(b"SVE1-IMG-0001")
                        with mock.patch.object(vision_mod, "VISION_CACHE_BYTES", entry_size):
                            pb, _ = v.encode([_make_png((5, 5, 5))], cache_scope=scope_b)
                            Path(pb).unlink(missing_ok=True)
                        p, _ = v.encode(imgs3, cache_scope=scope_a)
                        Path(p).unlink(missing_ok=True)
                        self.assertEqual(seen_bytes[-1], b"norm:raw-webp")
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_concurrent_multi_tenant_encodes_never_cross_share_handles_or_blobs(self):
        img = _make_png((50, 60, 70))
        scopes = [hash_cache_scope(f"concurrent-tenant-{i}") for i in range(6)]
        v, eng = _make_dynamic(media_cache=True)
        barrier = threading.Barrier(len(scopes))
        handles_by_scope: dict[str, set[str]] = {s: set() for s in scopes}
        errors: list[BaseException] = []

        def worker(sc: str):
            try:
                barrier.wait(timeout=5)
                for _ in range(3):
                    p, counts = v.encode([img], cache_scope=sc)
                    self.assertEqual(counts, [16])
                    self.assertIsInstance(p, MediaManifest)
                    lines = Path(p).read_text(encoding="ascii").splitlines()
                    self.assertEqual(lines[0], "SVM1")
                    handles_by_scope[sc].add(lines[1])
                    Path(p).unlink(missing_ok=True)
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(sc,)) for sc in scopes]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)
            self.assertEqual(errors, [])
            # Each tenant got a single consistent handle, and all 6 tenants have strictly distinct handles.
            all_handles = []
            for sc in scopes:
                self.assertEqual(len(handles_by_scope[sc]), 1, f"scope {sc} had unstable handles")
                all_handles.extend(handles_by_scope[sc])
            self.assertEqual(len(set(all_handles)), len(scopes))
            self.assertEqual(eng.image_calls, len(scopes))
            self.assertEqual(v.pinned, {})
        finally:
            v.close()

    def test_video_cache_scoped_and_opts_separated(self):
        scope_a = hash_cache_scope("tenant-a")
        scope_b = hash_cache_scope("tenant-b")
        for mode in ("sidecar", "dynamic"):
            with self.subTest(mode=mode):
                if mode == "sidecar":
                    v, counts, _ = _make_sidecar()
                    get_vcalls = lambda: counts["videos"]
                else:
                    v, eng = _make_dynamic(media_cache=True)
                    get_vcalls = lambda: eng.video_calls
                try:
                    p1, r1 = v.encode_media([("video", b"clip-bytes", {"fps": 2})], cache_scope=scope_a)
                    self.assertEqual(get_vcalls(), 1)
                    Path(p1).unlink(missing_ok=True)

                    # Same tenant + same opts -> HIT
                    p2, r2 = v.encode_media([("video", b"clip-bytes", {"fps": 2})], cache_scope=scope_a)
                    self.assertEqual(get_vcalls(), 1)
                    self.assertEqual(r1, r2)
                    Path(p2).unlink(missing_ok=True)

                    # Different tenant + same video & opts -> MISS
                    p3, _ = v.encode_media([("video", b"clip-bytes", {"fps": 2})], cache_scope=scope_b)
                    self.assertEqual(get_vcalls(), 2)
                    Path(p3).unlink(missing_ok=True)

                    # Same tenant + different opts -> MISS
                    p4, _ = v.encode_media([("video", b"clip-bytes", {"fps": 4})], cache_scope=scope_a)
                    self.assertEqual(get_vcalls(), 3)
                    Path(p4).unlink(missing_ok=True)
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_ttl_expiry_and_pruning_across_scopes(self):
        now = [1000.0]
        scope_a = hash_cache_scope("tenant-a")
        scope_b = hash_cache_scope("tenant-b")
        img = _make_png((7, 8, 9))

        for mode in ("sidecar", "dynamic"):
            with self.subTest(mode=mode):
                now[0] = 1000.0
                if mode == "sidecar":
                    v, counts, _ = _make_sidecar(cache_ttl_seconds=60.0, clock=lambda: now[0])
                    get_calls = lambda: counts["images"]
                else:
                    v, eng = _make_dynamic(media_cache=True, cache_ttl_seconds=60.0, clock=lambda: now[0])
                    get_calls = lambda: eng.image_calls
                try:
                    # Warm at t=1000
                    p, _ = v.encode([img], cache_scope=scope_a)
                    Path(p).unlink(missing_ok=True)
                    self.assertEqual(get_calls(), 1)

                    # t=1040 (within 60s): HIT, sliding TTL refreshes timestamp to 1040
                    now[0] = 1040.0
                    p, _ = v.encode([img], cache_scope=scope_a)
                    Path(p).unlink(missing_ok=True)
                    self.assertEqual(get_calls(), 1)

                    # t=1080 (40s after refresh, 80s after initial): still HIT because of sliding TTL
                    now[0] = 1080.0
                    p, _ = v.encode([img], cache_scope=scope_a)
                    Path(p).unlink(missing_ok=True)
                    self.assertEqual(get_calls(), 1)

                    # t=1141 (61s after last hit): expired! Another tenant's request prunes Tenant A's stale entry.
                    now[0] = 1141.0
                    k_a = vision_cache_key(img, scope_a)
                    p, _ = v.encode([_make_png((9, 9, 9))], cache_scope=scope_b)
                    Path(p).unlink(missing_ok=True)
                    self.assertNotIn(k_a, v.cache)
                    self.assertNotIn(k_a, v._verified_blobs)
                    self.assertNotIn(k_a, v._media_handles)
                    self.assertNotIn(k_a, v._cache_ts)
                    self.assertNotIn(k_a, v._key_scopes)
                    self.assertFalse((v.dir / f"{k_a}.sve").exists())

                    # Tenant A returns -> MISS, re-encodes fresh
                    p, _ = v.encode([img], cache_scope=scope_a)
                    Path(p).unlink(missing_ok=True)
                    self.assertEqual(get_calls(), 3)
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_no_cache_bypass_does_not_read_or_pollute_scoped_cache(self):
        img = _make_png((11, 22, 33))
        scope_a = hash_cache_scope("tenant-a")
        v, eng = _make_dynamic(media_cache=True)
        try:
            # Warm cache for Tenant A
            p1, _ = v.encode([img], cache_scope=scope_a)
            Path(p1).unlink(missing_ok=True)
            self.assertEqual(eng.image_calls, 1)
            self.assertEqual(len(v.cache), 1)

            # Same tenant with no_cache=True -> MUST miss and encode fresh, leaving cache untouched & no stray files
            p2, _ = v.encode([img], cache_scope=scope_a, no_cache=True)
            self.assertIsInstance(p2, Path)
            self.assertEqual(eng.image_calls, 2)
            Path(p2).unlink(missing_ok=True)
            self.assertEqual(len(v.cache), 1)
            self.assertEqual(len(list(v.dir.glob("*.img"))), 0)
            self.assertEqual(len(list(v.dir.glob("*.part"))), 0)

            # Original cached entry for Tenant A still hits
            p3, _ = v.encode([img], cache_scope=scope_a)
            Path(p3).unlink(missing_ok=True)
            self.assertEqual(eng.image_calls, 2)
        finally:
            v.close()

    def test_scoped_eviction_keeps_disk_ram_and_metadata_bounded(self):
        v, _ = _make_dynamic(media_cache=True)
        try:
            entry_size = len(b"SVE1-IMG-0001")
            with mock.patch.object(vision_mod, "VISION_CACHE_BYTES", 4 * entry_size):
                for t in range(5):
                    sc = hash_cache_scope(f"tenant-{t}")
                    for j in range(3):
                        p, _ = v.encode([_make_png((t, j, 0))], cache_scope=sc)
                        Path(p).unlink(missing_ok=True)
                self.assertLessEqual(len(v.cache), 4)
                self.assertLessEqual(v.cache_bytes, 4 * entry_size)
                self.assertEqual(set(v._verified_blobs), set(v.cache))
                self.assertEqual(set(v._cache_ts), set(v.cache))
                self.assertEqual(set(v._key_scopes), set(v.cache))
                self.assertTrue(set(v._media_handles).issubset(set(v.cache)))
                self.assertLessEqual(len([p for p in v.dir.glob("*.sve") if not p.name.startswith("req-")]), 4)
        finally:
            v.close()

    def test_error_path_cleans_up_temp_files_and_pins(self):
        bad_img = _make_png((99, 0, 0))
        good_img = _make_png((0, 99, 0))
        scope_a = hash_cache_scope("tenant-a")
        scope_b = hash_cache_scope("tenant-b")
        v, eng = _make_dynamic(media_cache=True, fail_on=bad_img)
        try:
            with self.assertRaisesRegex(ValueError, "bad image"):
                v.encode([bad_img], cache_scope=scope_a)
            self.assertEqual(v.pinned, {})
            self.assertEqual(v.cache, {})
            self.assertEqual(list(v.dir.iterdir()), [])

            # Tenant B still works cleanly
            p, _ = v.encode([good_img], cache_scope=scope_b)
            Path(p).unlink(missing_ok=True)
            self.assertEqual(eng.image_calls, 1)
        finally:
            v.close()


class TestScopedVisionHTTPEndToEnd(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.tok = ByteTokenizer()
        tpl_path = Path(__file__).resolve().parents[1] / "chat_template.jinja"
        self.tpl = ChatTemplate(tpl_path.read_text(encoding="utf-8"))
        self.engine = MockEngine(self.tok, ["OK."], max_context=16384)
        self.vision, self.vis_eng = _make_dynamic(media_cache=True, clock=lambda: self.now)
        self.svc = Service(self.engine, self.tok, self.tpl, model_name="test-vl", vision=self.vision)
        self.svc.cache_ttl_seconds = 60
        self.svc.disable_vision_cache = False
        self.httpd = serve(self.svc, host="127.0.0.1", port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.vision.close()

    def test_capabilities_advertises_scoped_multimodal_cache(self):
        status, body = _http_json(f"{self.base}/basalt/private/capabilities", "GET")
        self.assertEqual(status, 200)
        self.assertIs(body["multimodal_cache_scoped"], True)
        self.assertIs(body["multimodal_cache_disabled"], False)

        self.svc.disable_vision_cache = True
        try:
            status2, body2 = _http_json(f"{self.base}/basalt/private/capabilities", "GET")
            self.assertEqual(status2, 200)
            self.assertIs(body2["multimodal_cache_scoped"], True)
            self.assertIs(body2["multimodal_cache_disabled"], True)
        finally:
            self.svc.disable_vision_cache = False

    def test_multi_image_chat_responses_anthropic_count_tokens_and_no_scope_leak(self):
        imgs = [_make_png((i * 40, 10, 20)) for i in range(5)]
        urls = [_data_url(p) for p in imgs]
        scope_a = "tool:secret-vision-tenant-alpha"
        scope_b = "tool:secret-vision-tenant-beta"
        hashed_a, hashed_b = hash_cache_scope(scope_a), hash_cache_scope(scope_b)

        def openai_mm_messages(turn: str):
            return [{
                "role": "user",
                "content": [*({"type": "image_url", "image_url": {"url": u}} for u in urls),
                            {"type": "text", "text": turn}],
            }]

        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            # 1. Tenant A turn 1: encodes all 5 images
            st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                "model": "test-vl", "messages": openai_mm_messages("turn 1"), "max_tokens": 4,
                CACHE_SCOPE_FIELD: scope_a,
            })
            self.assertEqual(st, 200)
            self.assertEqual(self.vis_eng.image_calls, 5)

            # 2. Tenant A turn 2 (repeat images + new prompt text): 0 new encodes!
            st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                "model": "test-vl", "messages": openai_mm_messages("turn 2"), "max_tokens": 4,
                CACHE_SCOPE_FIELD: scope_a,
            })
            self.assertEqual(st, 200)
            self.assertEqual(self.vis_eng.image_calls, 5)

            # 3. Tenant B sends the exact same 5 images: MUST encode all 5 fresh (zero cross-tenant sharing)
            st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                "model": "test-vl", "messages": openai_mm_messages("turn 1"), "max_tokens": 4,
                CACHE_SCOPE_FIELD: scope_b,
            })
            self.assertEqual(st, 200)
            self.assertEqual(self.vis_eng.image_calls, 10)

            # 4. Tenant A via /v1/responses hits Tenant A's cached images (0 new encodes)
            st, _ = _http_json(f"{self.base}/v1/responses", "POST", {
                "model": "test-vl",
                "input": [{
                    "role": "user",
                    "content": [*({"type": "input_image", "image_url": u} for u in urls),
                                {"type": "input_text", "text": "responses turn"}],
                }],
                "max_output_tokens": 4,
                CACHE_SCOPE_FIELD: scope_a,
            })
            self.assertEqual(st, 200)
            self.assertEqual(self.vis_eng.image_calls, 10)

            # 5. Tenant A via /v1/messages (Anthropic) hits Tenant A's cached images (0 new encodes)
            st, _ = _http_json(f"{self.base}/v1/messages", "POST", {
                "model": "test-vl",
                "max_tokens": 4,
                "messages": [{
                    "role": "user",
                    "content": [
                        *({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                       "data": base64.b64encode(p).decode("ascii")}} for p in imgs),
                        {"type": "text", "text": "anthropic turn"},
                    ],
                }],
                CACHE_SCOPE_FIELD: scope_a,
            })
            self.assertEqual(st, 200)
            self.assertEqual(self.vis_eng.image_calls, 10)

            # 6. Tenant A with prompt_cache_retention="none" bypasses cache (encodes all 5 fresh)
            st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                "model": "test-vl", "messages": openai_mm_messages("no store"), "max_tokens": 4,
                CACHE_SCOPE_FIELD: scope_a, "prompt_cache_retention": "none",
            })
            self.assertEqual(st, 200)
            self.assertEqual(self.vis_eng.image_calls, 15)

            # 7. /v1/chat/completions/input_tokens and /v1/messages/count_tokens bypass cache completely
            fresh_img = _make_png((200, 200, 200))
            st, body = _http_json(f"{self.base}/v1/chat/completions/input_tokens", "POST", {
                "model": "test-vl",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": _data_url(fresh_img)}},
                    {"type": "text", "text": "count"},
                ]}],
                CACHE_SCOPE_FIELD: scope_a,
            })
            self.assertEqual(st, 200)
            self.assertGreater(body["input_tokens"], 16)
            self.assertNotIn(vision_cache_key(fresh_img, hashed_a), self.vision.cache)

            st, body = _http_json(f"{self.base}/v1/messages/count_tokens", "POST", {
                "model": "test-vl",
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.b64encode(fresh_img).decode("ascii")}},
                    {"type": "text", "text": "count"},
                ]}],
                CACHE_SCOPE_FIELD: scope_a,
            })
            self.assertEqual(st, 200)
            self.assertGreater(body["input_tokens"], 16)
            self.assertNotIn(vision_cache_key(fresh_img, hashed_a), self.vision.cache)

            # 8. TTL expiry via svc.cache_ttl_seconds invalidates Tenant A's vision cache
            self.now += 61.0
            calls_before_ttl = self.vis_eng.image_calls
            st, _ = _http_json(f"{self.base}/v1/chat/completions", "POST", {
                "model": "test-vl", "messages": openai_mm_messages("after ttl"), "max_tokens": 4,
                CACHE_SCOPE_FIELD: scope_a,
            })
            self.assertEqual(st, 200)
            self.assertEqual(self.vis_eng.image_calls, calls_before_ttl + 5)

        # 9. Zero scope leakage into filenames, logs, stdout, stderr, or monitor
        _, mon = _http_json(f"{self.base}/api/monitor", "GET")
        log_lines, _ = self.svc.logs.since(0, 1000)
        filenames = [p.name for p in self.vision.dir.iterdir()]
        haystack = "\n".join([
            buf_out.getvalue(),
            buf_err.getvalue(),
            json.dumps(mon),
            "\n".join(str(x) for x in log_lines),
            "\n".join(filenames),
        ])
        for raw_sc, h_sc in ((scope_a, hashed_a), (scope_b, hashed_b)):
            for forbidden in (raw_sc, raw_sc.removeprefix("tool:"), hashlib.sha256(raw_sc.encode()).hexdigest()[:32], h_sc):
                self.assertNotIn(forbidden, haystack)


if __name__ == "__main__":
    unittest.main()
