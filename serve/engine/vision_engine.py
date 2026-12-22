"""In-engine vision encoder (`--vision dynamic`): runs ENC/ENCM/ENCV over the engine pipe with scoped caching."""
from __future__ import annotations

import inspect
import os
import uuid
from pathlib import Path

from serve.engine.errors import ClientGone
from serve.engine.vision import Vision, _RawImageBytes, _check_vision_scope, _unlink_quietly, vision_cache_key


class EngineVision(Vision):
    """The encoder inside the engine process (`--vision dynamic`): `ENC` lines go over the engine's own pipe, the engine
    borrows expert-cache slots for the encode and gives them back. Same cache, same files as the sidecar's."""
    in_engine = True

    def __init__(self, cfg: dict):
        self.mode = "dynamic"
        self._init_workdir(cfg.get("engine_bin"))       # the engine process writes the .part: gate on its image label
        self.engine = None                              # set by attach() once the engine exists
        self.stopped = False
        self.ready_s = 0.0
        self._init_cache(cfg)

    def attach(self, engine) -> None:
        with self.lock:
            self._media_handles.clear()
            self.engine = engine

    def video_state(self):
        """Whether the engine's encoder reads video, from its start lines; None before the engine has run."""
        return getattr(self.engine, "video", None)

    @staticmethod
    def _call_opt(fn, *args, **opts):
        """Call `fn(*args)` forwarding only keyword options that `fn`'s signature accepts."""
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        return fn(*args, **{k: v for k, v in opts.items() if v is not None and k in params})

    def _encv(self, video: Path, out: Path, words: str, cancel=None) -> str:
        """ENCV over the engine's own pipe: the engine borrows its slots once for the video's groups."""
        return self._call_opt(self.engine.encode_video, video, out, words, cancel=cancel)

    def _yield_between_images(self) -> bool:
        """Yield control between images when batch decode slots are active or another request waits."""
        eng = self.engine
        if not getattr(eng, "batch", 0):
            return False
        active = getattr(eng, "batch_active", None)
        return (callable(active) and active()) or bool(getattr(eng, "waiting", 0))

    def _call_encode_images(self, jobs: list, *, register: bool = False, cancel=None) -> list[str]:
        return self._call_opt(self.engine.encode_images, jobs, register=True if register else None, cancel=cancel)

    def alive(self) -> bool:                            # the engine's life is the engine's business
        return True

    def unload(self):
        """The engine unloads itself; encoded images stay cached on disk."""

    def restart(self):
        pass

    def close(self):
        """Shutdown: the work folder goes with the embeddings cached in it."""
        self._close_workdir()

    def _encode_pinned(self, images: list[bytes], pins: list[str], *, no_cache: bool = False, cancel=None,
                       cache_scope: str | None = None, cache_ttl_s: float = 0.0) -> list[tuple[bytes, int]]:
        """Encode uncached images via the engine; batch-active runs go one image per ENC so active decoders keep running."""
        if cancel is not None and cancel.is_set():
            raise ClientGone
        scope = _check_vision_scope(cache_scope)
        if self._bypass_cache(no_cache):
            if not images:
                return []
            images = [self.normalize(d) if isinstance(d, _RawImageBytes) else d for d in images]
            d, tag = self._workdir(), uuid.uuid4().hex[:8]
            out_rows: list[tuple[bytes, int]] = []
            idx = 0
            while idx < len(images):
                if cancel is not None and cancel.is_set():
                    raise ClientGone
                step = 1 if self._yield_between_images() else len(images) - idx
                chunk = images[idx:idx + step]
                jobs = [(d / f"nc-{idx + j}-{tag}.img", d / f"nc-{idx + j}-{tag}.part") for j in range(len(chunk))]
                try:
                    for (img, _), data in zip(jobs, chunk):
                        img.write_bytes(data)
                    lines = self._call_encode_images(jobs, cancel=cancel)
                    out_rows.extend((part.read_bytes(), int(line.split()[1])) for (_, part), line in zip(jobs, lines))
                finally:
                    for p in (x for pair in jobs for x in pair):
                        _unlink_quietly(p)
                idx += step
            return out_rows
        keys, datas, results = [], {}, {}
        pre_pinned: set[int] = set()
        raw_keys = getattr(self, "raw_keys", {})
        rkeys = [vision_cache_key(data, scope) for data in images]
        need_norm = []
        with self.lock:
            self._prune_expired(cache_ttl_s)
            for i, (data, rkey) in enumerate(zip(images, rkeys)):
                nkey = raw_keys.get(rkey)
                if nkey is not None:
                    blob = self._get_verified(nkey, cache_ttl_s)
                    if blob is not None:
                        self._pin(nkey, pins)
                        pre_pinned.add(i)
                        keys.append(nkey)
                        datas[nkey] = data
                        results[nkey] = (blob, self.cache[nkey][1])
                    else:
                        keys.append(None)
                        need_norm.append((i, data, rkey))
                elif isinstance(data, _RawImageBytes):
                    keys.append(None)
                    need_norm.append((i, data, rkey))
                else:
                    keys.append(rkey)
                    datas[rkey] = data
        normalized = [(i, rkey, self.normalize(data)) for i, data, rkey in need_norm]
        with self.lock:
            for i, rkey, data in normalized:
                key = vision_cache_key(data, scope)
                if hasattr(self, "raw_keys") and key != rkey:
                    raw_keys.pop(rkey, None)
                    raw_keys[rkey] = key
                    if len(raw_keys) > 256:
                        raw_keys.pop(next(iter(raw_keys)))
                keys[i] = key
                datas[key] = data
            for i, k in enumerate(keys):
                if i not in pre_pinned:
                    self._pin(k, pins)
            todo = []
            for k in dict.fromkeys(keys):
                if k in results:
                    continue
                blob = self._get_verified(k, cache_ttl_s)
                if blob is None:
                    todo.append(k)
                else:
                    results[k] = (blob, self.cache[k][1])
            if not todo:
                return [results[k] for k in keys]
            directory = self._ensure_workdir()
        register = self.media_cache and getattr(self.engine, "info", {}).get("media_cache") == 1
        idx = 0
        while idx < len(todo):
            if cancel is not None and cancel.is_set():
                raise ClientGone
            step = 1 if self._yield_between_images() else len(todo) - idx
            batch_keys = []
            with self.lock:
                for k in todo[idx:idx + step]:
                    blob = self._get_verified(k, cache_ttl_s)
                    if blob is not None:
                        results[k] = (blob, self.cache[k][1])
                    else:
                        batch_keys.append(k)
            idx += step
            if not batch_keys:
                continue
            tag = uuid.uuid4().hex[:8]
            jobs = [(directory / f"{k}-{tag}.img", directory / f"{k}-{tag}.part") for k in batch_keys]
            try:
                for (img, _), k in zip(jobs, batch_keys):
                    img.write_bytes(datas[k])
                lines = self._call_encode_images(jobs, register=register, cancel=cancel)
                with self.lock:
                    for k, (_, part), line in zip(batch_keys, jobs, lines):
                        n = int(line.split()[1])
                        out = directory / f"{k}.sve"
                        os.replace(part, out)
                        results[k] = (self._remember(k, out, n, cache_scope=scope)
                                      if scope is not None else self._remember(k, out, n))
                        handle = next((w[6:] for w in line.split() if w.startswith("media=")), None)
                        if register and handle:
                            self._media_handles[k] = handle
            finally:
                for img, part in jobs:
                    _unlink_quietly(img)
                    _unlink_quietly(part)
        return [results[k] for k in keys]
