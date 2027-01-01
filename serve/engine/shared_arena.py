"""Linux memfd_create helper for sharing one resident expert arena across multi-replica pool workers."""
from __future__ import annotations

import os
import sys

from serve.flag_table import load as load_flag_table

_SHARED_ARENA_MODELS: frozenset[str] | None = None


def _shared_arena_models() -> frozenset[str]:
    """Model adapter names that accept `--shared-expert-arena`, read from data/flags.toml."""
    global _SHARED_ARENA_MODELS
    if _SHARED_ARENA_MODELS is None:
        entry = (load_flag_table().get("engine") or {}).get("shared-expert-arena") or {}
        models = (entry.get("flag") or {}).get("models") or ()
        _SHARED_ARENA_MODELS = frozenset(str(m) for m in models)
    return _SHARED_ARENA_MODELS


class SharedArenaMemfd:
    """Owns an anonymous Linux memfd backing `--shared-expert-arena /proc/self/fd/<fd>` across pool replicas.

    Created with `MFD_CLOEXEC` so only children explicitly given `pass_fds=(fd,)` inherit it. Calling
    `release_pages()` truncates the memfd back to 0 bytes so tmpfs RAM is reclaimed immediately on pool
    unload/swap without invalidating the shared fd for later reloads.
    """

    def __init__(self, fd: int, name: str) -> None:
        self.fd = int(fd)
        self.name = name
        self._closed = False

    @property
    def path(self) -> str:
        return f"/proc/self/fd/{self.fd}"

    def release_pages(self) -> None:
        """Return backing tmpfs pages to the kernel when all pool replicas are unloaded or swapped out."""
        if not self._closed:
            try:
                os.ftruncate(self.fd, 0)
            except OSError:
                pass

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self.fd)
            except OSError:
                pass

    def __del__(self) -> None:
        self.close()


def supports_shared_expert_arena(cfg: dict, args: list[str] | None = None) -> bool:
    """True when this Linux host and model config can safely share one expert arena via memfd_create."""
    if not sys.platform.startswith("linux") or not hasattr(os, "memfd_create"):
        return False
    arch = cfg.get("arch")
    if arch not in _shared_arena_models():
        return False
    words = cfg.get("args", ()) if args is None else args
    for w in words:
        if w in ("--shared-expert-arena", "--mmap-experts") or w.startswith(("--shared-expert-arena=", "--mmap-experts=")):
            return False
    return True


def create_shared_arena_memfd(name: str = "basalt-expert-arena") -> SharedArenaMemfd | None:
    """Create a CLOEXEC Linux memfd suitable for passing to child workers via `pass_fds`; None if unsupported."""
    if not sys.platform.startswith("linux") or not hasattr(os, "memfd_create"):
        return None
    flags = getattr(os, "MFD_CLOEXEC", 0)
    try:
        fd = os.memfd_create(name, flags)
    except OSError:
        return None
    return SharedArenaMemfd(fd, name)
