"""Pool replica routing helpers: 64-token chained prefix index, EWMA speed tracker, and dead-replica filtering."""
from __future__ import annotations

import collections
from collections.abc import Sequence
import hashlib
import re

CHAIN_BLOCK_TOKENS = 64
POOL_PREFIX_MAX_CHARS = 65536
POOL_PREFIX_LIMIT = 64
EWMA_ALPHA = 0.3

_TOKEN_RE = re.compile(r"\S+\s*")


def prefix_length(prompt: str, previous: str) -> int:
    """Find the shared character prefix, ignoring short incidental matches."""
    if prompt == previous:
        return len(prompt)
    low, high = 32, min(len(prompt), len(previous))
    if high < low or not previous.startswith(prompt[:low]):
        return 0
    while low < high:
        middle = (low + high + 1) // 2
        if previous.startswith(prompt[:middle]):
            low = middle
        else:
            high = middle - 1
    return low


def chained_block_hashes(prefix: str | Sequence[int], block_tokens: int = CHAIN_BLOCK_TOKENS) -> tuple[bytes, ...]:
    """Compute chained 16-byte blake2b hashes for every full `block_tokens`-sized block of `prefix`.

    Accepts either a token-id sequence (`Sequence[int]`) or raw text (`str`, split into whitespace-preserving
    word tokens). Each block hash chains the previous block's digest so a hash match at depth `i` guarantees
    identical prefix blocks `0..i`.
    """
    if not prefix or block_tokens <= 0:
        return ()
    if isinstance(prefix, str):
        toks = _TOKEN_RE.findall(prefix)
        n_blocks = len(toks) // block_tokens
        if n_blocks <= 0:
            return ()
        out: list[bytes] = []
        prev = b""
        for i in range(n_blocks):
            h = hashlib.blake2b(digest_size=16)
            h.update(prev)
            for tok in toks[i * block_tokens:(i + 1) * block_tokens]:
                h.update(tok.encode("utf-8", "surrogatepass"))
                h.update(b"\x00")
            prev = h.digest()
            out.append(prev)
        return tuple(out)
    n_blocks = len(prefix) // block_tokens
    if n_blocks <= 0:
        return ()
    out = []
    prev = b""
    for i in range(n_blocks):
        h = hashlib.blake2b(digest_size=16)
        h.update(prev)
        for tid in prefix[i * block_tokens:(i + 1) * block_tokens]:
            h.update(int(tid).to_bytes(4, "little", signed=True))
        prev = h.digest()
        out.append(prev)
    return tuple(out)


class ChainedPrefixIndex:
    """Per-pool 64-token chained prefix index with bounded LRU eviction and explicit stale-prefix `unclaim()`.

    Long prompts match in O(n_blocks) via chained block hashes; shorter prompts (under 64 tokens) and sub-block
    tails fall back to exact shared character-prefix comparison against the replica's recent prefixes.
    """

    def __init__(self, max_per_replica: int = POOL_PREFIX_LIMIT, block_tokens: int = CHAIN_BLOCK_TOKENS) -> None:
        self.max_per_replica = max(1, int(max_per_replica))
        self.block_tokens = max(1, int(block_tokens))
        # replica -> OrderedDict[prefix_key, tuple[bytes, ...]]
        self._entries: dict[object, collections.OrderedDict] = {}
        # block_hash -> {replica: refcount}
        self._blocks: dict[bytes, dict[object, int]] = {}

    def _add_blocks(self, replica, hashes: tuple[bytes, ...]) -> None:
        for bh in hashes:
            holders = self._blocks.setdefault(bh, {})
            holders[replica] = holders.get(replica, 0) + 1

    def _drop_blocks(self, replica, hashes: tuple[bytes, ...]) -> None:
        for bh in hashes:
            holders = self._blocks.get(bh)
            if not holders:
                continue
            rem = holders.get(replica, 0) - 1
            if rem <= 0:
                holders.pop(replica, None)
                if not holders:
                    self._blocks.pop(bh, None)
            else:
                holders[replica] = rem

    def claim(self, replica, prefix: str | Sequence[int], *, hashes: tuple[bytes, ...] | None = None) -> None:
        """Record that `replica` now holds `prefix`, evicting its oldest entry when over capacity."""
        if not prefix:
            return
        key = prefix if isinstance(prefix, str) else tuple(int(t) for t in prefix)
        lru = self._entries.setdefault(replica, collections.OrderedDict())
        if key in lru:
            lru.move_to_end(key)
            return
        bh = chained_block_hashes(key, self.block_tokens) if hashes is None else hashes
        while len(lru) >= self.max_per_replica:
            _, evicted_hashes = lru.popitem(last=False)
            self._drop_blocks(replica, evicted_hashes)
        lru[key] = bh
        self._add_blocks(replica, bh)

    def unclaim(self, replica, prefix: str | Sequence[int] | None = None) -> int:
        """Remove stale prefix ownership for `replica` (all entries when `prefix` is None). Returns count removed."""
        lru = self._entries.get(replica)
        if not lru:
            return 0
        if prefix is None:
            removed = len(lru)
            for hashes in lru.values():
                self._drop_blocks(replica, hashes)
            self._entries.pop(replica, None)
            return removed
        key = prefix if isinstance(prefix, str) else tuple(int(t) for t in prefix)
        hashes = lru.pop(key, None)
        if hashes is None:
            return 0
        self._drop_blocks(replica, hashes)
        if not lru:
            self._entries.pop(replica, None)
        return 1

    def match_score(self, replica, prefix: str | Sequence[int], *,
                    hashes: tuple[bytes, ...] | None = None) -> tuple[int, int]:
        """Return `(matched_block_tokens, fine_match_len)` for `prefix` on `replica`.

        Long prompts resolve in O(n_blocks) via chained block hashes; the bounded short-prefix fallback only runs
        when no full 64-token block matched, avoiding O(N * 64 KiB) string slicing under `Router.cv`.
        """
        if not prefix:
            return (0, 0)
        lru = self._entries.get(replica)
        if not lru:
            return (0, 0)
        bh_list = chained_block_hashes(prefix, self.block_tokens) if hashes is None else hashes
        matched_blocks = 0
        for bh in bh_list:
            holders = self._blocks.get(bh)
            if holders and replica in holders:
                matched_blocks += 1
            else:
                break
        if matched_blocks > 0:
            return (matched_blocks * self.block_tokens, 0)
        fine = 0
        if isinstance(prefix, str):
            head = prefix[:4096]
            for prev in lru:
                if isinstance(prev, str):
                    n = prefix_length(head, prev[:4096])
                    if n > fine:
                        fine = n
        return (0, fine)

    def replicas_for_prefix(self, prefix: str | Sequence[int], replicas: Sequence, *,
                            hashes: tuple[bytes, ...] | None = None) -> dict[object, tuple[int, int]]:
        """Score every replica in `replicas` against `prefix`, reusing precomputed chained hashes when given."""
        if not prefix:
            return {r: (0, 0) for r in replicas}
        bh = chained_block_hashes(prefix, self.block_tokens) if hashes is None else hashes
        return {r: self.match_score(r, prefix, hashes=bh) for r in replicas}


class ReplicaSpeedTracker:
    """EWMA tok/s tracker for heterogeneous replica pools."""

    def __init__(self, alpha: float = EWMA_ALPHA) -> None:
        self.alpha = max(0.01, min(1.0, float(alpha)))
        self._ewma: dict[object, float] = {}

    def record(self, replica, tok_s: float) -> float | None:
        """Update `replica`'s EWMA speed from a positive finite tok/s observation."""
        try:
            val = float(tok_s)
        except (TypeError, ValueError):
            return self._ewma.get(replica)
        if not (val > 0.0 and val < 1e9):
            return self._ewma.get(replica)
        prev = self._ewma.get(replica)
        updated = val if prev is None else (self.alpha * val + (1.0 - self.alpha) * prev)
        self._ewma[replica] = updated
        return updated

    def speed(self, replica) -> float | None:
        return self._ewma.get(replica)

    def forget(self, replica) -> None:
        self._ewma.pop(replica, None)

    def load_key(self, replica, in_flight: int, slots: int, pool_replicas: Sequence) -> tuple[float, float]:
        """Sort key for choosing the least-loaded replica: lower is preferred.

        When no replica in `pool_replicas` has speed observations yet, falls back to `(in_flight / slots, -slots)`.
        Once speeds are observed, scales each replica's effective capacity by its relative EWMA speed so faster
        GPUs take proportionally more load and win idle ties.
        """
        slots_f = float(max(1, int(slots)))
        known = [self._ewma[r] for r in pool_replicas if r in self._ewma]
        if not known:
            return (in_flight / slots_f, -slots_f)
        ref = sum(known) / len(known)
        if ref <= 0.0:
            return (in_flight / slots_f, -slots_f)
        rel = max(0.1, self._ewma.get(replica, ref) / ref)
        eff_cap = slots_f * rel
        return (in_flight / eff_cap, -eff_cap)


def replica_alive_for_pool(replica) -> bool:
    """True unless `replica` has crashed or errored unexpectedly.

    Cleanly idle-unloaded (`unloaded=True`) and sleeping (`asleep=True`) replicas remain eligible so the pool
    can reload or wake them on demand without permanently stranding capacity or wiping sleeping KV caches.
    """
    if getattr(replica, "boot_error", None):
        return False
    eng = getattr(replica, "engine", None)
    if eng is None:
        return True
    if getattr(eng, "asleep", False) or getattr(eng, "unloaded", False):
        return True
    alive_fn = getattr(eng, "alive", None)
    if callable(alive_fn) and not alive_fn():
        return False
    return True


def healthy_pool_replicas(replicas: Sequence) -> tuple[list, list]:
    """Partition `replicas` into `(candidates, dead)`.

    Dead replicas are excluded whenever at least one healthy sibling exists; if every replica reports dead
    (e.g. before initial load), returns `(list(replicas), [])` so callers can still trigger normal recovery/load.
    """
    live = [r for r in replicas if replica_alive_for_pool(r)]
    if not live:
        return (list(replicas), [])
    dead = [r for r in replicas if r not in live]
    return (live, dead)
