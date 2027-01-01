"""Coalesced multi-prompt prefill admission (BGENM) helpers for ProcessEngine."""
from __future__ import annotations

import threading
import time

COALESCE_BURST_WINDOW_S = 0.050   # recent concurrent arrival window that activates micro-wait
COALESCE_WAIT_S = 0.004           # bounded micro-wait (4 ms) for concurrent prompts finishing tokenization
COALESCE_WAIT_MAX_S = 0.005       # hard upper bound on burst micro-wait


def is_coalesce_eligible(embeddings, extra: list[int], keys: str, cap: int, batch_slots: int) -> bool:
    """True when a request may join a multi-prompt coalesced BGENM admission."""
    if cap <= 0 or batch_slots < 2 or embeddings or extra:
        return False
    if " ppl=" in keys or " score=" in keys:
        return False
    return True


def should_coalesce_wait(prompt_pending: int, recent_burst: bool, budget: int, free_slots: int,
                         room_blocked: bool) -> bool:
    """True only when a burst or pre-tokenizing sibling is active and room exists to coalesce into BGENM.

    Always False for isolated single requests (`prompt_pending == 0` and `not recent_burst`), ensuring zero
    added latency on solo traffic.
    """
    if budget <= 0 or free_slots <= 0 or room_blocked:
        return False
    return prompt_pending > 0 or recent_burst


def wait_for_coalesce_burst(engine, budget: int, *, wait_s: float | None = None) -> bool:
    """Bounded burst-gated micro-wait while pre-tokenizing siblings finish `_hold_prompt` and join `_admit_waiters`.

    Caller holds `engine.ctl` and has reserved the leader's slot. Returns True if it waited, False if skipped.
    """
    raw = getattr(engine, "coalesce_wait_s", COALESCE_WAIT_S) if wait_s is None else wait_s
    cap_s = min(COALESCE_WAIT_MAX_S, max(0.0, float(raw or 0.0)))
    if cap_s <= 0.0 or budget <= 0 or getattr(engine, "batch", 0) < 2:
        return False
    waited = False
    with engine.slot_cv:
        now = time.monotonic()
        free_slots = sum(1 for b in engine.slot_busy if not b)
        pending = int(getattr(engine, "_prompt_pending", 0) or 0)
        last_burst = float(getattr(engine, "_last_burst_at", 0.0) or 0.0)
        recent_burst = last_burst > 0.0 and (now - last_burst) <= COALESCE_BURST_WINDOW_S
        room_blocked = bool(engine.admission.room or engine.admission.waiters)
        if not should_coalesce_wait(pending, recent_burst, budget, free_slots, room_blocked):
            return False
        deadline = now + cap_s
        while True:
            free_slots = sum(1 for b in engine.slot_busy if not b)
            pending = int(getattr(engine, "_prompt_pending", 0) or 0)
            waiters = [w for w in getattr(engine, "_admit_waiters", ())
                       if not w.claimed and w.gen == engine.gen and not w.cancel.is_set()]
            room_blocked = bool(engine.admission.room or engine.admission.waiters)
            if room_blocked or free_slots <= 0:
                break
            if len(waiters) >= free_slots or sum(w.est_work for w in waiters) >= budget:
                break
            if pending <= 0 and waiters:
                break
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            waited = True
            engine.slot_cv.wait(timeout=rem)
    return waited


class CoalesceCandidate:
    """One waiting text-only request exposed for coalescing into a leader's BGENM batch."""

    __slots__ = (
        "handle", "gen", "size", "left_cap", "gen_keys", "ref_str",
        "session", "pin_session", "scope", "no_store", "cancel",
        "est_work", "stamps",
        "claimed", "done_ev", "slot", "slot_gen", "born",
        "meet", "epoch", "turns", "cached", "left", "stamped",
        "wait_entry", "wait_dequeued",
        "result", "resume_line", "done_line", "tokens", "error",
    )

    def __init__(self, *, handle: int, gen: int, size: int, left_cap: int, gen_keys: str, ref_str: str,
                 session: str | None, pin_session: bool, scope: str | None, no_store: bool,
                 cancel, est_work: int, stamps) -> None:
        self.handle = handle
        self.gen = gen
        self.size = size
        self.left_cap = left_cap
        self.gen_keys = gen_keys
        self.ref_str = ref_str
        self.session = session
        self.pin_session = pin_session
        self.scope = scope
        self.no_store = no_store
        self.cancel = cancel
        self.est_work = max(1, int(est_work))
        self.stamps = stamps

        self.claimed = False
        self.done_ev = threading.Event()
        self.slot: int | None = None
        self.slot_gen: int | None = None
        self.born: int | None = None
        self.meet: list[int] = []
        self.epoch: list[int] = []
        self.turns: set[int] = set()
        self.cached = 0
        self.left = left_cap
        self.stamped = False
        self.wait_entry = None
        self.wait_dequeued = False

        self.result: tuple | None = None
        self.resume_line: str | None = None
        self.done_line: str | None = None
        self.tokens: list = []
        self.error: BaseException | None = None


def format_bgenm_payload(members: list[CoalesceCandidate], more: bool = False) -> str:
    """Format a multi-prompt BGENM command and its M inner BGEN lines (without trailing newline)."""
    head = f"BGENM {len(members)}" + (" more=1" if more else "")
    lines = [head]
    for m in members:
        lines.append(f"BGEN {m.slot} {m.left}{m.gen_keys} {m.ref_str}")
    return "\n".join(lines)
