"""Coalesced multi-prompt prefill admission (BGENM) helpers for ProcessEngine."""
from __future__ import annotations

import threading


def is_coalesce_eligible(embeddings, extra: list[int], keys: str, cap: int, batch_slots: int) -> bool:
    """True when a request may join a multi-prompt coalesced BGENM admission."""
    if cap <= 0 or batch_slots < 2 or embeddings or extra:
        return False
    if " ppl=" in keys or " score=" in keys:
        return False
    return True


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
