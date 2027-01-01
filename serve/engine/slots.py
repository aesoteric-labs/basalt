"""First-come admission to the batch slots among eligible requests, with bounded short-prompt priority jump."""
from __future__ import annotations

import itertools
from collections.abc import Set

SHORT_PROMPT_MAX_TOKENS = 512     # prompts at or below this uncached work may jump queued long prefills
LONG_PROMPT_MIN_TOKENS = 2048     # queued prefills at or above this uncached work may be jumped
MAX_SHORT_JUMPS = 2               # starvation bound: after this many jumps, a long prefill goes strictly FIFO


class Waiter:
    __slots__ = ("ticket", "pinned_session", "work", "jumps")

    def __init__(self, ticket: int, pinned_session: str | None, work: int = 0):
        self.ticket = ticket
        self.pinned_session = pinned_session
        self.work = max(0, int(work))
        self.jumps = 0


class RoomWaiter:
    """A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count when it last asked."""
    __slots__ = ("arrival", "ends")

    def __init__(self, arrival: int):
        self.arrival, self.ends = arrival, None


class AdmissionQueue:
    """Slot admission queue: oldest eligible request goes first, except short prompts (`<= SHORT_PROMPT_MAX_TOKENS`)
    may jump ahead of queued long prefills (`>= LONG_PROMPT_MIN_TOKENS`) up to `max_short_jumps` times per long
    prefill so long prefills always advance without starvation. All calls are made under the caller's lock."""

    def __init__(self, *, short_max_tokens: int = SHORT_PROMPT_MAX_TOKENS,
                 long_min_tokens: int = LONG_PROMPT_MIN_TOKENS,
                 max_short_jumps: int = MAX_SHORT_JUMPS):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()
        self.short_max_tokens = int(short_max_tokens)
        self.long_min_tokens = int(long_min_tokens)
        self.max_short_jumps = max(0, int(max_short_jumps))

    def join(self, pinned_session: str | None = None, work: int = 0) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session, work=work)
        self.waiters.append(w)
        return w

    def join_with_work(self, pinned_session: str | None = None, work: int = 0) -> Waiter:
        return self.join(pinned_session, work=work)

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def _eligible_next(self, busy_sessions: Set[str]) -> Waiter | None:
        eligible = [waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions]
        if not eligible:
            return None
        front = eligible[0]
        if (self.max_short_jumps > 0 and front.work >= self.long_min_tokens
                and front.jumps < self.max_short_jumps):
            for waiter in eligible[1:]:
                if 0 < waiter.work <= self.short_max_tokens and waiter.work * 2 <= front.work:
                    return waiter
        return front

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset()) -> bool:
        """Pure read-only predicate: True when `w` is eligible to claim the next free slot.

        Waiters pinned to a busy session keep their place without blocking free slots; short prompts may jump
        ahead of a queued long prefill up to `max_short_jumps` times. Call `claim(w, busy_sessions)` once the slot
        is actually granted to remove `w` and record the jump on any bypassed long prefill.
        """
        if not self.waiters:
            return True
        return self._eligible_next(busy_sessions) is w

    def claim(self, w: Waiter, busy_sessions: Set[str] = frozenset()) -> None:
        """Remove `w` upon slot grant and record a jump on the bypassed front long prefill, if any."""
        if w not in self.waiters:
            return
        front = next((waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions), None)
        if front is not None and front is not w and front.work >= self.long_min_tokens:
            front.jumps += 1
        self.waiters.remove(w)

    def arrive(self) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: older requests are served first."""
        return RoomWaiter(next(self._arrivals))

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: x.arrival)

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the oldest asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next oldest asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
