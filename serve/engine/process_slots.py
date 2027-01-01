"""The engine's slots: releasing one when its request is done, the batch's bookkeeping, holds, and picking a slot."""
from __future__ import annotations

from array import array
from collections import OrderedDict
import hashlib
import queue
import sys
import threading
import time

from serve.engine.errors import EngineDied, EngineError
from serve.engine.process_control import _WAKE
from serve.prompt import PromptText
from serve.engine.process_lines import check_cache_scope, request_err


# A prompt that shares at least this many tokens with an idle slot's conversation (up to a checkpoint, as a common
# system prompt) goes to that slot rather than an empty one, though it does not continue all the slot holds - unless
# that conversation is more than twice as long as the shared start (`pick_slot`).
SHARED_HEAD_MIN = 1024
_UNSET = object()


def _prompt_key(ids, extra=()):
    """Compact prefix-match key for a prompt: raw text for PromptText, or an int32 array for token ids."""
    if isinstance(ids, PromptText):
        return ids.text
    out = array("i", (int(t) for t in ids))
    if extra:
        out.extend(int(t) for t in extra)
    return out


def _extend_key(base_key, tail):
    """Append token ids to an existing int32 array prompt key without re-iterating the prefix."""
    out = array("i", base_key)
    out.extend(int(t) for t in tail)
    return out


def _common_prefix_len(a, b, step: int = 4096) -> int:
    """Common prefix length of two sequences of the same type (str or array('i'))."""
    limit = min(len(a), len(b))
    if limit == 0 or a[0] != b[0]:
        return 0
    if isinstance(a, str) and isinstance(b, str) and len(b) <= len(a) and a.startswith(b):
        return len(b)
    pos = 0
    while pos + step <= limit and a[pos:pos + step] == b[pos:pos + step]:
        pos += step
    lo, hi = pos, min(limit, pos + step)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[pos:mid] == b[pos:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class EngineSlots:
    """ProcessEngine's slot bookkeeping around a batched run."""

    def _release_slot_when_done(self, slot: int, prompt_size: int | None = None, wait_s: float = 0.0, cancel=None,
                                born: int | None = None, *, scope: str | None = None, no_store: bool = False,
                                prompt=_UNSET):
        """BSTOP a slot whose consumer left and free it at BDONE. Waits up to `wait_s` (or, while `cancel` is unset, until the
        slot finishes or `cancel` fires) and returns its fields (None when it has not come: the rest is freed in the
        background)."""
        with self.slot_cv:
            if getattr(self, "starting", False) or (born is not None and self.gen != born) or slot >= len(self.slot_q):
                return None
            slots = self.slot_q
            target = (self.proc, self._wlock())
        try:
            self._send(f"BSTOP {slot}", target=target)
        except EngineDied:
            pass
        proc, q = target[0], slots[slot]
        silence = float(self.silence_s or 0)
        heard = time.monotonic()

        def drain(end, stop_ev=None):   # "done" (fields) | "gone" (engine ended) | "wait" (not yet)
            nonlocal heard
            while time.monotonic() < end:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return "gone", None
                if stop_ev is not None and stop_ev.is_set():
                    return "wait", None
                step = 0.2 if stop_ev is not None else 5.0
                wait = min(step, end - time.monotonic())
                if silence:
                    wait = min(wait, heard + silence - time.monotonic())
                try:
                    line = q.get(timeout=max(0.0, wait))
                except queue.Empty:
                    if silence and time.monotonic() >= heard + silence:
                        self._batch_timeout(proc, f"the engine stopped answering BSTOP for slot {slot}")
                        return "gone", None
                    if stop_ev is not None and not self.alive():
                        return "gone", None
                    continue
                if line is None:
                    return "gone", None
                heard = time.monotonic()
                if line.startswith("BDONE "):
                    f = line.split()
                    return "done", f
            return "wait", None

        def free(fields):
            with self.slot_cv:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return None
                if fields is not None:
                    self._note_bdone(slot, fields)
                cancelled = bool(cancel is not None and cancel.is_set())
                # BDONE counts the whole slot run even when the consumer closed partway through a BT line.
                generated = int(fields[2]) if fields and len(fields) > 2 and fields[2].isdigit() else 0
                held = 0 if no_store else (prompt_size + generated - 1 if prompt_size is not None and generated else 0)
                self._hold(slot, held, cancelled=cancelled, scope=None if no_store else scope,
                           prompt=None if no_store else prompt)
                self.slot_busy[slot] = False
                self.slot_cv.notify_all()
                return fields

        if cancel is not None and not cancel.is_set():
            state, fields = drain(float("inf"), stop_ev=cancel)
        else:
            state, fields = drain(time.monotonic() + wait_s) if wait_s > 0 else ("wait", None)
        if state != "wait":
            return free(fields)

        def wait():
            _, fields = drain(float("inf"))
            free(fields)
        threading.Thread(target=wait, daemon=True).start()
        return None

    def _note_bdone(self, slot: int, f: list[str]):
        """Keep a slot's draft counts from its BDONE line (optional trailing accepted, offered; None when absent)."""
        known = len(f) >= 7 and f[5].isdigit() and f[6].isdigit()
        counts = (int(f[5]) if known else None, int(f[6]) if known else None, time.time())
        lock = getattr(self, "_slot_drafts_lock", None)
        if lock is not None:
            with lock:
                self.slot_drafts[slot] = counts
        else:
            self.slot_drafts[slot] = counts

    def _bdone_last(self, f: list[str]):
        """This thread's `last` after a BDONE: finish, decode ms and the request's own draft counts and windows
        (optional trailing accepted, offered, windows; without them they are unknown, never an earlier run's)."""
        if len(f) < 5 or not isinstance(self.last, dict):
            return
        prev = {k: v for k, v in self.last.items() if k not in ("drafts_accepted", "drafts_offered", "windows", "hits", "lookups", "offloaded", "file_reads")}
        counts = {"drafts_accepted": int(f[5]), "drafts_offered": int(f[6])} \
            if len(f) >= 7 and f[5].isdigit() and f[6].isdigit() else {}
        if len(f) >= 8 and f[7].isdigit():
            counts["windows"] = int(f[7])
        if len(f) >= 11 and all(x.isdigit() for x in f[8:11]):   # the request's expert lookups (none counted: all zero)
            counts.update(hits=int(f[8]), lookups=int(f[9]), offloaded=int(f[10]))
            if len(f) >= 12 and f[11].isdigit():                  # the lookups whose expert came off the SSD
                counts.update(file_reads=int(f[11]))
        self.last = {**prev, **counts, "finish": f[3], "decode_ms": float(f[4]),
                     "generated": int(f[2]) if f[2].isdigit() else self.last.get("generated")}

    def _carry_drafts(self, carry: list[int], final: bool):
        """Draft counts and windows of a request that ran in several engine runs (solo, then a slot, ...): the run
        just read adds to `carry`; at the request's last run `carry` joins its counts."""
        last = self.last
        if not isinstance(last, dict):
            last = {}
        drafts = last.get("drafts_offered") is not None and last.get("drafts_accepted") is not None
        windows = last.get("windows") is not None
        if final:
            if drafts:
                last["drafts_accepted"] += carry[0]
                last["drafts_offered"] += carry[1]
            if windows:
                last["windows"] += carry[2]
            carry[:] = [0, 0, 0]
        else:
            if drafts:
                carry[0] += last["drafts_accepted"]
                carry[1] += last["drafts_offered"]
            if windows:
                carry[2] += last["windows"]

    def _note_live(self, line: str):
        """A `PL <position> <total> <ms> <tok/s>` line: the display's position and speed inside a chunk."""
        f = line.split()
        if len(f) >= 5 and f[1].isdigit() and f[2].isdigit():
            self._note_read(f)
            try:
                self.prefill_tok_s_mean = float(f[4])
            except ValueError:
                pass

    def _note_first_reused(self, first: list, last0):
        """Keep the reused-prefix count of the request's first engine run: later runs of the same request (solo, then
        a slot; a read that gave way) find its own prompt and tokens in the slot, which is not an earlier cache."""
        last = self.last
        if not first and isinstance(last, dict) and last is not last0 and last.get("reused") is not None:
            first.append(last["reused"])

    def _carry_run(self, carry: list[int], first: list, last0, final: bool):
        """After an engine run: carry the draft counts and, at the request's last run, report the first run's reuse
        and the prompt-read time of all its runs (a later run only re-reads the token the slot lacks)."""
        self._note_first_reused(first, last0)
        last = self.last
        if final and isinstance(last, dict) and last is not last0:
            if first:
                last["reused"] = first[0]
            if self.read_ms > 0:
                # the read count of the whole request belongs beside the read time of all its runs, else a later run
                # that re-reads almost nothing reports a stamp-sized prompt_ms for the whole prompt
                last["prompt_ms"] = self.read_ms
            if self.net_read is not None:
                last["read_ms"], last["read_n"] = self.net_read
            first.clear()
        self._carry_drafts(carry, final)

    BDONE_WAIT_S = 2.0   # a leaving consumer waits this long for its slot's BDONE (the request's draft counts)

    YIELDS_MAX = 2                # times one prompt read may give way before making progress
    YIELD_PROGRESS_TOKENS = 16384 # prefill tokens of forward progress that earn another yield
    YIELD_PROGRESS_S = 2.0        # seconds of forward prefill progress that earn another yield (bounds slow-tok/s TTFT)
    WAIT_URGENT_S = 15.0          # wait duration after which any queued request becomes urgent (FIFO)
    PARKED_PROMPTS_MAX_BYTES = 32 * 1024 * 1024   # RAM budget for parked prefix keys

    def _yield_progress_ready(self, yields: int, last_yield_at: int, base_cached: int, run_started_at: float,
                              now: float | None = None) -> bool:
        """Whether a running prompt read has made enough forward progress to give way again via BYIELD.

        Under `YIELDS_MAX` yields, a prompt yields immediately. Once `YIELDS_MAX` is reached (or after urgent
        promotion), it must make genuine forward progress before yielding again: either `YIELD_PROGRESS_TOKENS`
        newly prefilled tokens (fast hardware) or at least one newly prefilled token and `YIELD_PROGRESS_S` seconds
        of net prefill wall time since RESUME / run start. Bounding by wall time prevents a 500K-token monolith
        running at slow concurrent tok/s from starving short prompts for minutes while still guaranteeing steady
        forward progress on every turn.
        """
        if yields < self.YIELDS_MAX:
            return True
        pp = self.prompt_progress()
        cached = max(base_cached, int(pp.get("cache") or 0))
        pos = max(cached, int(pp.get("read") or 0))
        advanced = pos - max(last_yield_at, cached)
        if advanced >= self.YIELD_PROGRESS_TOKENS:
            return True
        if advanced > 0 and run_started_at > 0.0 and self.YIELD_PROGRESS_S > 0.0:
            resume_t = self._resume_monotonic() if hasattr(self, "_resume_monotonic") else 0.0
            t0 = max(run_started_at, resume_t)
            cur = time.monotonic() if now is None else now
            return cur - t0 >= self.YIELD_PROGRESS_S
        return False

    def _wait_pass_limit(self) -> int:
        return min(4, max(2, int(getattr(self, "batch", 0) or 0) // 2))

    def _wait_base_epoch(self, entry) -> int:
        if entry[1] is not None:
            return entry[1]
        return entry[2] if len(entry) > 2 else self.ctl_epoch

    def _wait_enqueued_at(self, entry, now: float) -> float:
        return entry[3] if len(entry) > 3 else now

    def _wait_fifo_key(self, entry, now: float) -> tuple[float, int, int]:
        seq = entry[4] if len(entry) > 4 else 0
        return (self._wait_enqueued_at(entry, now), self._wait_base_epoch(entry), seq)

    def _is_urgent_waiter(self, entry, now: float, pass_limit: int | None = None) -> bool:
        limit = self._wait_pass_limit() if pass_limit is None else pass_limit
        return (self.ctl_epoch - self._wait_base_epoch(entry) >= limit or
                now - self._wait_enqueued_at(entry, now) >= self.WAIT_URGENT_S)

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None, *, count_waiting: bool = True,
                      coalesce=None):
        """Wait for the control lines, yielding None heartbeats; False when cancelled, True when ctl is acquired,
        or 'coalesced' when a leader claimed `coalesce` into a BGENM batch and delivered its admission result.
        `after_epoch`: this read gave way. Shorter requests may pass a waiter up to `pass_limit` admissions or
        `WAIT_URGENT_S` seconds, after which any waiter (first-time or yielded) becomes urgent and drains strictly FIFO
        so continuous short arrivals cannot starve longer prompts. `count_waiting` false tracks pre-generation media
        encodes in `encode_waiting` rather than generation `waiting` so slot_stats() does not confuse them with live
        generation requests."""
        plen = max(1, int(plen))
        pass_limit = self._wait_pass_limit()

        def precedes(other, me, now: float) -> bool:    # `other` goes before `me` (slot_cv held)
            u_other = self._is_urgent_waiter(other, now, pass_limit)
            u_me = self._is_urgent_waiter(me, now, pass_limit)
            if u_other or u_me:
                if u_other != u_me:
                    return u_other
                return self._wait_fifo_key(other, now) < self._wait_fifo_key(me, now)
            if other[0] < me[0] and other[0] * 2 <= me[0]:
                return True
            return me[1] is None and other[1] is not None and other[0] < me[0] * 2

        def behind_any(now: float | None = None) -> bool:   # another waiter goes first (slot_cv held)
            t = time.monotonic() if now is None else now
            return any(e is not entry and precedes(e, entry, t) for e in self.wait_lens)

        with self.slot_cv:
            enq_at = time.monotonic()
            seq = getattr(self, "_wait_seq", 0) + 1
            self._wait_seq = seq
            entry = [plen, after_epoch, self.ctl_epoch, enq_at, seq]
            if count_waiting:
                self.waiting += 1
            else:
                self.encode_waiting = getattr(self, "encode_waiting", 0) + 1
            self.wait_lens.append(entry)
            if coalesce is not None:
                coalesce.wait_entry = entry
                waiters = self.__dict__.setdefault("_admit_waiters", [])
                waiters.append(coalesce)
            ptl = self.__dict__.get("_pending_tl")
            on_reg = getattr(ptl, "release_locked", None) if ptl is not None else None
            if on_reg is not None:
                ptl.release_locked = None
                on_reg()
            if getattr(self, "admitting", 0) > 0:
                lines = getattr(self, "lines", None)
                if lines is not None:
                    lines.put(_WAKE)
            self.slot_cv.notify_all()
        beat = time.monotonic()
        acquired = False
        promoted = False
        coalesced = False
        aborted = False
        try:
            while True:
                if coalesce is not None:
                    with self.slot_cv:
                        if coalesce.claimed:
                            coalesced = True
                            break
                if not self.alive() and not getattr(self, "starting", False):
                    # engine gone and not restarting: end now rather than wait for lines nobody will answer
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    if coalesce is not None and coalesce.claimed:
                        coalesced = True
                        break
                    turn = not behind_any()
                if turn and self.ctl.acquire(timeout=0.5):
                    # a much shorter waiting request goes first: a decoder asking again is not held behind long reads
                    with self.slot_cv:
                        if coalesce is not None and coalesce.claimed:
                            coalesced = True
                            self.ctl.release()
                            break
                        now = time.monotonic()
                        behind = behind_any(now)
                        was_urgent = self._is_urgent_waiter(entry, now, pass_limit)
                    if self.alive() and not behind:
                        acquired = True
                        promoted = was_urgent
                        break
                    self.ctl.release()                  # died or restarting while acquiring, or another goes first
                    if behind:
                        with self.slot_cv:
                            self.slot_cv.notify_all()
                    turn = False
                if not turn:
                    with self.slot_cv:
                        if coalesce is not None and coalesce.claimed:
                            coalesced = True
                            break
                        if not cancel.is_set() and (behind_any() or not self.alive()):
                            self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    with self.slot_cv:
                        if coalesce is not None and coalesce.claimed:
                            coalesced = True
                            break
                    return False
                if time.monotonic() - beat >= 10.0:     # heartbeat every 10 s
                    beat = time.monotonic()
                    yield None
        except BaseException:
            aborted = True
            raise
        finally:
            with self.slot_cv:
                if coalesce is not None:
                    if coalesce.claimed:
                        coalesced = True
                    waiters = getattr(self, "_admit_waiters", None)
                    if waiters is not None and coalesce in waiters:
                        waiters.remove(coalesce)
                if not (coalesce is not None and coalesce.wait_dequeued):
                    if count_waiting:
                        self.waiting = max(0, self.waiting - 1)
                    else:
                        self.encode_waiting = max(0, getattr(self, "encode_waiting", 0) - 1)
                    if entry in self.wait_lens:
                        self.wait_lens.remove(entry)
                if acquired:
                    self.admitting = getattr(self, "admitting", 0) + 1
                    self.ctl_epoch += 1
                    self._ctl_promoted = promoted
                self.slot_cv.notify_all()
            if aborted and coalesced:
                self._finish_abandoned_coalesced(coalesce)
        if coalesced:
            try:
                while not coalesce.done_ev.wait(timeout=0.5):
                    if not self.alive() or self.gen != coalesce.gen:
                        break
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
            except BaseException:
                self._finish_abandoned_coalesced(coalesce)
                raise
            if not coalesce.done_ev.is_set() and coalesce.result is None and coalesce.error is None:
                self._finish_abandoned_coalesced(coalesce)
                raise EngineDied("the engine stopped while this coalesced request was being admitted")
            return "coalesced"
        return True

    def _finish_abandoned_coalesced(self, coalesce) -> None:
        """Synchronously wait for a claimed follower's BGENM reply and release its slot before PFREE unwinds."""
        while not coalesce.done_ev.wait(timeout=0.2):
            if not self.alive() or self.gen != coalesce.gen:
                break
        if coalesce.slot is None or coalesce.slot_gen != self.gen:
            return
        res = coalesce.result
        if res and res[0] == "badm" and res[1]:
            self._release_slot_when_done(coalesce.slot, born=coalesce.born, scope=coalesce.scope,
                                         no_store=coalesce.no_store)
        else:
            with self.slot_cv:
                if coalesce.slot_gen == self.gen and coalesce.slot < len(self.slot_busy):
                    self.slot_busy[coalesce.slot] = False
                    self.slot_cv.notify_all()
        coalesce.slot = None

    def _release_control(self):
        with self.slot_cv:
            self.admitting = max(0, getattr(self, "admitting", 0) - 1)
            self.slot_cv.notify_all()
        self.ctl.release()

    SOLO_AGAIN_MAX = 2      # times a request alone in a slot returns to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... and only with this many tokens still allowed

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """Whether a request alone in a slot should go back to the solo path (needs INFO slot_cache=1; never on a
        continuous engine, whose lone slot runs the solo window where it is)."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or (self.info or {}).get("continuous") or
                ((self.info or {}).get("slot0_solo") and not (self.info or {}).get("solo_any_slot"))):
            return False
        with self.slot_cv:
            return (sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0
                    and getattr(self, "encode_waiting", 0) == 0
                    and getattr(self, "admitting", 0) == 0 and len(self.admission) == 0
                    and not getattr(self.admission, "room", None))

    def _shorter_waiting(self, plen: int, free: int = 1) -> bool:
        """A waiting prompt whose uncached work is under half this remaining read is worth giving way to, when `free`
        slots are free (the one it will run in, and the one the read waits in if it holds none yet). When an urgent
        waiter is already queued ahead of fresh arrivals, yield only if that front urgent waiter is itself shorter."""
        with self.slot_cv:
            if sum(1 for b in self.slot_busy if not b) < free:
                return False
            now = time.monotonic()
            pass_limit = self._wait_pass_limit()
            urg = [e for e in self.wait_lens if self._is_urgent_waiter(e, now, pass_limit)]
            if urg:
                front = min(urg, key=lambda e: self._wait_fifo_key(e, now))
                return front[0] * 2 <= plen
            return any(e[0] * 2 <= plen for e in self.wait_lens)

    def _conv_cache_enabled(self) -> bool:
        if getattr(self, "conv_cache_enabled", False):
            return True
        conv = getattr(self, "conversation", None) or {}
        return int(conv.get("parked") or 0) > 0 or int(conv.get("disk_files") or 0) > 0

    def _clear_parked_prompts(self) -> None:
        cv = getattr(self, "slot_cv", None)
        if cv is not None:
            with cv:
                parked = getattr(self, "parked_prompts", None)
                if parked is not None:
                    parked.clear()
                self.parked_prompts_bytes = 0
        else:
            parked = getattr(self, "parked_prompts", None)
            if parked is not None:
                parked.clear()
            self.parked_prompts_bytes = 0

    def _prune_parked_locked(self, now: float) -> None:
        ttl = float(getattr(self, "conv_cache_ttl_s", 0) or 0)
        if ttl <= 0:
            return
        parked = getattr(self, "parked_prompts", None)
        if not parked:
            return
        expired = [k for k, v in parked.items() if now - v[4] > ttl]
        if expired:
            total = int(getattr(self, "parked_prompts_bytes", 0) or 0)
            for k in expired:
                item = parked.pop(k, None)
                if item is not None:
                    total -= item[6]
            self.parked_prompts_bytes = max(0, total)

    def _park_slot_prompt_locked(self, slot: int) -> None:
        """Record a displaced idle slot's prompt in the bounded parked LRU when conversation-cache is active."""
        if not self._conv_cache_enabled():
            return
        sp = getattr(self, "slot_prompt", None)
        if not sp or slot >= len(sp):
            return
        entry = sp[slot]
        if entry is None:
            return
        stored_scope, cached_key, cached_tokens = entry
        held = self.slot_held[slot] if slot < len(self.slot_held) else 0
        if held <= 0 or not cached_key or cached_tokens <= 0:
            return
        nbytes = sys.getsizeof(cached_key)
        max_bytes = int(getattr(self, "PARKED_PROMPTS_MAX_BYTES", 32 * 1024 * 1024))
        if nbytes > max_bytes:
            return
        cap = max(1, int(getattr(self, "parked_prompts_cap", 64) or 64))
        parked = getattr(self, "parked_prompts", None)
        if parked is None:
            parked = OrderedDict()
            self.parked_prompts = parked
            self.parked_prompts_bytes = 0
        now = time.monotonic()
        sha = getattr(self, "slot_held_at", None)
        held_at = sha[slot] if (sha is not None and slot < len(sha) and sha[slot] > 0.0) else now
        ttl = float(getattr(self, "conv_cache_ttl_s", 0) or 0)
        if ttl > 0 and now - held_at > ttl:
            return
        self._prune_parked_locked(now)
        sc = getattr(self, "slot_cancelled", None)
        is_canc = bool(sc and slot < len(sc) and sc[slot])
        if isinstance(cached_key, str):
            fp = (stored_scope, str, len(cached_key), hash(cached_key), cached_key[:64], cached_key[-64:])
        else:
            digest = hashlib.blake2b(memoryview(cached_key), digest_size=16).digest()
            fp = (stored_scope, type(cached_key), len(cached_key), digest)
        old = parked.pop(fp, None)
        total = int(getattr(self, "parked_prompts_bytes", 0) or 0)
        if old is not None:
            total = max(0, total - old[6])
        while parked and (len(parked) >= cap or total + nbytes > max_bytes):
            _, evicted = parked.popitem(last=False)
            total = max(0, total - evicted[6])
        parked[fp] = (stored_scope, cached_key, cached_tokens, held, held_at, is_canc, nbytes)
        self.parked_prompts_bytes = total + nbytes

    def _estimate_cached_prefix(self, key, size: int, session: str | None = None, pin_session: bool = False,
                                *, scope: str | None = None, no_store: bool = False) -> int:
        """Estimate tokens of an arriving prompt already warm in an eligible idle slot or parked conversation cache
        before PMATCH runs."""
        if no_store or size <= 1 or key is None or (self.info or {}).get("slot_cache") == 0:
            return 0
        sp = getattr(self, "slot_prompt", None)
        parked = getattr(self, "parked_prompts", None) if self._conv_cache_enabled() else None
        if not sp and not parked:
            return 0
        slot_scope = getattr(self, "slot_scope", None)
        cancelled = getattr(self, "slot_cancelled", None)
        candidates = []
        with self.slot_cv:
            def scope_ok(b: int) -> bool:
                if slot_scope is not None and b < len(slot_scope):
                    return slot_scope[b] == scope
                return scope is None

            order = getattr(self, "slot_order", range(self.batch))
            if pin_session and session is not None:
                if any(self.slot_busy[b] and self.slot_owner.get(b) == session and scope_ok(b) for b in order):
                    return 0
            if sp:
                for b in order:
                    if self.slot_busy[b] or b >= len(sp) or not scope_ok(b):
                        continue
                    entry = sp[b]
                    if entry is None:
                        continue
                    held = self.slot_held[b]
                    if held <= 0:
                        continue
                    owner = self.slot_owner.get(b)
                    if owner is not None and owner != session:
                        continue
                    is_canc = bool(cancelled and b < len(cancelled) and cancelled[b])
                    candidates.append((held, entry, is_canc))
            if parked:
                now = time.monotonic()
                self._prune_parked_locked(now)
                for stored_scope, cached_key, cached_tokens, held, _at, is_canc, _nb in reversed(parked.values()):
                    if stored_scope == scope and held > 0:
                        candidates.append((held, (stored_scope, cached_key, cached_tokens), is_canc))
        best = 0
        for held, (stored_scope, cached_key, cached_tokens), is_canc in candidates:
            if min(held, size - 1) <= best:
                continue
            if stored_scope != scope or type(key) is not type(cached_key) or not cached_key or cached_tokens <= 0:
                continue
            common = _common_prefix_len(key, cached_key)
            if common <= 0:
                continue
            if isinstance(key, str):
                full_prompt = common == len(cached_key)
                est = cached_tokens if full_prompt else int(cached_tokens * (common / len(cached_key)))
            else:
                full_prompt = common >= cached_tokens
                est = common
            est = min(est, held, size - 1)
            if est > best and (full_prompt or is_canc or est >= SHARED_HEAD_MIN):
                best = est
        return best

    def _hold(self, slot: int, count: int, *, cancelled: bool = False, scope=_UNSET, prompt=_UNSET,
              park: bool = True) -> None:
        """`slot` now holds `count` tokens (the epoch moves: what a prompt's held prefix said of it is stale)."""
        held = max(0, int(count))
        with self.slot_cv:
            sp = getattr(self, "slot_prompt", None)
            if park and sp is not None and slot < len(sp) and sp[slot] is not None and (held == 0 or prompt is not _UNSET):
                self._park_slot_prompt_locked(slot)
            self.slot_held[slot] = held
            sha = getattr(self, "slot_held_at", None)
            if sha is not None and slot < len(sha):
                sha[slot] = time.monotonic() if held > 0 else 0.0
            self.slot_epoch[slot] += 1
            ss = getattr(self, "slot_scope", None)
            if ss is not None and slot < len(ss):
                if held == 0:
                    ss[slot] = None
                elif scope is not _UNSET:
                    ss[slot] = scope
                eff_scope = ss[slot]
            else:
                eff_scope = None if (held == 0 or scope is _UNSET) else scope
            if sp is not None and slot < len(sp):
                if held == 0 or prompt is None:
                    sp[slot] = None
                elif prompt is not _UNSET:
                    sp[slot] = (eff_scope, prompt[0], prompt[1])
            sc = getattr(self, "slot_cancelled", None)
            if sc is not None and slot < len(sc):
                sc[slot] = bool(cancelled)

    def _solo_kept(self, slot, run_size: int, gen: list[int], *, cancelled: bool = False,
                   scope: str | None = None, no_store: bool = False, prompt=_UNSET) -> None:
        """A solo run in `slot` ended: the engine keeps its prompt (`run_size` tokens) and every token it fed (all but
        the last) there."""
        if slot is None:
            return
        held = 0 if no_store else (run_size + len(gen) - 1 if gen else 0)
        self._hold(slot, held, cancelled=cancelled, scope=None if no_store else scope,
                   prompt=None if no_store else prompt)
        self.slot_used[slot] = time.time()

    def _hold_prompt(self, ids, embeddings):
        """Hand the engine the prompt once: its text to tokenize, or its ids (a picture's request, a continued one).
        The engine answers at once, whatever it is doing. Returns (handle, tokens)."""
        if isinstance(ids, PromptText):
            body = ids.text
            payload = f"PROMPT {len(body.encode('utf-8'))}{ids.header_words()}\n{body}"
        else:
            payload = "PROMPTI" + (" img" if embeddings else "") + " " + ",".join(str(int(t)) for t in ids) + "\n"
        with self.prompt_lock:                  # the answers come in the order the prompts were sent
            try:
                proc, wlock = self.proc, self._wlock()
                with wlock:
                    q, gen = self.prompt_q, self.gen
                    proc.stdin.write(payload)
                    proc.stdin.flush()
            except (OSError, ValueError, AttributeError):
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            silence = float(self.silence_s or 0)
            end = time.monotonic() + silence if silence else float("inf")
            while True:
                try:
                    line = q.get(timeout=max(0.0, min(1.0, end - time.monotonic())))
                    break
                except queue.Empty:
                    if self.gen != gen or not self.alive():
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
                    if time.monotonic() >= end:
                        raise self._batch_timeout(proc, "the engine did not answer the held prompt") from None
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        f = line.split()
        if f[1:2] == ["ERR"]:
            err = line[len("PROMPT ERR "):].strip()
            raise request_err(err, ids.explain(err) if isinstance(ids, PromptText) else None)
        try:
            return int(f[1]), int(f[2])
        except (IndexError, ValueError):
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None

    def _meet(self, handle: int, born: int, scope: str | None = None) -> tuple[list[int], set[int]]:
        """The tokens each slot covers and the slots whose latest turn this prompt keeps. The caller holds the
        control lines. The engine's counts of what each idle slot holds also correct ours."""
        if scope is not None and scope != "":
            self._send(f"PMATCH {handle} scope={check_cache_scope(scope)}")
        else:
            self._send(f"PMATCH {handle}")
        line = self._drain_control("PMATCH", born=born)
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        if line.startswith("ERR"):
            raise request_err(line[4:].strip())
        meet = [0] * self.batch
        turns = set()
        try:
            for b, w in enumerate(line.split()[2:self.batch + 2]):
                if w.endswith(":turn"):
                    turns.add(b)
                    w = w.removesuffix(":turn")
                match, held = (int(v) for v in w.split(":"))
                meet[b] = match
                with self.slot_cv:
                    if not self.slot_busy[b]:
                        if held == 0:
                            self._park_slot_prompt_locked(b)
                            if hasattr(self, "slot_scope") and b < len(self.slot_scope):
                                self.slot_scope[b] = None
                            if hasattr(self, "slot_prompt") and b < len(self.slot_prompt):
                                self.slot_prompt[b] = None
                            if hasattr(self, "slot_held_at") and b < len(self.slot_held_at):
                                self.slot_held_at[b] = 0.0
                        self.slot_held[b] = held
        except ValueError:
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None
        return meet, turns

    def queue_depth(self) -> int:
        """Requests waiting for the engine or a free slot."""
        with self.slot_cv:
            return self.waiting + len(self.admission)

    def pick_slot(self, meet: list[int], size: int, session: str | None = None, pin_session: bool = False,
                  turns=(), *, scope: str | None = None, no_store: bool = False) -> int | None:
        """A free slot for a prompt of `size` tokens (caller holds slot_cv; `meet`: the tokens of it each slot's idle
        conversation covers, as the engine matched them): one of this session's own slots whose conversation this
        prompt continues first (the longest held prefix - a conversation stays where its K/V sits), then an unowned
        slot (the longest held prefix, else an empty one, then the least recently used), then the session's other
        own slot, and only then another session's: that owner lost its conversation.  None when none is free.
        With `pin_session` (per-request `x-session-conversations: 1`), the session stays on its own slot: waits if
        that slot is busy and reuses it on a new conversation rather than taking an unowned slot.
        A session may also continue its own latest turn checkpoint when the client omits the reply's thinking.
        A shared system prompt alone does not continue a conversation.
        A shared start does not take the slot of a conversation more than twice as long while a slot the
        prompt may take (the session's own included) is empty, or holds next to nothing else and costs far
        less to take.
        Read-only: `claim_slot` records the choice."""
        slot_scope = getattr(self, "slot_scope", None)

        def scope_ok(b: int) -> bool:
            if no_store:
                return False
            if slot_scope is not None and b < len(slot_scope):
                return slot_scope[b] == scope
            return scope is None

        if pin_session and session is not None and not no_store:
            if any(self.slot_busy[b] and self.slot_owner.get(b) == session and scope_ok(b) for b in self.slot_order):
                return None
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None

        cancelled = getattr(self, "slot_cancelled", None)

        def is_cancelled(b):
            return bool(cancelled and b < len(cancelled) and cancelled[b])

        def held_prefix(b):
            if not scope_ok(b):
                return 0
            m = meet[b]
            own_turn = b in turns and session is not None and self.slot_owner.get(b) == session
            return m if 0 < m < size and (m >= self.slot_held[b] or own_turn) else 0

        def shared_head(b):
            if not scope_ok(b):
                return 0
            # a start the prompt shares with a slot's idle conversation without continuing all of it (a system prompt
            # both start with, or a cancelled turn's checkpoint after the client drops the aborted reply)
            m = meet[b]
            return m if 0 < m < size and (m >= SHARED_HEAD_MIN or is_cancelled(b)) else 0

        def best(pool: list[int]) -> int:
            top = max(pool, key=held_prefix)
            if held_prefix(top) > 0:
                return top
            head = max(pool, key=lambda b: (shared_head(b), is_cancelled(b), -self.slot_used[b]))
            if shared_head(head) > 0:
                return head
            return min(pool, key=lambda b: (self.slot_held[b] > 0, self.slot_used[b]))

        def place(pool: list[int], own=()) -> int:
            # a shared start is not worth a conversation more than twice as long, which would be read again when it goes on
            # (a slot whose latest turn the prompt continues stays its choice unless another session owns it)
            top = best(pool)
            own_turn = top in turns and scope_ok(top) and self.slot_owner.get(top) in (None, session)
            head = 0 if own_turn or held_prefix(top) > 0 or is_cancelled(top) else shared_head(top)
            if not 0 < head * 2 < self.slot_held[top]:
                return top
            pool = [*pool, *own]
            empty = [b for b in pool if self.slot_held[b] == 0]
            if empty:
                return min(empty, key=lambda b: self.slot_used[b])

            def cost(b):   # tokens to read again: the slot's own beyond the shared start, and the start this slot lacks
                return self.slot_held[b] + head - 2 * shared_head(b)
            # else one with next to nothing of its own: short chats may take turns in it, and part once they have grown
            low = min((b for b in pool if b == top or self.slot_held[b] - shared_head(b) < SHARED_HEAD_MIN),
                      key=lambda b: (cost(b), self.slot_used[b]))
            return low if cost(low) * 8 < cost(top) else top

        mine = [b for b in free if not no_store and session is not None and self.slot_owner.get(b) == session and scope_ok(b)]
        unowned = [b for b in free if b not in self.slot_owner]   # slot_owner is keyed by slot
        if mine:
            top = best(mine)
            if pin_session or held_prefix(top) > 0 or (is_cancelled(top) and shared_head(top) > 0) or self.slot_held[top] == 0:
                return top
        if unowned:
            return place(unowned, mine)
        return place(mine or free)

    def slot_choice_note(self, slot: int, meet: list[int], size: int, session: str | None = None,
                         turns=()) -> str | None:
        """Why a prompt of `size` tokens went to `slot` while another slot of this session (or one no session owns) holds
        a longer start of it (at least SHARED_HEAD_MIN tokens), else None. Moving off that slot reads the start again unless the engine can copy it
        from there, so the server log says which rule moved it."""
        if not meet:
            return None
        best = max(range(len(meet)), key=lambda b: meet[b])
        m = meet[best]
        if best == slot or m < SHARED_HEAD_MIN or m <= meet[slot]:
            return None
        held = self.slot_held[best]
        owner = self.slot_owner.get(best)
        if owner is not None and owner != session:
            return None   # another session's conversation: kept, by design
        if self.slot_busy[best]:
            why = "it is busy"
        elif m < held and best not in turns:
            why = f"the prompt parts from it at token {m} of {held} and no turn checkpoint of it ends there"
        else:
            why = "a slot that holds less of it ranks first"
        return (f"slot {slot} takes a prompt of {size} tokens (holds {meet[slot]} of it); slot {best} holds {m} of "
                f"them ({held} held) but is not continued: {why}")

    def note_slot_choice(self, slot: int, meet: list[int], size: int, session: str | None = None, turns=()) -> None:
        line = self.slot_choice_note(slot, meet, size, session, turns)
        if line is not None:
            print(f"[server] {line}", flush=True)

    def claim_slot(self, slot: int, session: str | None, *, scope: str | None = None, no_store: bool = False) -> None:
        """Bind `slot` to `session` (caller holds slot_cv), dropping whoever held it: one slot, one owner.  A session
        keeps every slot it took: its agents' conversations may run in several at once."""
        self.slot_thread[slot] = threading.get_ident()
        new_scope = None if no_store else scope
        ss = getattr(self, "slot_scope", None)
        sp = getattr(self, "slot_prompt", None)
        old_scope = ss[slot] if (ss is not None and slot < len(ss)) else None
        if ss is not None and slot < len(ss):
            ss[slot] = new_scope
        if sp is not None and slot < len(sp) and (no_store or old_scope != new_scope):
            self._park_slot_prompt_locked(slot)
            sp[slot] = None
        if no_store:
            self.slot_owner.pop(slot, None)
            return
        if session is None:
            return
        self.slot_owner[slot] = session

    def slot_view(self) -> list[dict]:
        """Per batch slot: the thread whose request runs in it (None when idle) and the tokens it holds for the
        next turn."""
        if not self.batch:
            return []
        with self.slot_cv:
            return [{"owner": self.slot_thread[b] if self.slot_busy[b] else None, "held": self.slot_held[b]}
                    for b in range(self.batch)]
