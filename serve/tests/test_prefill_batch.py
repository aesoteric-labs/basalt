"""Coalesced multi-prompt prefill batching (BGENM) through ProcessEngine and a fake engine."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from serve.engine.batch_admit import is_coalesce_eligible
from serve.engine.process import ProcessEngine


# Fake engine speaking INFO prefill_batch=CAP, PROMPTI, PMATCH, PFREE, BGEN, BGENI, BGENM, BADM, BWAIT, BERR, BT, BDONE.
FAKE_BGENM = r'''import queue, sys, threading, time
_out = threading.Lock()
def send(line):
    with _out:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
args = sys.argv[1:]
def arg(name, default):
    return args[args.index(name) + 1] if name in args else default
slots = int(arg("--max-running", "4"))
cap = int(arg("--prefill-batch", "4096"))
log_path = arg("--log", "")
bwait_tag = arg("--bwait-tag", "")
berr_tag = arg("--berr-tag", "")
slow_bgenm = float(arg("--slow-bgenm", "0"))
step = float(arg("--step", "0.015"))
log = open(log_path, "a") if log_path else None
def note(msg):
    if log:
        log.write(msg + "\n")
        log.flush()

lines = queue.Queue()
stop_ev = threading.Event()
prompts = {}
hseq = 0
def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        l = raw.decode().strip()
        if l == "STOP":
            stop_ev.set()
            note("STOP")
            continue
        if l.startswith("PROMPTI"):
            w = l.split()
            ids = [int(x) for x in w[-1].split(",")] if len(w) > 1 and w[-1] != "img" else []
            global hseq
            hseq += 1
            prompts[hseq] = ids
            send(f"PROMPT {hseq} {len(ids)}")
            continue
        lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
send(f"INFO engine=0.0.1 batch_slots={slots} slot_cache=1 slot0_solo=1 solo_any_slot=1 continuous=1 prefill_batch={cap}")
send("READY 16384 stop")

active = {}
held_slot = {}
stopped = set()
bwait_used = False

def reply_for(ids):
    txt = bytes(x & 255 for x in ids).decode("latin1")
    if "SLOW" in txt:
        return list(b"slow-reply-0123456789") + [257]
    tag = txt.split(":", 1)[0] if ":" in txt else "ok"
    return list(f"ans:{tag}".encode("latin1")) + [257]

def window():
    for b in sorted(list(active)):
        left, mn, prod, pids = active[b]
        t = left.pop(0) if left else 257
        prod += 1
        send(f"BT {b} {t}")
        if t == 257 or prod >= mn or b in stopped:
            fin = "cancel" if b in stopped else ("stop" if t == 257 else "length")
            stopped.discard(b)
            send(f"BDONE {b} {prod} {fin} 1.0 0 0 1")
            held_slot[b] = pids
            del active[b]
        else:
            active[b] = [left, mn, prod, pids]

def resolve_ids(tok):
    if tok.startswith("#"):
        hh, _, more = tok[1:].partition("+")
        ids = list(prompts[int(hh)])
        if more:
            ids.extend(int(x) for x in more.split(",") if x)
        return ids
    return [int(x) for x in tok.split(",") if x]

while True:
    try:
        line = lines.get(timeout=step if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if not line:
        window()
        continue
    if line == "STATS" or line.startswith("BYIELD "):
        continue
    if line.startswith("PFREE "):
        prompts.pop(int(line.split()[1]), None)
        continue
    if line.startswith("PMATCH "):
        w = line.split()
        hh = int(w[1])
        pairs = " ".join(f"0:{len(held_slot.get(b, []))}" for b in range(slots))
        send(f"PMATCH {hh} {pairs}")
        continue
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            stopped.add(b)
            note(f"BSTOP {b}")
        continue
    if line.startswith("BGENM "):
        m = int(line.split()[1])
        sub = []
        for _ in range(m):
            sub.append(lines.get())
        note(f"BGENM {m} " + " | ".join(sub))
        stop_ev.clear()
        if slow_bgenm > 0:
            t_end = time.monotonic() + slow_bgenm
            while time.monotonic() < t_end and not stop_ev.is_set():
                send("PL 10 100 5 2000.0")
                time.sleep(0.02)
        seen_in_bgenm = []
        for s in sub:
            f = s.split()
            b = int(f[1])
            mn = int(f[2])
            ids = resolve_ids(f[-1])
            txt = bytes(x & 255 for x in ids).decode("latin1")
            if stop_ev.is_set():
                send(f"RESUME 0 {len(ids)} {mn}")
                send(f"DONE 0 {len(ids)} 1.0 0.0 cancel 0 0 0 0 0 0 0 0.0 0 0 0 1.0")
                send(f"BADM {b} 0")
                continue
            if berr_tag and berr_tag in txt:
                send(f"BERR {b} context_overflow prompt={len(ids)} max_new={mn} context=16384 slot={b}: too long")
                continue
            if bwait_tag and bwait_tag in txt and not bwait_used:
                bwait_used = True
                note(f"BWAIT {b}")
                send(f"BWAIT {b}")
                continue
            scope = ""
            no_store = False
            for tok in f[3:-1]:
                if tok.startswith("scope="):
                    scope = tok[6:]
                elif tok == "no_store=1":
                    no_store = True
            # Mirror single-flight prefix join inside BGENM: followers sharing >=256 tokens with an earlier
            # member in the same scope (and neither no_store) report REUSED for the shared prefix.
            reused = 0
            if not no_store:
                for prev_ids, prev_scope, prev_no_store in seen_in_bgenm:
                    if prev_no_store or prev_scope != scope:
                        continue
                    lim = min(len(ids) - 1, len(prev_ids) - 1)
                    k = 0
                    while k < lim and ids[k] == prev_ids[k]:
                        k += 1
                    if k >= 256 and k > reused:
                        reused = k
            seen_in_bgenm.append((ids, scope, no_store))
            active[b] = [reply_for(ids), mn, 0, ids]
            send(f"RESUME {reused} {len(ids)} {mn}")
            send(f"REUSED {reused}")
            send(f"DONE 0 {len(ids)} 2.0 0.0 length 0 0 {reused} 0 0 0 0 0.0 {len(ids) - reused} 0 0 2.0")
            send(f"BADM {b} 2")
        continue
    if line.startswith(("BGEN ", "BGENI ")):
        f = line.split()
        b = int(f[1])
        mn = int(f[2])
        ids = resolve_ids(f[-1])
        note(f"{f[0]} {b} {len(ids)}")
        txt = bytes(x & 255 for x in ids).decode("latin1")
        if "HOLDCTL" in txt:
            time.sleep(0.15)
        active[b] = [reply_for(ids), mn, 0, ids]
        send(f"RESUME 0 {len(ids)} {mn}")
        send(f"REUSED 0")
        send(f"DONE 0 {len(ids)} 1.0 0.0 length 0 0 0 0 0 0 0 0.0 {len(ids)} 0 0 1.0")
        send(f"BADM {b} 2")
        continue
'''


class PrefillBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = Path(self.tmp.name) / "fake_bgenm.py"
        self.script.write_text(FAKE_BGENM, encoding="utf-8")
        self.log = Path(self.tmp.name) / "ops.log"
        self.engine = None

    def tearDown(self):
        if self.engine is not None:
            self.engine.close()
        self.tmp.cleanup()

    def start(self, *extra_args, slots=4, cap=4096):
        wrapper = Path(self.tmp.name) / "run_fake.py"
        wrapper.write_text(
            f"#!{sys.executable}\nimport os, sys\n"
            f"os.execv({sys.executable!r}, [{sys.executable!r}, {str(self.script)!r}, *sys.argv[1:]])\n",
            encoding="utf-8",
        )
        os.chmod(wrapper, 0o755)
        args = ["--max-running", str(slots), "--prefill-batch", str(cap), "--log", str(self.log), *extra_args]
        self.engine = ProcessEngine(str(wrapper), args)
        self.assertEqual(self.engine.info.get("prefill_batch"), cap)

    def run_req(self, text: str, *, max_new=32, sampling=None, cancel=None, embeddings=None):
        ids = list(text.encode("latin1"))
        ev = cancel if cancel is not None else threading.Event()
        toks = [t for t in self.engine.generate(ids, max_new, sampling or {}, ev, embeddings=embeddings) if t is not None]
        if toks and toks[-1] == 257:
            toks = toks[:-1]
        return bytes(toks).decode("latin1")

    def log_lines(self):
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def test_single_prompt_passthrough_uses_bgen_not_bgenm(self):
        self.start()
        ans = self.run_req("solo:hello")
        self.assertEqual(ans, "ans:solo")
        lines = self.log_lines()
        self.assertTrue(any(l.startswith("BGEN ") for l in lines), lines)
        self.assertFalse(any(l.startswith("BGENM ") for l in lines), lines)

    def test_waiting_text_prompts_coalesce_into_single_bgenm(self):
        self.start()
        out = {}
        # Hold ctl briefly with a blocker so two waiting text prompts queue together.
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t1 = threading.Thread(target=lambda: out.setdefault("a", self.run_req("alpha:" + "a" * 40)))
        t2 = threading.Thread(target=lambda: out.setdefault("b", self.run_req("beta:" + "b" * 50)))
        t1.start()
        t2.start()
        for t in (t0, t1, t2):
            t.join(15)
        self.assertEqual(out["a"], "ans:alpha")
        self.assertEqual(out["b"], "ans:beta")
        bgenm = [l for l in self.log_lines() if l.startswith("BGENM ")]
        self.assertEqual(len(bgenm), 1, self.log_lines())
        self.assertTrue(bgenm[0].startswith("BGENM 2 "), bgenm)
        self.assertFalse(any(self.engine.slot_busy))

    def test_multimodal_excluded_from_bgenm_while_text_coalesces(self):
        self.start()
        emb = Path(self.tmp.name) / "img.bin"
        emb.write_bytes(b"fake")
        out = {}
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t_img = threading.Thread(target=lambda: out.setdefault("img", self.run_req("pic:hello", embeddings=str(emb))))
        t_a = threading.Thread(target=lambda: out.setdefault("a", self.run_req("txt1:" + "x" * 20)))
        t_b = threading.Thread(target=lambda: out.setdefault("b", self.run_req("txt2:" + "y" * 20)))
        t_a.start()
        t_img.start()
        t_b.start()
        for t in (t0, t_img, t_a, t_b):
            t.join(15)
        self.assertEqual(out["img"], "ans:pic")
        self.assertEqual(out["a"], "ans:txt1")
        self.assertEqual(out["b"], "ans:txt2")
        lines = self.log_lines()
        self.assertTrue(any(l.startswith("BGENI ") for l in lines), lines)
        bgenm = [l for l in lines if l.startswith("BGENM ")]
        self.assertEqual(len(bgenm), 1, lines)
        self.assertNotIn("BGENI", bgenm[0])

    def test_cap_bound_excludes_oversized_prompt_from_coalescing(self):
        self.start(cap=100)
        out = {}
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t_a = threading.Thread(target=lambda: out.setdefault("a", self.run_req("s1:" + "a" * 40)))
        t_big = threading.Thread(target=lambda: out.setdefault("big", self.run_req("big:" + "z" * 140)))
        t_b = threading.Thread(target=lambda: out.setdefault("b", self.run_req("s2:" + "b" * 40)))
        t_a.start()
        t_big.start()
        t_b.start()
        for t in (t0, t_a, t_big, t_b):
            t.join(15)
        self.assertEqual(out["a"], "ans:s1")
        self.assertEqual(out["b"], "ans:s2")
        self.assertEqual(out["big"], "ans:big")
        bgenm = [l for l in self.log_lines() if l.startswith("BGENM ")]
        self.assertEqual(len(bgenm), 1, self.log_lines())
        self.assertTrue(bgenm[0].startswith("BGENM 2 "), bgenm)

    def test_bwait_of_one_segment_does_not_abort_sibling(self):
        self.start("--bwait-tag", "WAITME")
        out = {}
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t1 = threading.Thread(target=lambda: out.setdefault("ok", self.run_req("good:" + "g" * 20)))
        t2 = threading.Thread(target=lambda: out.setdefault("w", self.run_req("WAITME:" + "w" * 20)))
        t1.start()
        t2.start()
        for t in (t0, t1, t2):
            t.join(15)
        self.assertEqual(out["ok"], "ans:good")
        self.assertEqual(out["w"], "ans:WAITME")
        lines = self.log_lines()
        self.assertTrue(any(l.startswith("BGENM 2 ") for l in lines), lines)
        self.assertTrue(any(l.startswith("BWAIT ") for l in lines), lines)
        self.assertFalse(any(self.engine.slot_busy))

    def test_berr_of_one_segment_isolates_error_from_sibling(self):
        self.start("--berr-tag", "BADREQ")
        out = {}
        errs = {}
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t1 = threading.Thread(target=lambda: out.setdefault("ok", self.run_req("good:" + "g" * 20)))

        def run_bad():
            try:
                out["bad"] = self.run_req("BADREQ:" + "x" * 20)
            except Exception as e:
                errs["bad"] = e

        t2 = threading.Thread(target=run_bad)
        t1.start()
        t2.start()
        for t in (t0, t1, t2):
            t.join(15)
        self.assertEqual(out["ok"], "ans:good")
        self.assertIn("bad", errs)
        self.assertFalse(any(self.engine.slot_busy))

    def test_single_member_cancel_does_not_stop_sibling_all_cancel_sends_stop(self):
        self.start("--slow-bgenm", "0.25")
        out = {}
        c1, c2 = threading.Event(), threading.Event()
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t1 = threading.Thread(target=lambda: out.setdefault("a", self.run_req("keep:" + "a" * 20, cancel=c1)))
        t2 = threading.Thread(target=lambda: out.setdefault("b", self.run_req("drop:" + "b" * 20, cancel=c2)))
        t1.start()
        t2.start()
        time.sleep(0.22)   # BGENM 2 is now in flight
        c2.set()           # cancel ONLY follower 2
        for t in (t0, t1, t2):
            t.join(15)
        self.assertEqual(out["a"], "ans:keep")
        lines = self.log_lines()
        self.assertTrue(any(l.startswith("BGENM 2 ") for l in lines), lines)
        self.assertFalse(any(l == "STOP" for l in lines), lines)
        self.assertFalse(any(self.engine.slot_busy))

        # Now cancel BOTH members while BGENM is in flight -> STOP is sent and both exit cleanly.
        c3, c4 = threading.Event(), threading.Event()
        t0b = threading.Thread(target=lambda: self.run_req("HOLDCTL:y"))
        t0b.start()
        time.sleep(0.03)
        t3 = threading.Thread(target=lambda: self.run_req("both1:" + "c" * 20, cancel=c3))
        t4 = threading.Thread(target=lambda: self.run_req("both2:" + "d" * 20, cancel=c4))
        t3.start()
        t4.start()
        time.sleep(0.22)
        c3.set()
        c4.set()
        for t in (t0b, t3, t4):
            t.join(15)
        self.assertTrue(any(l == "STOP" for l in self.log_lines()), self.log_lines())
        self.assertFalse(any(self.engine.slot_busy))

    def test_scope_and_no_store_isolation_in_bgenm(self):
        self.start()
        out = {}
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        scope_tok = "a" * 32
        t1 = threading.Thread(
            target=lambda: out.setdefault("s1", self.run_req("t1:" + "a" * 20, sampling={"_basalt_cache_scope": scope_tok}))
        )
        t2 = threading.Thread(
            target=lambda: out.setdefault("s2", self.run_req("t2:" + "b" * 20, sampling={"_basalt_cache_no_store": True}))
        )
        t1.start()
        t2.start()
        for t in (t0, t1, t2):
            t.join(15)
        self.assertEqual(out["s1"], "ans:t1")
        self.assertEqual(out["s2"], "ans:t2")
        bgenm = [l for l in self.log_lines() if l.startswith("BGENM 2 ")]
        self.assertEqual(len(bgenm), 1, self.log_lines())
        self.assertIn(f"scope={scope_tok}", bgenm[0])
        self.assertIn("no_store=1", bgenm[0])

    def test_bgenm_coalesces_while_active_decoders_running(self):
        self.start(slots=6)
        out = {}
        # Start two active slow decoders first, then admit a coalesced BGENM pair behind a brief ctl hold.
        td1 = threading.Thread(target=lambda: out.setdefault("d1", self.run_req("SLOW:one", max_new=16)))
        td2 = threading.Thread(target=lambda: out.setdefault("d2", self.run_req("SLOW:two", max_new=16)))
        td1.start()
        td2.start()
        time.sleep(0.05)
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t1 = threading.Thread(target=lambda: out.setdefault("a", self.run_req("mix1:" + "a" * 30)))
        t2 = threading.Thread(target=lambda: out.setdefault("b", self.run_req("mix2:" + "b" * 30)))
        t1.start()
        t2.start()
        for t in (td1, td2, t0, t1, t2):
            t.join(15)
        self.assertTrue(out["d1"].startswith("slow-reply-"))
        self.assertTrue(out["d2"].startswith("slow-reply-"))
        self.assertEqual(out["a"], "ans:mix1")
        self.assertEqual(out["b"], "ans:mix2")
        lines = self.log_lines()
        mix_bgenm = [l for l in lines if l.startswith("BGENM 2 ") and " 32 " in l]
        self.assertEqual(len(mix_bgenm), 1, lines)
        self.assertFalse(any(self.engine.slot_busy))

    def test_single_flight_prefix_join_reused_accounting_and_scope_isolation(self):
        self.start(slots=6, cap=4096)
        shared_prefix = "SYS:" + "p" * 300
        scope_a = "a" * 32
        scope_b = "b" * 32
        out = {}
        reused = {}

        def run_with_reused(key, text, sampling):
            out[key] = self.run_req(text, sampling=sampling)
            reused[key] = int((self.engine.last or {}).get("reused", -1))

        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t1 = threading.Thread(target=run_with_reused, args=("a1", shared_prefix + "q1", {"_basalt_cache_scope": scope_a}))
        t2 = threading.Thread(target=run_with_reused, args=("a2", shared_prefix + "q2", {"_basalt_cache_scope": scope_a}))
        t3 = threading.Thread(target=run_with_reused, args=("b1", shared_prefix + "q3", {"_basalt_cache_scope": scope_b}))
        t4 = threading.Thread(target=run_with_reused, args=("ns", shared_prefix + "q4", {"_basalt_cache_scope": scope_a, "_basalt_cache_no_store": True}))
        for t in (t1, t2, t3, t4):
            t.start()
        for t in (t0, t1, t2, t3, t4):
            t.join(15)
        for k in ("a1", "a2", "b1", "ns"):
            self.assertEqual(out[k], "ans:SYS")
        bgenm = [l for l in self.log_lines() if l.startswith("BGENM 4 ")]
        self.assertEqual(len(bgenm), 1, self.log_lines())
        self.assertEqual(reused["b1"], 0)
        self.assertEqual(reused["ns"], 0)
        self.assertGreaterEqual(max(reused["a1"], reused["a2"]), 304)
        self.assertEqual(min(reused["a1"], reused["a2"]), 0)
        self.assertFalse(any(self.engine.slot_busy))

    def test_eligibility_guard_helper(self):
        self.assertTrue(is_coalesce_eligible(None, [], " temperature=0.7", 4096, 4))
        self.assertFalse(is_coalesce_eligible("img.bin", [], "", 4096, 4))
        self.assertFalse(is_coalesce_eligible(None, [1, 2], "", 4096, 4))
        self.assertFalse(is_coalesce_eligible(None, [], " ppl=0", 4096, 4))
        self.assertFalse(is_coalesce_eligible(None, [], " score=10", 4096, 4))
        self.assertFalse(is_coalesce_eligible(None, [], "", 0, 4))
        self.assertFalse(is_coalesce_eligible(None, [], "", 4096, 1))

    def test_expanded_prefill_batch_cap_coalesces_wide_prompts(self):
        self.start(cap=8192)
        out = {}
        t0 = threading.Thread(target=lambda: out.setdefault("h", self.run_req("HOLDCTL:x")))
        t0.start()
        time.sleep(0.03)
        t1 = threading.Thread(target=lambda: out.setdefault("a", self.run_req("wide1:" + "a" * 3000)))
        t2 = threading.Thread(target=lambda: out.setdefault("b", self.run_req("wide2:" + "b" * 3000)))
        t1.start()
        t2.start()
        for t in (t0, t1, t2):
            t.join(15)
        self.assertEqual(out["a"], "ans:wide1")
        self.assertEqual(out["b"], "ans:wide2")
        bgenm = [l for l in self.log_lines() if l.startswith("BGENM 2 ")]
        self.assertEqual(len(bgenm), 1, self.log_lines())
        self.assertFalse(any(self.engine.slot_busy))


if __name__ == "__main__":
    unittest.main()
