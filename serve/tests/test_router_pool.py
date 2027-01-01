"""Tests for heterogeneous EWMA speed-aware routing, 64-token chained prefix index, unclaim(), and dead-replica filtering."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.router_pool import (CHAIN_BLOCK_TOKENS, ChainedPrefixIndex, ReplicaSpeedTracker,
                               chained_block_hashes, healthy_pool_replicas)
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class FakeReplicaEngine:
    takes_text = False

    def __init__(self, tok, name: str, batch: int = 4) -> None:
        self.name = name
        self.batch = batch
        self.up = True
        self.asleep = False
        self.unloaded = False
        self.max_context = 8192
        self.info = {}
        self.last = {}
        self.progress = None
        self.load_status = {}
        self.reply = MockEngine(tok, f"ok from {name}", max_context=8192)
        self.clear_calls = 0

    def alive(self) -> bool:
        return self.up

    def restart(self, tries: int = 3) -> None:
        self.up, self.unloaded = True, False

    def unload(self) -> None:
        self.up, self.unloaded = False, True

    def clear_cache(self) -> dict:
        self.clear_calls += 1
        return {"conversations": 1, "ram_mib": 10, "disk_conversations": 0, "disk_mib": 0}


class ChainedPrefixIndexTests(unittest.TestCase):
    def test_64_token_chained_blocks_beyond_4096_chars(self):
        # Build a 200-token shared prefix (> 5000 chars, beyond the old 4096-char cap) that diverges only at token 195.
        shared_tokens = [f"token_{i:04d}_padding_segment " for i in range(192)]
        shared_prefix = "".join(shared_tokens)
        self.assertGreater(len(shared_prefix), 4096)

        idx = ChainedPrefixIndex(max_per_replica=8, block_tokens=CHAIN_BLOCK_TOKENS)
        idx.claim("r0", shared_prefix + "alpha " * 70)
        idx.claim("r1", "".join(shared_tokens[:64]) + "beta " * 140)

        # Query matches 3 full 64-token blocks (192 tokens) on r0 vs 1 block (64 tokens) on r1.
        query = shared_prefix + "gamma " * 10
        s0 = idx.match_score("r0", query)
        s1 = idx.match_score("r1", query)
        self.assertEqual(s0[0], 192)
        self.assertEqual(s1[0], 64)
        self.assertGreater(s0, s1)

    def test_chained_block_hashes_support_token_ids_and_chaining(self):
        ids_a = list(range(128))
        ids_b = list(range(64)) + [999] + list(range(65, 128))
        ids_c = [888] + list(range(1, 128))
        ha = chained_block_hashes(ids_a, 64)
        hb = chained_block_hashes(ids_b, 64)
        hc = chained_block_hashes(ids_c, 64)
        self.assertEqual(len(ha), 2)
        # Same first block, different second block
        self.assertEqual(ha[0], hb[0])
        self.assertNotEqual(ha[1], hb[1])
        # Different first block changes second block hash even though block 1 tokens match (chaining!)
        self.assertNotEqual(ha[0], hc[0])
        self.assertNotEqual(ha[1], hc[1])

    def test_unclaim_removes_stale_entries_and_lru_eviction_cleans_blocks(self):
        idx = ChainedPrefixIndex(max_per_replica=2, block_tokens=64)
        p1 = " ".join(f"a{i}" for i in range(70))
        p2 = " ".join(f"b{i}" for i in range(70))
        p3 = " ".join(f"c{i}" for i in range(70))

        idx.claim("r0", p1)
        idx.claim("r0", p2)
        self.assertEqual(idx.match_score("r0", p1)[0], 64)
        # Claiming p3 evicts p1 from LRU and cleans up its chained block bucket.
        idx.claim("r0", p3)
        self.assertEqual(idx.match_score("r0", p1), (0, 0))
        self.assertEqual(idx.match_score("r0", p2)[0], 64)
        self.assertEqual(idx.match_score("r0", p3)[0], 64)

        # Single-prefix unclaim removes p2 only.
        self.assertEqual(idx.unclaim("r0", p2), 1)
        self.assertEqual(idx.match_score("r0", p2), (0, 0))
        self.assertEqual(idx.match_score("r0", p3)[0], 64)

        # Whole-replica unclaim removes everything remaining.
        self.assertEqual(idx.unclaim("r0"), 1)
        self.assertEqual(idx.match_score("r0", p3), (0, 0))
        self.assertEqual(idx._blocks, {})


class ReplicaSpeedAndDeadFilterTests(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(TEMPLATE)
        self.e0 = FakeReplicaEngine(tok, "fast", batch=4)
        self.e1 = FakeReplicaEngine(tok, "slow", batch=4)
        self.r0 = Service(self.e0, tok, tpl, model_name="M")
        self.r1 = Service(self.e1, tok, tpl, model_name="M")
        self.r0.gpu_index, self.r1.gpu_index = 0, 1
        self.r0.gpu_indices, self.r1.gpu_indices = [0], [1]
        self.r1.share_model_state(self.r0)
        self.router = Router([self.r0], pools={self.r0: [self.r0, self.r1]})
        self.router.active[self.r0] = None

    def tearDown(self):
        self.router.stop()

    def test_ewma_speed_tracker_prefers_faster_replica_and_balances_heterogeneous_pool(self):
        tracker = ReplicaSpeedTracker(alpha=0.5)
        # Before observations: equal slots yield equal load key.
        self.assertEqual(tracker.load_key(self.r0, 0, 4, (self.r0, self.r1)),
                         tracker.load_key(self.r1, 0, 4, (self.r0, self.r1)))
        # Record 120 tok/s on r0 and 40 tok/s on r1 (3:1 speed ratio).
        tracker.record(self.r0, 120.0)
        tracker.record(self.r1, 40.0)
        # Idle tie goes to faster replica.
        self.assertLess(tracker.load_key(self.r0, 0, 4, (self.r0, self.r1)),
                        tracker.load_key(self.r1, 0, 4, (self.r0, self.r1)))
        # Through Router: 4 concurrent requests distribute 3:1 (3 on fast r0, 1 on slow r1).
        self.router.note_replica_speed(self.r0, 120.0)
        self.router.note_replica_speed(self.r1, 40.0)
        turns = [self.router.join(self.r0, generation=True) for _ in range(4)]
        for t in turns:
            self.assertTrue(self.router.wait(t, 2))
        chosen = [t.replica for t in turns]
        self.assertEqual(chosen.count(self.r0), 3)
        self.assertEqual(chosen.count(self.r1), 1)
        for t in turns:
            self.router.leave(t)

    def test_leave_updates_ewma_speed_from_fresh_engine_last_only(self):
        t = self.router.join(self.r0, generation=True)
        self.assertTrue(self.router.wait(t, 2))
        # Replacing engine.last (as a real DONE does) records the speed.
        self.e0.last = {"generated": 100, "decode_ms": 1000.0}
        self.router.leave(t)
        self.assertAlmostEqual(self.router.speed_tracker.speed(self.r0), 100.0, places=3)

        # A cancelled/failed turn leaving the SAME stale dict object must NOT double-count speed.
        t2 = self.router.join(self.r0, generation=True)
        self.assertTrue(self.router.wait(t2, 2))
        self.router.leave(t2)
        self.assertAlmostEqual(self.router.speed_tracker.speed(self.r0), 100.0, places=3)

    def test_idle_unloaded_and_asleep_replicas_are_not_treated_as_dead(self):
        self.e0.up = False
        self.e0.unloaded = True
        live, dead = healthy_pool_replicas([self.r0, self.r1])
        self.assertEqual(live, [self.r0, self.r1])
        self.assertEqual(dead, [])
        self.e0.unloaded = False
        self.e0.asleep = True
        live, dead = healthy_pool_replicas([self.r0, self.r1])
        self.assertEqual(live, [self.r0, self.r1])
        self.assertEqual(dead, [])

    def test_dead_replica_filtered_for_load_session_and_prefix_affinity(self):
        shared = " ".join(f"tok{i}" for i in range(80))
        # Warm r0 with both a session and a long 64+ token prefix.
        t0 = self.router.join(self.r0, generation=True, session="sess-1")
        t1 = self.router.join(self.r0, generation=True, prefix=shared + " first")
        self.assertIs(t0.replica, self.r0)
        self.router.leave(t0)
        self.router.leave(t1)
        # Re-claim explicitly on r0 so we verify r0 holds the prefix before dying.
        self.router.prefix_index.claim(self.r0, shared + " first")

        # Mark r0 dead: all subsequent turns (plain, session-pinned, prefix-matched) MUST route to live r1!
        self.e0.up = False
        live, dead = healthy_pool_replicas([self.r0, self.r1])
        self.assertEqual(live, [self.r1])
        self.assertEqual(dead, [self.r0])

        t_sess = self.router.join(self.r0, generation=True, session="sess-1")
        t_pref = self.router.join(self.r0, generation=True, prefix=shared + " followup")
        self.assertIs(t_sess.replica, self.r1)
        self.assertIs(t_pref.replica, self.r1)
        # Stale prefix on dead r0 was unclaimed.
        self.assertEqual(self.router.prefix_index.match_score(self.r0, shared), (0, 0))
        self.router.leave(t_sess)
        self.router.leave(t_pref)

    def test_clear_cache_unclaims_stale_prefixes(self):
        shared = " ".join(f"word{i}" for i in range(80))
        self.router.prefix_index.claim(self.r0, shared)
        self.assertEqual(self.router.prefix_index.match_score(self.r0, shared)[0], 64)
        self.router.clear_cache()
        self.assertEqual(self.router.prefix_index.match_score(self.r0, shared), (0, 0))


if __name__ == "__main__":
    unittest.main()
