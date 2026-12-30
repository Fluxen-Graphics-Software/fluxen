"""Headless checks for durable ownership, target conservation and verdict publication."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from agent_queue import Queue, SnapshotNeeded


class QueueTests(unittest.TestCase):
    """Exercise the persistence and ordering contracts using separate SQLite clients."""
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "checks.db"
        self.root = directory.name
        self.queue = Queue(self.path)
        self.addCleanup(self.queue.__exit__, None, None, None)

    def submit(self, *targets, root=None, context="ctx", stage="dev", kind="cargo", **kwargs):
        if stage != "dev":
            kwargs.setdefault("snapshot", "first")
        return self.queue.submit("task", root or self.root, context, stage, kind, list(targets), **kwargs)

    def claim(self, snapshot="first"):
        return self.queue.next_batch(self.root, "ctx", snapshot)

    def complete(self, batch, status="passed"):
        self.queue.seal(batch["id"])
        self.queue.finish(batch["id"], status, {"log": "run.log"})

    def test_simultaneous_submitters_share_one_attempt_and_survive_reopen(self):
        gate = threading.Barrier(3, timeout=5)

        def submit(targets):
            with Queue(self.path) as client:
                gate.wait()
                return client.submit("worker", self.root, "ctx", "dev", "cargo", targets)

        with ThreadPoolExecutor(3) as pool:
            handles = list(pool.map(submit, [["A"], ["A", "B"], ["B"]]))
        self.assertEqual(len(set(handles)), 3)
        batch = self.claim()
        self.assertCountEqual(batch["handles"], handles)
        self.assertCountEqual(batch["targets"], ["A", "B"])
        with Queue(self.path) as other:
            with self.assertRaises(ValueError):
                other.next_batch("another checkout", "ctx", "first")
        self.complete(batch)
        with Queue(self.path) as client:
            for handle in handles:
                item = client.status(handle)
                self.assertEqual(item["status"], "passed")
                self.assertEqual([a["id"] for a in item["attempts"]], [batch["id"]])
                self.assertEqual(item["attempts"][0]["result"]["log"], "run.log")
            self.assertEqual(client.pending(), [])

    def test_live_overlap_seal_boundary_and_no_completed_reuse(self):
        first = self.submit("A")
        batch = self.claim()
        second = self.submit("A", "B")
        self.queue.seal(batch["id"])
        late = self.submit("A", evidence="trace")
        later = self.submit("A")
        self.queue.finish(batch["id"], "passed", {})
        self.assertEqual(self.queue.status(first)["status"], "passed")
        self.assertEqual(self.queue.status(second)["pending"], ["B"])
        for handle in (late, later):
            self.assertEqual(self.queue.status(handle)["attempts"], [])
        self.queue.cancel(later)
        missing = self.claim()
        self.assertEqual(missing["targets"], ["B"])
        self.complete(missing)
        self.assertEqual(self.queue.status(second)["status"], "passed")
        self.complete(self.claim())
        new = self.submit("A")
        self.assertEqual(self.claim()["handles"], [new])

    def test_agreed_turn_admits_only_named_requests_and_live_overlap(self):
        first = self.submit("A")
        broad = self.submit("A", "B")
        short = self.submit("tool.py", kind="python", stage="measure")
        self.assertEqual(self.queue.next_kind(self.root, "ctx", only=[short]), "python")
        batch = self.queue.next_batch(self.root, "ctx", "one", only=[first])
        self.assertEqual(batch["targets"], ["A"])
        late = self.submit("A")
        self.complete(batch)
        self.assertEqual(self.queue.status(late)["status"], "passed")
        self.assertEqual(self.queue.status(broad)["status"], "pending")
        self.assertIsNone(self.queue.next_kind(self.root, "ctx", only=[first]))

    def test_small_tools_start_before_broad_work_without_starving_it(self):
        final = self.submit(stage="final", kind="make")
        for i in range(5):
            quick = self.submit("tests/scripts/test_agent_queue.py", kind="python")
            batch = self.claim()
            self.assertEqual(batch["handles"], [quick if i < 4 else final])
            self.complete(batch)
        self.assertEqual(self.queue.state(final), "passed")
        self.assertEqual(self.queue.state(quick), "pending")

    def test_build_options_are_part_of_the_batch_contract(self):
        first = self.submit("A", "B")
        broad = self.submit("B", "C", kind="cargo-keep-going")
        batch = self.claim()
        self.assertEqual(batch["handles"], [first])
        added = self.submit("A", "C", kind="cargo-keep-going")
        self.assertEqual(self.queue.state(added), "pending")
        self.complete(batch)
        next_batch = self.claim()
        self.assertEqual(next_batch["handles"], [broad, added])
        self.assertCountEqual(next_batch["targets"], ["A", "B", "C"])

    def test_stale_partial_pass_replans_entire_scope(self):
        self.submit("A")
        batch = self.claim()
        joined = self.submit("A", "B")
        self.complete(batch)
        rerun = self.claim("second")
        self.assertEqual(rerun["targets"], ["A", "B"])
        self.complete(rerun, "changed")
        status = self.queue.status(joined)
        self.assertEqual(status["status"], "changed")
        self.assertEqual(status["pending"], ["A", "B"])
        self.assertEqual([a["snapshot"] for a in status["attempts"]], ["first", "second"])

    def test_failure_does_not_drop_unstarted_targets_or_turn_green(self):
        self.submit("A")
        batch = self.claim()
        joined = self.submit("A", "B")
        self.complete(batch, "failed")
        self.assertEqual(self.queue.status(joined)["pending"], ["B"])
        rest = self.claim()
        self.assertEqual(rest["targets"], ["B"])
        self.complete(rest)
        result = self.queue.status(joined)
        self.assertEqual(result["status"], "failed")
        self.assertEqual([a["status"] for a in result["attempts"]], ["failed", "passed"])

    def test_incompatible_requests_keep_their_own_execution(self):
        base = self.submit("A")
        batch = self.claim()
        other_root = self.submit("A", root=self.root + "-other")
        other_env = self.submit("A", context="other")
        extra = self.submit("A", evidence="trace")
        isolated = [self.submit("A", stage=s) for s in ("red", "green", "strict", "measure", "measure", "probe", "final")]
        self.complete(batch)
        self.assertEqual(self.queue.status(base)["status"], "passed")
        for _ in range(len(isolated) + 1):
            attempt = self.claim()
            self.assertEqual(len(attempt["handles"]), 1)
            self.complete(attempt)
        for handle in [extra, *isolated]:
            self.assertEqual(self.queue.status(handle)["status"], "passed")
        self.assertIsNone(self.claim())
        self.assertCountEqual([r["id"] for r in self.queue.pending()], [other_root, other_env])
        self.assertTrue(all(r["waiting_for"] for r in self.queue.pending()))

    def test_non_target_arguments_keep_order_multiplicity_and_empty_scope(self):
        for args in (["x", "y", "x"], ["x", "y", "x"], []):
            self.submit(*args, kind="python")
        for args in (["x", "y", "x"], ["x", "y", "x"], []):
            self.assertEqual(self.queue.next_kind(self.root, "ctx"), "python")
            batch = self.claim({"python": "tools"})
            self.assertEqual(batch["targets"], args)
            self.assertEqual(batch["snapshot"], "tools")
            self.complete(batch)
        self.assertIsNone(self.queue.next_kind(self.root, "ctx"))

    def test_focus_priority_has_a_bound_even_after_reopening(self):
        final = self.submit(stage="final", kind="make")
        self.assertEqual(self.queue.next_kind(self.root, "ctx"), "make")
        self.submit("A")
        with self.assertRaises(SnapshotNeeded):
            self.claim({"make": "digest"})
        focus = self.claim()
        self.assertEqual(focus["targets"], ["A"])
        self.complete(focus)
        self.submit("B")
        with Queue(self.path) as owner:
            self.assertEqual(owner.next_batch(self.root, "ctx", "first")["handles"], [final])

    def test_unpinned_legacy_observations_require_resubmission_after_reopening(self):
        for stage in ("red", "strict", "final", "measure", "green", "probe"):
            handle = self.submit("A", stage=stage, snapshot=None)
            with Queue(self.path) as owner:
                self.assertIsNone(owner.next_batch(self.root, "ctx", "first"))
            receipt = self.queue.status(handle)
            self.assertEqual(receipt["status"], "changed")
            self.assertFalse(receipt["attempts"])

    def test_changed_observation_is_not_dispatched_or_converted_to_a_later_green(self):
        red = self.submit("A", stage="red", snapshot="before")
        passing = self.submit("A", stage="green", snapshot="after")
        self.assertEqual(self.claim("after")["handles"], [passing])
        receipt = self.queue.status(red)
        self.assertEqual((receipt["status"], receipt["snapshot"], receipt["attempts"]),
                         ("changed", "before", []))

    def test_cancellation_requires_the_atomic_sender_even_without_session_registration(self):
        request = self.submit("A", sender="alice")
        with self.assertRaises(ValueError):
            self.queue.cancel(request, sender="bob")
        self.assertEqual(self.queue.status(request)["status"], "pending")
        self.queue._db.execute("DELETE FROM senders WHERE request=?", (request,))
        for author in ("alice", "bob", "", None):
            with self.assertRaises(ValueError):
                self.queue.cancel(request, sender=author)
        self.assertEqual(self.queue.status(request)["status"], "pending")

    def test_cancel_is_per_subscriber_and_cannot_rewrite_completed_work(self):
        original = self.submit("A")
        batch = self.claim()
        shared = self.submit("A", "B")
        self.queue.cancel(original)
        self.complete(batch)
        self.assertEqual(self.queue.status(original)["status"], "cancelled")
        self.assertEqual(self.queue.prune(time.time() + 1), [])
        rest = self.claim()
        self.complete(rest)
        with self.assertRaises(ValueError):
            self.queue.cancel(shared)
        self.assertCountEqual(self.queue.prune(time.time() + 1), [batch["id"], rest["id"]])
        with self.assertRaises(ValueError):
            self.queue.status(shared)

    def test_recovery_before_and_after_seal_never_replaces_publication(self):
        for sealed in (False, True):
            handle = self.submit("A")
            attempt = self.claim()["id"]
            if sealed:
                self.queue.seal(attempt)
            with Queue(self.path) as owner:
                self.assertEqual(owner.recover(), attempt)
                self.assertIsNone(owner.recover())
            with self.assertRaises(ValueError):
                self.queue.finish(attempt, "passed", {})
            self.assertEqual(self.queue.prune(time.time() + 1), [])
            item = self.queue.status(handle)
            self.assertEqual(item["status"], "interrupted")
            self.assertEqual(item["pending"], ["A"])

    def test_illegal_and_unserializable_transitions_roll_back(self):
        handle = self.submit("A")
        attempt = self.claim()["id"]
        with self.assertRaises(ValueError):
            self.queue.finish(attempt, "passed", {})
        self.queue.seal(attempt)
        with self.assertRaises(ValueError):
            self.queue.seal(attempt)
        with self.assertRaises(ValueError):
            self.queue.finish(attempt, "invalid", {})
        with self.assertRaises(TypeError):
            self.queue.finish(attempt, "passed", {"bad": object()})
        self.assertEqual(self.queue.status(handle)["attempts"][0]["status"], "sealed")
        self.queue.finish(attempt, "failed", {})
        with self.assertRaises(ValueError):
            self.queue.finish(attempt, "passed", {})
        self.assertEqual(self.queue.status(handle)["status"], "failed")

    def test_retry_needs_reason_only_for_identical_development_inputs(self):
        self.submit("A", "B")
        batch = self.claim()
        self.complete(batch, "failed")
        retry = self.submit("B", reason=" ")
        self.assertIsNone(self.claim())
        result = self.queue.status(retry)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["attempts"][0]["result"]["previous"], batch["id"])
        self.assertEqual(self.queue.latest(self.root, "ctx", "cargo")["id"], batch["id"])
        self.submit("A", stage="green")
        self.complete(self.claim())
        self.submit("A", reason="Check intermittent fixture initialization")
        self.complete(self.claim())
        self.submit("A")
        self.complete(self.claim())
        self.submit("B")
        self.complete(self.claim("second"))

    def test_retry_block_does_not_consume_a_different_kind(self):
        self.submit("A")
        self.complete(self.claim(), "failed")
        retry = self.submit("A")
        other = self.submit(kind="python")
        with self.assertRaises(SnapshotNeeded):
            self.claim({"cargo": "first"})
        self.assertEqual(self.queue.status(retry)["status"], "blocked")
        self.assertEqual(self.claim({"python": "second"})["handles"], [other])

    def test_retry_of_failed_target_cannot_mask_new_scope_or_lose_failure_link(self):
        self.submit("A")
        failed = self.claim()
        self.complete(failed, "failed")
        combined = self.submit("A", "B")
        fresh = self.submit("B")
        batch = self.claim()
        self.assertEqual(batch["targets"], ["B"])
        self.complete(batch)
        self.assertEqual(self.queue.status(fresh)["status"], "passed")
        self.assertEqual(self.queue.status(combined)["pending"], ["A"])
        self.assertIsNone(self.claim())
        self.assertEqual(self.queue.prune(time.time() + 1), [])
        item = self.queue.status(combined)
        self.assertEqual(item["status"], "blocked")
        self.assertEqual(item["attempts"][-1]["result"]["previous"], failed["id"])
        self.queue.cancel(combined)
        self.assertCountEqual(self.queue.prune(time.time() + 1),
                              [failed["id"], batch["id"], item["attempts"][-1]["id"]])

    def test_changed_and_interrupted_work_remains_actionable_until_withdrawn(self):
        for outcome in ("changed", "interrupted"):
            self.submit("A")
            first = self.claim()
            handle = self.submit("A", "B")
            self.complete(first)
            batch = self.claim()
            self.assertEqual(batch["targets"], ["B"])
            self.complete(batch, outcome)
            self.assertEqual(self.queue.prune(time.time() + 1), [])
            remaining, = self.queue.pending()
            self.assertEqual(remaining["status"], outcome)
            self.assertEqual(remaining["pending"], ["A", "B"])
            self.assertIn("Resubmit", remaining["waiting_for"])
            self.queue.cancel(handle)
            self.assertCountEqual(self.queue.prune(time.time() + 1), [first["id"], batch["id"]])


if __name__ == "__main__":
    unittest.main()
