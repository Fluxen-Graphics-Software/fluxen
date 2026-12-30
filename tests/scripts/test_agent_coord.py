"""Exercise local Codex sessions, independent edit scopes and a shared test repair."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import agent_coord
import agent_queue

TEST = "tests/scripts/test_feedback.py"


class CoordinationTests(unittest.TestCase):
    """Run each simulated session with a fresh connection under a disposable account."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.home = Path(scratch.name).resolve()
        self.root = self.home / "checkout"
        self.file = self.root / TEST
        self.file.parent.mkdir(parents=True)
        (self.root / "scripts").mkdir()
        self.file.write_text("".join(f"line {i}\n" for i in range(1, 21)))
        for peer in ("alice", "bob", "carol"):
            with self.board(peer) as board:
                board.join("work-" + peer, [])

    def board(self, session, root=None):
        """Return one interaction for the named peer."""
        return agent_coord.Board(self.home, root or self.root, session)

    def test_partial_conflict_and_adjacent_ranges(self):
        with self.board("alice") as board:
            board.claim([TEST + "#L5-L10"])
        with self.board("bob") as board:
            outcome = board.claim([TEST + "#L10-L14", TEST + "#L11-L15", "scripts/new.py"])
            self.assertEqual(outcome["paths"], ["scripts/new.py", TEST + "#L11-L15"])
            self.assertEqual([x["owner"] for x in outcome["conflicts"]], ["alice"])
        with self.board("carol") as board:
            self.assertEqual(len(board.claim([TEST])["conflicts"]), 2)
            self.assertEqual(board.claim([TEST + "#L1-L4"])["conflicts"], [])
        with self.board("dave", self.home / "other") as board:
            self.assertEqual(board.join("other-work", [TEST])["conflicts"], [])

    def test_paths_relocate_after_insert_and_preserve_unaffected_edits(self):
        with self.board("alice") as board:
            board.claim([TEST + "#L4-L6"])
        self.file.write_text("new\n" * 10 + self.file.read_text())
        with self.board("bob") as board:
            self.assertTrue(board.claim([TEST + "#L14-L14"])["conflicts"])
            self.assertFalse(board.claim([TEST + "#L4-L6"])["conflicts"])
        self.file.write_text(self.file.read_text().replace("line 4\n", "new content\n"))
        with self.board("bob") as board:
            result = board.claim([TEST + "#L15-L16", "another.py"])
            self.assertIn("refreshed", result["conflicts"][0]["reason"])
            self.assertIn("another.py", result["paths"])

    def test_displaced_duplicate_conflicts_at_both_locations_until_refresh(self):
        held = TEST + "#L4-L6"
        moved = TEST + "#L7-L9"
        with self.board("alice") as board:
            self.assertEqual(board.claim([held])["paths"], [held])

        lines = self.file.read_text(encoding="utf-8").splitlines(keepends=True)
        lines[3:3] = lines[3:6]
        self.file.write_text("".join(lines), encoding="utf-8")
        contested = [held, moved, TEST + "#L3-L4", TEST + "#L9-L10"]
        available = [TEST + "#L2-L3", TEST + "#L10-L11", "scripts/independent.py"]
        with self.board("bob") as board:
            outcome = board.claim([*contested, *available])
            self.assertCountEqual([item["path"] for item in outcome["conflicts"]], contested)
            for conflict in outcome["conflicts"]:
                self.assertEqual((conflict["owner"], conflict["held"]), ("alice", held))
                self.assertIn("refresh", conflict["reason"])
            self.assertCountEqual(outcome["paths"], available)

        with self.board("alice") as board:
            self.assertEqual(board.refresh(held, moved)["paths"], [moved])
        with self.board("bob") as board:
            outcome = board.claim([held, moved])
            self.assertCountEqual(outcome["paths"], [*available, held])
            self.assertEqual([(item["path"], item["owner"]) for item in outcome["conflicts"]], [(moved, "alice")])

    def test_repeated_block_in_an_unchanged_file_keeps_its_claim_coordinates(self):
        self.file.write_text("before\nrepeated\nblock\nbetween\nrepeated\nblock\nafter\n", encoding="utf-8")
        held = TEST + "#L2-L3"
        other = TEST + "#L5-L6"
        with self.board("alice") as board:
            self.assertEqual(board.claim([held])["paths"], [held])
        with self.board("bob") as board:
            outcome = board.claim([held, other])
            self.assertEqual(outcome["paths"], [other])
            self.assertEqual([(item["path"], item["owner"]) for item in outcome["conflicts"]], [(held, "alice")])

    def test_legacy_span_replacement_invalidates_repeated_block_coordinates(self):
        self.file.write_text("before\nrepeated\nblock\nbetween\nrepeated\nblock\nafter\n", encoding="utf-8")
        held = TEST + "#L2-L3"
        other = TEST + "#L5-L6"
        with self.board("alice") as board:
            self.assertEqual(board.claim([held])["paths"], [held])
            saved = board.db.execute("SELECT opening, digest FROM spans WHERE session=? AND path=?",
                                     ("alice", held)).fetchone()
            board.db.execute("INSERT OR REPLACE INTO spans VALUES (?,?,?,?)", ("alice", held, *saved))

        available = [TEST + "#L4-L4", "scripts/independent.py"]
        with self.board("bob") as board:
            outcome = board.claim([other, *available])
            self.assertEqual([(item["path"], item["owner"]) for item in outcome["conflicts"]], [(other, "alice")])
            self.assertIn("refresh", outcome["conflicts"][0]["reason"])
            self.assertCountEqual(outcome["paths"], available)

    def test_refresh_narrows_one_claim_and_rolls_back_on_overlap(self):
        with self.board("alice") as board:
            board.claim([TEST])
            board.refresh(TEST, TEST + "#L1-L5")
        with self.board("bob") as board:
            self.assertFalse(board.claim([TEST + "#L6-L10"])["conflicts"])
        with self.assertRaises(ValueError), self.board("alice") as board:
            board.refresh(TEST + "#L1-L5", TEST + "#L1-L6")
        with self.board("carol") as board:
            self.assertEqual(board.claim([TEST + "#L5-L5"])["conflicts"][0]["owner"], "alice")

    def test_no_directories_wildcards_escape_or_expired_claims(self):
        with self.board("alice") as board:
            for name in ("scripts", "future/", "scripts/*", "../elsewhere", TEST + "#L0-L99",
                         TEST + "#L5-L4", TEST + "#L1-L40", ".secrets/example"):
                with self.assertRaises(ValueError):
                    board.claim([name])
            board.claim([TEST])
            now = board.now
        with patch("agent_coord.time.time", return_value=now + agent_coord.LEASE + 1):
            with self.board("bob") as board:
                self.assertFalse(board.join("new-work", [TEST])["conflicts"])

    def test_direct_and_group_messages_survive_reads_and_ack_is_per_recipient(self):
        with self.board("alice") as board:
            board.send("bob", "Please check the header")
            board.send("all", "Shared fixture ready")
        with self.board("bob") as board:
            self.assertEqual(len(board.status()["inbox"]), 2)
            for item in board.status()["inbox"]:
                board.ack(str(item["id"]))
        with self.board("bob") as board:
            self.assertFalse(board.status()["inbox"])
        with self.board("carol") as board:
            self.assertEqual([m["body"] for m in board.status()["inbox"]], ["Shared fixture ready"])

    def _request(self, db, stage="dev", target=TEST):
        return db.submit("demo", str(self.root), "env", stage, "python", [target], sender="alice",
                         snapshot="current" if stage != "dev" else None)

    def _finish(self, db, status):
        batch = db.next_batch(str(self.root), "env", "current")
        db.seal(batch["id"])
        db.finish(batch["id"], status, {"exit": int(status != "passed")})

    def _offer(self):
        with agent_queue.Queue(self.home / "checks.sqlite") as db:
            failed = self._request(db)
            self._finish(db, "failed")
        with self.board("alice") as board:
            return board.offer(failed, TEST + "#L3-L5", "Preserve the expected row count")

    def test_pending_repair_keeps_original_evidence_after_normal_expiry(self):
        handle = self._offer()
        with self.board("bob") as board:
            self.assertFalse(board.prune(board.now + 1))
            self.assertEqual(board.take(handle)["helper"], "bob")
            self.assertEqual(board.queue.state(handle), "failed")

    def test_repair_relocates_exact_range_after_requester_leaves(self):
        handle = self._offer()
        with self.board("alice") as board:
            board.release([])
        self.file.write_text("inserted\n" + self.file.read_text())
        with self.board("bob") as board:
            self.assertEqual(board.take(handle)["path"], TEST + "#L4-L6")
        with self.board("carol") as board:
            self.assertFalse(board.claim([TEST + "#L1-L3"])["conflicts"])

    def test_ambiguous_repair_cannot_steal_a_renewed_claim(self):
        handle = self._offer()
        old = self.file.read_text()
        self.file.write_text(old + old)
        with self.assertRaises(ValueError), self.board("bob") as board:
            board.take(handle)
        self.file.write_text("new\n" + old)
        with self.board("alice") as board:
            board.claim([TEST + "#L3-L5"])
        with self.assertRaises(ValueError), self.board("bob") as board:
            board.take(handle)
        with self.board("carol") as board:
            self.assertTrue(board.claim([TEST + "#L3-L3"])["conflicts"])
        with self.board("alice") as board:
            board.withdraw(handle)
            self.assertFalse(board.status()["repairs"])

    def test_implicit_selection_and_unrelated_file_cannot_authorize_repairs(self):
        with agent_queue.Queue(self.home / "checks.sqlite") as db:
            for request in (db.submit("demo", str(self.root), "env", "final", "make", [],
                                      sender="alice", snapshot="current"), self._request(db, target="scripts/other.py")):
                self._finish(db, "failed")
                with self.assertRaises(ValueError), self.board("alice") as board:
                    board.offer(request, TEST, "Keep asserted rows")

    def test_cargo_repair_requires_matching_integration_test_source(self):
        folder = self.root / "crates/core/tests"
        folder.mkdir(parents=True)
        source = folder / "graph.rs"
        source.write_text("before\nfirst case\nsecond case\n")
        manifest = folder.parent / "Cargo.toml"
        manifest.write_text('[package]\nname = "other"\n')
        with agent_queue.Queue(self.home / "checks.sqlite") as db:
            failed = db.submit("demo", str(self.root), "env", "dev", "integration",
                               ["fluxen-core:graph"], sender="alice")
            self._finish(db, "failed")
        span = "crates/core/tests/graph.rs#L2-L2"
        with self.board("alice") as board:
            for path in (span, "crates/core/tests/other.rs", "crates/core/Cargo.toml"):
                with self.assertRaises(ValueError):
                    board.offer(failed, path, "Keep asserted rows")
            rule = '[package]\nname = "fluxen-core"\n'
            manifest.write_text(rule)
            board.offer(failed, span, "Keep asserted rows")
        manifest.write_text(rule + "autotests = false\n")
        with self.assertRaises(ValueError), self.board("bob") as board:
            board.take(failed)
        manifest.write_text(rule)
        source.write_text("inserted\n" + source.read_text())
        with self.board("bob") as board:
            self.assertEqual(board.take(failed)["path"], "crates/core/tests/graph.rs#L3-L3")

    def test_two_sessions_one_repair_one_green_attempt(self):
        with agent_queue.Queue(self.home / "checks.sqlite") as db:
            failed = self._request(db)
            self._finish(db, "failed")
            with self.board("alice") as board:
                board.submitted("demo", failed)
                board.offer(failed, TEST, "Keep the missing-row assertion")
            with self.board("bob") as board:
                board.take(failed)
                self.assertIn(TEST, board.status()["repairs"][0]["path"])
                with self.assertRaises(ValueError):
                    db.cancel(failed, sender="bob")
            with self.assertRaises(ValueError), self.board("carol") as board:
                board.take(failed)
            with self.board("alice") as board:
                self.assertEqual(board.claim([TEST])["conflicts"][0]["owner"], "bob")
            unrelated = self._request(db, "green", "scripts/other.py")
            with self.assertRaises(ValueError), self.board("bob") as board:
                board.handback(failed, unrelated, "Wrong target")
            db.cancel(unrelated, sender="alice")
            replacement = self._request(db, "green")
            with self.board("bob") as board:
                board.handback(failed, replacement, "Fixture corrected, awaiting the coordinator")
            self._finish(db, "passed")
            self.assertIsNone(db.next_kind(str(self.root), "env"))
            self.assertEqual(len(db.status(replacement)["attempts"]), 1)
            for session in ("alice", "bob"):
                with self.board(session) as board:
                    self.assertEqual(board.status()["checks"], {failed: "failed", replacement: "passed"})

    def test_pulse_ignores_renewal_but_detects_moves_and_reanchored_content(self):
        first, next_area = TEST + "#L1-L2", TEST + "#L3-L4"
        with self.board("bob") as board:
            board.claim([first])
        with self.board("alice") as board:
            before = board.pulse()["cursor"]
        with self.board("bob") as board:
            board.db.execute("UPDATE sessions SET updated=updated-10 WHERE id='bob'")
        with self.board("alice") as board:
            self.assertEqual(board.pulse(before), {"unchanged": True})
        with self.board("bob") as board:
            board.refresh(first, next_area)
        with self.board("alice") as board:
            moved = board.pulse(before)
            self.assertEqual(moved["sessions"][1]["paths"], [next_area])
            self.assertEqual(board.pulse(before), moved)
        self.file.write_text(self.file.read_text().replace("line 3", "new line"))
        with self.board("bob") as board:
            board.refresh(next_area, next_area)
        with self.board("alice") as board:
            refreshed = board.pulse(moved["cursor"])
            self.assertNotEqual(refreshed["cursor"], moved["cursor"])
            self.assertEqual(board.pulse("invalid"), refreshed)
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='bob'")
        with self.board("alice") as board:
            expired = board.pulse(refreshed["cursor"])
            self.assertEqual([p["id"] for p in expired["sessions"]], ["alice", "carol"])

    def test_pulse_reports_partial_failure_and_cancelled_shared_attempt(self):
        with self.board("alice") as board:
            queue = board.queue
            submit = ("task", str(self.root), "env", "dev", "cargo")
            queue.submit(*submit, ["A"], sender="bob")
            self._finish(queue, "failed")
            request = queue.submit(*submit, ["A", "B"], sender="alice")
            board.watch(request)
            before = board.pulse()
            self.assertEqual(before["checks"][request], "pending")
            self._finish(queue, "failed")
            after = board.pulse(before["cursor"])
            self.assertEqual(after["checks"][request], "pending")
            entry, = after["outstanding"]
            self.assertEqual(entry["remaining"], ["A"])
            self.assertEqual((entry["failure"], entry["latest"]["status"]), ("failed", "failed"))
            self.assertNotIn("latest", board.status()["outstanding"][0])
            queue.cancel(request, sender="alice")
            shared = queue.submit(*submit, ["C"], sender="bob")
            batch = queue.next_batch(str(self.root), "env", "current")
            joined = queue.submit(*submit, ["C"], sender="alice")
            board.watch(joined)
            queue.cancel(joined, sender="alice")
            cancelled = board.pulse()
            self.assertEqual(cancelled["checks"][joined]["latest"]["status"], "running")
            queue.seal(batch["id"])
            queue.finish(batch["id"], "passed", {"exit": 0})
            final = board.pulse(cancelled["cursor"])["checks"][joined]
            self.assertEqual((final["status"], final["latest"]["status"]), ("cancelled", "passed"))
            self.assertEqual(queue.state(shared), "passed")

    def test_pulse_shortens_exact_checkout_paths_only(self):
        with self.board("dan", self.home / "other") as board:
            board.join("elsewhere", [])
        with self.board("alice") as board:
            paths = [s["root"] for s in board.pulse()["sessions"]]
            self.assertEqual(paths, [".", ".", ".", os.path.join("..", "other")])
            with patch.object(os.path, "relpath", side_effect=ValueError("different drives")):
                self.assertEqual(board.pulse()["sessions"], [
                    {k: v for k, v in peer.items() if k != "updated"} for peer in board.status()["sessions"]
                ])
            with patch.object(os.path, "relpath", return_value="."):
                self.assertEqual(board.pulse()["sessions"][-1]["root"], str(self.home / "other"))

    def test_pulse_wait_releases_locks_and_replays_unread_mail(self):
        with self.board("alice") as board:
            before = board.pulse()["cursor"]

        def send_during_wait(_):
            with self.board("bob") as board:
                board.send("alice", "Ready")

        with (patch.object(agent_coord, "ROOT", self.root),
              patch.object(agent_coord, "HOME", self.home),
              patch.object(agent_coord, "identity", return_value="alice"),
              patch.object(agent_coord.time, "sleep", side_effect=send_during_wait) as pause):
            after = agent_coord._pulse(before, 30)
            pause.assert_called_once()
            self.assertEqual(agent_coord._pulse(before, 30), after)
            self.assertEqual(agent_coord._pulse(after["cursor"], 0), {"unchanged": True})
            for since, seconds in ((None, 1), (before, -1), (before, 301)):
                with self.assertRaises(ValueError):
                    agent_coord._pulse(since, seconds)
        with self.board("alice") as board:
            message, = after["inbox"]
            self.assertEqual(message["body"], "Ready")
            board.ack(str(message["id"]))
            self.assertFalse(board.pulse(after["cursor"])["inbox"])

    def _assert_unaccepted_park_leaves_lead_free(self, handle, *, watching=False):
        parked = None
        try:
            with self.board("alice") as board:
                parked = board.park("bob", handle)
        except ValueError:
            pass
        with self.board("bob") as board:
            if watching:
                board.ack(handle)
            finished = board.finish()
            state = board.queue.state(handle)
        self.assertIsNone(parked, f"Unaccepted park blocked ordinary exit: {finished}")
        self.assertTrue(finished.get("finished"), finished)
        self.assertEqual(state, "pending")

    def test_park_rejects_lead_who_never_watched(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._assert_unaccepted_park_leaves_lead_free(handle)

    def test_park_rejects_passive_lead_watch(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        with self.board("bob") as board:
            board.watch(handle)
        self._assert_unaccepted_park_leaves_lead_free(handle, watching=True)

    def test_park_rejects_lead_who_stopped_watching(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        with self.board("bob") as board:
            board.watch(handle)
        with self.board("bob") as board:
            board.ack(handle)
        self._assert_unaccepted_park_leaves_lead_free(handle)

    def _cover(self, lead, *handles):
        with self.board(lead) as board:
            for handle in handles:
                self.assertEqual(board.watch(handle, cover=True), "pending")

    def test_lead_withdrawal_revokes_only_its_generation_and_notifies_expired_requester(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
            other = self._request(board.queue)
        self._cover("bob", handle, other)
        with self.board("alice") as board:
            withdrawn = board.park("bob", handle)["id"]
            retained = board.park("bob", other)["id"]
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='alice'")
        with self.board("bob") as board:
            board.ack(handle)
        with self.board("bob") as board:
            with self.assertRaises(ValueError):
                board.wake(withdrawn)
            self.assertEqual(board.wake(retained)["state"], "waiting")
            state = board.status()
            self.assertEqual(state["checks"], {other: "pending"})
            self.assertEqual([wake["id"] for wake in state["wakeups"]], [retained])
        with self.board("alice") as board:
            board.join("work-alice", [])
            notice, = board.status()["inbox"]
            self.assertEqual((notice["handle"], notice["sender"]), (handle, "bob"))
            board.ack(str(notice["id"]))
        with self.assertRaises(ValueError), self.board("alice") as board:
            board.park("bob", handle)
        with self.board("alice") as board:
            self.assertFalse(board.status()["inbox"])
            self.assertEqual(board.queue.state(handle), "pending")

    def test_finish_recovers_legacy_generation_with_no_lead_watch(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
            board.watch(handle)
            board.db.execute("""INSERT INTO wakeups
                               (handle,root,requester,task,lead,lead_task,expires)
                               VALUES (?,?,'alice','work-alice','bob','work-bob',?)""",
                             (handle, str(self.root), board.now + agent_coord.WAKE_TTL))
        with self.board("bob") as board:
            finished = board.finish()
        self.assertTrue(finished.get("finished"), finished)
        with self.board("alice") as board:
            self.assertNotIn("wakeups", board.status())
            self.assertEqual(board.queue.state(handle), "pending")

    def test_unused_cover_does_not_survive_lead_departure(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._cover("bob", handle)
        with self.board("bob") as board:
            board.release([])
        with self.board("bob") as board:
            board.join("work-bob", [])
            board.watch(handle)
        self._assert_unaccepted_park_leaves_lead_free(handle, watching=True)

    def test_unused_cover_does_not_survive_lead_lease_lapse(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._cover("bob", handle)
        with self.board("bob") as board:
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='bob'")
        with self.board("bob") as board:
            board.join("work-bob", [])
            board.watch(handle)
        self._assert_unaccepted_park_leaves_lead_free(handle, watching=True)

    def test_park_records_one_durable_hint_after_recipient_expiry(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._cover("bob", handle)
        self._cover("carol", handle)
        with self.board("alice") as board:
            parked = board.park("bob", handle)
            self.assertEqual(board.park("bob", handle), parked)
            number = str(parked["id"])
            with self.assertRaises(ValueError):
                board.park("carol", handle)
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='alice'")
        with self.board("bob") as board:
            self.assertEqual(board.pulse()["wakeups"][0]["handle"], handle)
            self.assertEqual(board.wake(number)["state"], "waiting")
            self._finish(board.queue, "failed")
            with self.assertRaises(ValueError):
                board.send("alice", "Expired", handle)
        with self.assertRaises(ValueError), self.board("carol") as board:
            board.wake(number)
        with self.assertRaises(RuntimeError), self.board("bob") as board:
            board.wake(number)
            raise RuntimeError("Rollback before committing the hint")
        with self.board("bob") as board:
            first = board.wake(number)
            self.assertTrue(first["new"])
            self.assertEqual(first["status"], "failed")
            self.assertNotIn("wakeups", board.pulse())
            board.ack(handle)
        with self.board("bob") as board:
            repeated = board.wake(number)
            self.assertFalse(repeated["new"])
            self.assertEqual(repeated["message"], first["message"])
        with self.board("alice") as board:
            board.join("work-alice", [])
            message, = board.pulse()["inbox"]
            self.assertEqual((message["id"], message["handle"]), (first["message"], handle))
            self.assertEqual(board.park("bob", handle), {"state": "ready", "status": "failed"})
            board.ack(str(first["message"]))
            self.assertFalse(board.status()["inbox"])

    def test_park_requires_original_assignment_and_open_generation(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._cover("bob", handle)
        with self.board("alice") as board:
            board.claim([TEST])
            with self.assertRaises(ValueError):
                board.park("bob", handle)
            board.release([TEST])
            for lead in ("alice", "unknown"):
                with self.assertRaises(ValueError):
                    board.park(lead, handle)
            first = board.park("bob", handle)["id"]
        with self.board("carol") as board:
            with self.assertRaises(ValueError):
                board.park("bob", handle)
            with self.assertRaises(ValueError):
                board.unpark(first)
        with self.board("alice") as board:
            board.unpark(first)
        with self.assertRaises(ValueError), self.board("alice") as board:
            board.park("bob", handle)
        self._cover("bob", handle)
        with self.board("alice") as board:
            second = board.park("bob", handle)["id"]
            self.assertNotEqual(first, second)
        with self.board("bob") as board:
            with self.assertRaises(ValueError):
                board.wake(first)
            board.db.execute("UPDATE wakeups SET expires=0")
        with self.board("bob") as board:
            with self.assertRaises(ValueError):
                board.wake(second)
        self._cover("bob", handle)
        with self.board("alice") as board:
            third = board.park("bob", handle)["id"]
            board.ack(handle)
        with self.board("bob") as board:
            with self.assertRaises(ValueError):
                board.wake(third)
            self.assertEqual(board.queue.state(handle), "pending")

    def test_park_never_transfers_to_another_checkout_or_task(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._cover("bob", handle)
        with self.board("alice") as board:
            number = board.park("bob", handle)["id"]
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='alice'")
        with self.board("alice", self.home / "other") as board:
            board.join("other-task", [])
            with self.assertRaises(ValueError):
                board.park("bob", handle)
        with self.board("bob") as board:
            self._finish(board.queue, "passed")
            with self.assertRaises(ValueError):
                board.wake(number)

    def test_scoped_wait_filters_other_work_but_keeps_personal_mail_and_errors(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
            other = self._request(board.queue, target="other")
            state = board.pulse(handle=handle)
            board.queue.cancel(other, sender="alice")
            self.assertEqual(board.pulse(state["cursor"], handle), {"unchanged": True})
            self.assertIn("cursor", board.pulse(state["cursor"], other))
            batch = board.queue.next_batch(str(self.root), "env", "current")
            attempt = batch["id"]
            before = board.pulse(handle=handle)
            self.assertEqual(before["check"]["latest"], {"id": attempt, "status": "running"})
        with self.board("bob") as board:
            with self.assertRaises(ValueError):
                board.pulse(handle=handle)
            board.watch(handle)
            self.assertNotEqual(board.pulse(handle=handle)["cursor"], before["cursor"])
            board.send("alice", "Personal")
        with self.board("alice") as board:
            changed = board.pulse(before["cursor"], handle)
            self.assertEqual(changed["inbox"][0]["body"], "Personal")
            marker = {"id": attempt, "root": str(self.root), "pid": 42}
            (self.home / "active.json").write_text(json.dumps(marker))
            (self.home / attempt).mkdir()
            (self.home / attempt / "first.json").write_text(json.dumps({"message": "First error"}))
            error = board.pulse(changed["cursor"], handle)
            self.assertEqual(error["check"]["first"]["message"], "First error")
            board.queue.cancel(handle, sender="alice")
            cancelled = board.pulse(error["cursor"], handle)
            self.assertEqual(cancelled["check"]["status"], "cancelled")
            board.queue.seal(attempt)
            board.queue.finish(attempt, "failed", {"exit": 1})
            end = board.pulse(cancelled["cursor"], handle)
            self.assertEqual(end["check"]["latest"]["status"], "failed")
            self.assertEqual(end["check"]["status"], "cancelled")

    def test_survivor_reconciles_once_and_sees_a_return_to_shared_work(self):
        area = TEST + "#L1-L2"
        with self.board("alice") as board:
            self.assertEqual(board.sync("work-alice", [area])["peers"], ["bob", "carol"])
            handle = self._request(board.queue)
        with self.board("bob") as board:
            self.assertEqual(board.finish()["peers"], 2)
        with self.board("carol") as board:
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='carol'")
        with self.board("alice") as board:
            self.assertEqual(board.sync("work-alice", []), {"self": "alice", "mode": "solo", "reconcile": True})
            self.assertEqual(board.sync("work-alice", []), {"self": "alice", "mode": "solo"})
            self.assertEqual(board.finish(), {"open": {"checks": {handle: "pending"}}})
            before = board.pulse(handle=handle)
        with self.board("dave", self.home / "other") as board:
            self.assertEqual(board.sync("foreign", [])["mode"], "solo")
        with self.board("alice") as board:
            self.assertEqual(board.pulse(before["cursor"], handle), {"unchanged": True})
        with self.board("guest") as board:
            arrival = board.sync("work", [TEST + "#L2-L2", TEST + "#L4-L5"])
            conflict, = arrival["conflicts"]
            self.assertEqual((conflict["owner"], conflict["held"]), ("alice", area))
            self.assertEqual(board.sync("work", [])["peers"], ["alice"])
            self.assertEqual(board.claim([])["paths"], [TEST + "#L4-L5"])
        with self.board("alice") as board:
            message, = board.pulse(before["cursor"], handle)["inbox"]
            self.assertEqual(board.sync("work-alice", [])["unread"], 1)
            self.assertEqual(message["sender"], "guest")
            board.ack(str(message["id"]))
        with self.board("guest") as board:
            self.assertEqual(board.finish()["peers"], 1)
        with self.board("alice") as board:
            self.assertTrue(board.sync("work-alice", [])["reconcile"])
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='alice'")
        with self.board("guest") as board:
            self.assertEqual(board.sync("new", [area])["conflicts"], [])
        with self.board("alice") as board:
            again = board.sync("work-alice", [area])
            self.assertTrue(again["joined"])
            self.assertEqual(again["conflicts"][0]["owner"], "guest")
            self.assertEqual(board.pulse(handle=handle)["check"]["status"], "pending")

    def test_implicit_arrival_signals_a_solo_coordinator_once(self):
        for peer in ("bob", "carol"):
            with self.board(peer) as board:
                board.finish()
        with self.board("alice") as board:
            self.assertEqual(board.sync("work-alice", [])["mode"], "solo")
        with self.board("bob") as board:
            handle = board.queue.submit("new", str(self.root), "env", "dev", "python", [TEST], sender="bob")
            board.submitted("new", handle)
            board.submitted("another-label", handle)
            self.assertEqual(board.sync("new", [])["peers"], ["alice"])
        with self.board("carol") as board:
            board.sync("third", [])
        with self.board("alice") as board:
            notice, = board.status()["inbox"]
            self.assertEqual(board.finish(), {"open": {"mail": [notice["id"]]}})
            board.ack(str(notice["id"]))
            self.assertEqual(board.finish()["peers"], 2)

    def test_finish_clears_reviewed_watches_and_claims_but_retains_evidence(self):
        with self.board("alice") as board:
            board.claim([TEST])
            passed = [self._request(board.queue) for _ in range(3)]
            for _ in passed:
                self._finish(board.queue, "passed")
            cancelled = self._request(board.queue)
            board.queue.cancel(cancelled, sender="alice")
            failed = self._request(board.queue)
            self._finish(board.queue, "failed")
            for handle in [*passed, cancelled, failed]:
                board.watch(handle)
            self.assertEqual(board.finish(), {"open": {"checks": {failed: "failed"}}})
            self.assertEqual(len(board.status()["checks"]), 5)
        with self.board("bob") as board:
            self.assertTrue(board.claim([TEST])["conflicts"])
        with self.board("alice") as board:
            board.ack(failed)
            self.assertEqual(board.finish(), {"finished": True, "cleared": 4, "peers": 2})
            self.assertFalse(board.status()["checks"])
            self.assertEqual(board.queue.status(failed)["status"], "failed")
            self.assertEqual([board.queue.state(h) for h in passed], ["passed"] * 3)
            self.assertEqual(board.queue.state(cancelled), "cancelled")
        with self.board("bob") as board:
            self.assertFalse(board.claim([TEST])["conflicts"])

    def test_implicit_new_assignment_revokes_even_after_a_second_expiry(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._cover("bob", handle)
        with self.board("alice") as board:
            original = board.park("bob", handle)["id"]
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='alice'")
        with self.board("alice") as board:
            board.submitted("new-work", self._request(board.queue))
        self._cover("bob", handle)
        with self.board("alice") as board:
            replacement = board.park("bob", handle)["id"]
            self.assertNotEqual(original, replacement)
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='alice'")
        with self.board("bob") as board:
            self._finish(board.queue, "passed")
            with self.assertRaises(ValueError):
                board.wake(original)
            self.assertTrue(board.wake(replacement)["new"])

    def test_lead_cannot_park_and_leaving_revokes_the_generation(self):
        with self.board("alice") as board:
            handle = self._request(board.queue)
        checks = {}
        for peer in ("bob", "carol"):
            with self.board(peer) as board:
                checks[peer] = board.queue.submit("another", str(self.root), "env", "dev", "python", [TEST], sender=peer)
        self._cover("bob", handle)
        self._cover("alice", *checks.values())
        self._cover("carol", checks["bob"])
        with self.board("alice") as board:
            number = board.park("bob", handle)["id"]
        for peer, check in checks.items():
            with self.board(peer) as board:
                with self.assertRaisesRegex(ValueError, "A covering lead must stay active"):
                    board.park("alice", check)
                if peer == "bob":
                    with self.assertRaisesRegex(ValueError, "A covering lead must stay active"):
                        board.park("carol", check)
                    self.assertEqual(board.finish()["open"]["wakeups"], [number])
        with self.board("bob") as board:
            board.release([])
            board.join("work-bob", [])
            with self.assertRaises(ValueError):
                board.wake(number)
        self._cover("bob", handle)
        with self.board("alice") as board:
            message, = board.pulse()["inbox"]
            self.assertEqual((message["handle"], message["sender"]), (handle, "bob"))
            with self.assertRaisesRegex(ValueError, "Read and acknowledge private messages"):
                board.park("bob", handle)
            board.ack(str(message["id"]))
            self.assertNotEqual(board.park("bob", handle)["id"], number)
        with self.board("bob") as board:
            board.db.execute("UPDATE sessions SET updated=0 WHERE id='bob'")
        with self.board("bob") as board:
            board.join("unrelated", [])
        with self.board("alice") as board:
            self.assertNotIn("wakeups", board.pulse())
            self.assertEqual(len(board.status()["inbox"]), 1)

    def test_private_repair_and_launch_prevent_finish_and_parking(self):
        original = self._offer()
        with self.board("bob") as board:
            board.take(original)
            self.assertEqual(board.finish()["open"]["repairs"], [original])
        with self.board("alice") as board:
            handle = self._request(board.queue)
        self._cover("carol", handle)
        with self.board("alice") as board:
            self.assertEqual(board.finish()["open"]["repairs"], [original])
            with self.assertRaisesRegex(ValueError, "Resolve private repairs"):
                board.park("carol", handle)
        with self.board("carol") as board:
            own = board.queue.submit("own", str(self.root), "env", "dev", "python", [TEST], sender="carol")
        self._cover("bob", own)
        with self.board("carol") as board:
            marker = {"id": "a" * 32, "root": str(self.root), "pid": 42, "session": "carol"}
            (self.home / "active.json").write_text(json.dumps(marker))
            self.assertTrue(board.finish()["open"]["launch"])
            with self.assertRaisesRegex(ValueError, "Verify launch ownership"):
                board.park("bob", own)

    def test_real_thread_aliases_exchange_messages_without_network(self):
        def run(thread, *args):
            env = dict(os.environ, HOME=str(self.home), USERPROFILE=str(self.home), CODEX_THREAD_ID=thread)
            output = subprocess.check_output([sys.executable, "-B", agent_coord.__file__, *args],
                                             env=env, text=True, timeout=10)
            return json.loads(output)

        one = run("first-thread", "join", "one")
        two = run("second-thread", "join", "two")
        self.assertNotEqual(one["id"], two["id"])
        run("first-thread", "send", two["id"], "Please review the test")
        self.assertEqual(run("second-thread", "status")["inbox"][0]["sender"], one["id"])
        self.assertFalse(run("first-thread", "status")["inbox"])
        state = run("second-thread", "pulse")
        self.assertEqual(state["inbox"][0]["sender"], one["id"])
        self.assertEqual(run("second-thread", "pulse", "--since", state["cursor"]), {"unchanged": True})
        run("second-thread", "ack", str(state["inbox"][0]["id"]))
        self.assertEqual(run("first-thread", "sync", "one")["peers"], [two["id"]])
        self.assertTrue(run("second-thread", "finish")["finished"])
        self.assertTrue(run("first-thread", "sync", "one")["reconcile"])
        self.assertEqual(run("first-thread", "finish")["peers"], 0)


if __name__ == "__main__":
    unittest.main()
