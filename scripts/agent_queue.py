"""Persist local check obligations independently of the coordinator's lifetime."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

FOCUSED = frozenset(("cargo", "cargo-keep-going"))
QUICK_LIMIT = 4
QUICK_TOOLS = frozenset((
    "tests/scripts/test_agent_coord.py", "tests/scripts/test_agent_queue.py",
    "tests/scripts/test_select_model.py", "tests/scripts/test_index_handoffs.py",
    "tests/scripts/test_validate_task_contract.py",
))

class SnapshotNeeded(ValueError):
    """The selected kind changed while the coordinator computed its snapshot."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY, task TEXT, root TEXT, context TEXT, stage TEXT, kind TEXT,
    targets TEXT, evidence TEXT, reason TEXT, submitted REAL, status TEXT,
    pending TEXT, snapshot TEXT, failure TEXT, finished REAL
);
CREATE INDEX IF NOT EXISTS ready ON requests(status, root, context);
CREATE TABLE IF NOT EXISTS senders (
    request TEXT PRIMARY KEY REFERENCES requests(id) ON DELETE CASCADE,
    session TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, task TEXT, root TEXT, context TEXT, stage TEXT, kind TEXT,
    targets TEXT, evidence TEXT, reason TEXT, started REAL, status TEXT,
    snapshot TEXT, result TEXT, finished REAL
);
CREATE INDEX IF NOT EXISTS history ON attempts(root, context, kind, snapshot);
CREATE UNIQUE INDEX IF NOT EXISTS single_owner ON attempts((1)) WHERE finished IS NULL;
CREATE TABLE IF NOT EXISTS links (
    request TEXT REFERENCES requests ON DELETE CASCADE,
    attempt TEXT REFERENCES attempts,
    previous TEXT REFERENCES attempts,
    PRIMARY KEY (request, attempt)
);
CREATE INDEX IF NOT EXISTS subscribers ON links(attempt);
CREATE INDEX IF NOT EXISTS previous_failures ON links(previous);
"""


def _decode(row):
    record = dict(row)
    for field in ("targets", "pending", "result"):
        if field in record:
            record[field] = json.loads(record[field])
    return record


def _shareable(item):
    return item["stage"] == "dev" and item["kind"] in FOCUSED and bool(item["targets"])


def _focused(item):
    return _shareable(item) or item["stage"] in ("red", "green", "probe")


def _quick(item):
    return item["kind"] == "python" and len(item["targets"]) == 1 and item["targets"][0] in QUICK_TOOLS


def find_python_requests(path: Path, *, root, sender, task, target):
    """Find up to ten exact attributed receipts in insertion order, with an overflow flag."""
    if not sender:
        raise ValueError("A submitting session is required")
    try:
        path.stat()
    except FileNotFoundError:
        return [], False
    limit = 10
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT r.id, r.status, r.submitted
            FROM requests AS r JOIN senders AS s ON s.request = r.id
            WHERE s.session = ? AND r.root = ? AND r.kind = 'python'
                  AND r.task = ? AND r.targets = ?
            ORDER BY r.rowid LIMIT ?
        """, (sender, root, task, json.dumps([target]), limit + 1)).fetchall()
    return [dict(row) for row in rows[:limit]], len(rows) > limit


class Queue:
    """Open one connection per client. Only the launch owner may dispatch or recover."""

    def __init__(self, path: Path):
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript(_SCHEMA)
        except BaseException:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._db.close()

    @contextmanager
    def _transaction(self, *, read=False):
        with self._db:
            self._db.execute("BEGIN" if read else "BEGIN IMMEDIATE")
            yield

    def _active(self):
        row = self._db.execute("SELECT * FROM attempts WHERE finished IS NULL").fetchone()
        return _decode(row) if row else None

    def _attach(self, request, batch, previous=None):
        self._db.execute("INSERT INTO links VALUES (?, ?, ?)", (request["id"], batch["id"], previous))
        self._db.execute("""
            UPDATE requests SET status='running', pending=?, snapshot=? WHERE id=?
        """, (json.dumps(request["pending"]), batch["snapshot"], request["id"]))

    def submit(self, task, root, context, stage, kind, targets, *, reason="", evidence="", sender="",
               snapshot=None, submitted=None):
        """Return a durable handle, joining only compatible, still-open work."""
        if stage not in ("dev", "red", "green", "final", "strict", "measure", "probe"):
            raise ValueError(f"Unknown check stage {stage}")
        if not isinstance(targets, list) or not all(isinstance(t, str) and t for t in targets):
            raise ValueError("Expected a list of targets")
        handle = uuid4().hex
        with self._transaction():
            encoded = json.dumps(targets)
            self._db.execute("""
                INSERT INTO requests (id, task, root, context, stage, kind, targets, evidence,
                                      reason, submitted, status, pending, snapshot)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """, (handle, task, root, context, stage, kind, encoded, evidence, reason,
                  time.time() if submitted is None else submitted, encoded, snapshot))
            self._db.execute("INSERT INTO senders VALUES (?, ?)", (handle, sender))
            active = self._active()
            if (active and active["status"] == "running" and _shareable(active)
                    and (root, context, stage, kind, evidence) ==
                    (active["root"], active["context"], active["stage"], active["kind"], active["evidence"])
                    and set(targets).intersection(active["targets"])):
                self._attach({"id": handle, "pending": targets}, active)
        return handle

    def _select(self, root, context, only):
        rows = self._db.execute("""
            SELECT * FROM requests WHERE root=? AND context=? AND status='pending' ORDER BY rowid
        """, (root, context))
        ready = [_decode(row) for row in rows if only is None or row["id"] in only]
        if not ready:
            return []
        first = ready[0]
        recent = [_decode(r) for r in self._db.execute("""
            SELECT stage, kind, targets FROM attempts WHERE root=? AND context=? AND started>=?
            ORDER BY rowid DESC LIMIT ?
        """, (root, context, first["submitted"], QUICK_LIMIT))]
        if not recent or not _focused(recent[0]):
            short = next((r for r in ready if _quick(r)), None)
            if short and (len(recent) < QUICK_LIMIT or not all(map(_quick, recent))):
                first = short
            elif not recent or not _quick(recent[0]):
                first = next((r for r in ready if _focused(r)), first)
        if not _shareable(first):
            return [first]
        return [r for r in ready if _shareable(r) and r["kind"] == first["kind"]
                and r["evidence"] == first["evidence"]]

    def next_kind(self, root, context, *, only=None):
        """Peek at the next kind before computing a potentially expensive input digest."""
        with self._transaction(read=True):
            batch = self._select(root, context, only)
            return batch[0]["kind"] if batch else None

    def _failed_targets(self, item, snapshot):
        """Map each target or indivisible command to its most recent failed attempt."""
        if item["stage"] != "dev":
            return {}
        rows = self._db.execute("""
            SELECT id, targets, status FROM attempts
            WHERE root=? AND context=? AND kind=? AND snapshot=? AND stage='dev'
              AND evidence=? AND status IN ('failed', 'passed') ORDER BY rowid DESC
        """, (item["root"], item["context"], item["kind"], snapshot, item["evidence"]))
        outcomes = {}
        for row in rows:
            targets = json.loads(row["targets"])
            for key in targets if _shareable(item) else [tuple(targets)]:
                outcomes.setdefault(key, row["id"] if row["status"] == "failed" else None)
        return outcomes

    def _start(self, requests, snapshot, previous=None):
        first = requests[0]
        targets = first["pending"]
        if _shareable(first):
            targets = list(dict.fromkeys(t for r in requests for t in r.get("eligible", r["pending"])))
        batch = {key: first[key] for key in ("task", "root", "context", "stage", "kind", "evidence")}
        batch.update(id=uuid4().hex, snapshot=snapshot, started=time.time(), targets=targets,
                     reason=next((r["reason"] for r in requests if r["reason"].strip()), ""),
                     required=list(dict.fromkeys(t for r in requests for t in r["targets"])),
                     handles=[r["id"] for r in requests], status="running", result={})
        self._db.execute("""
            INSERT INTO attempts (id, task, root, context, stage, kind, targets, evidence,
                                  reason, started, status, snapshot, result)
            VALUES (:id, :task, :root, :context, :stage, :kind, :targets, :evidence,
                    :reason, :started, 'running', :snapshot, '{}')
        """, {**batch, "targets": json.dumps(targets)})
        for request in requests:
            self._attach(request, batch, previous)
        return batch

    def _admit(self, ready, digest):
        failures = self._failed_targets(ready[0], digest)
        for item in ready:
            if item["snapshot"] != digest:
                item["pending"] = item["targets"]
            if item["reason"].strip() and _shareable(item):
                for target in item["pending"]:
                    failures.pop(target, None)

        admitted = []
        for item in ready:
            if item["stage"] != "dev" and item["snapshot"] != digest:
                self._db.execute("UPDATE requests SET status='changed', finished=? WHERE id=?",
                                 (time.time(), item["id"]))
                continue
            scope = item["pending"]
            if _shareable(item):
                eligible = [t for t in scope if not failures.get(t)]
                previous = None if eligible else failures[scope[0]]
                if eligible:
                    item["eligible"] = eligible
            else:
                previous = None if item["reason"].strip() else failures.get(tuple(scope))
            if previous:
                blocked = self._start([item], digest, previous)
                self._publish(blocked, "blocked", {
                    "previous": previous, "error": "A retry on unchanged inputs needs a reason"
                })
            else:
                admitted.append(item)
        return admitted

    def next_batch(self, root, context, snapshot, *, only=None):
        """Claim work atomically with a digest or a mapping of kinds to digests."""
        with self._transaction():
            if self._active():
                raise ValueError("An attempt is still active")
            while True:
                ready = self._select(root, context, only)
                if not ready:
                    return None
                kind = ready[0]["kind"]
                if isinstance(snapshot, dict) and kind not in snapshot:
                    break
                digest = snapshot[kind] if isinstance(snapshot, dict) else snapshot
                if not isinstance(digest, str) or not digest:
                    raise ValueError("A verified snapshot is required")
                admitted = self._admit(ready, digest)
                if admitted:
                    return self._start(admitted, digest)
        raise SnapshotNeeded(kind)

    def seal(self, attempt, *, allow_sealed=False):
        """Close admission immediately on exit, before validating results."""
        with self._transaction():
            updated = self._db.execute("""
                UPDATE attempts SET status='sealed' WHERE id=? AND status='running'
            """, (attempt,))
            if updated.rowcount:
                return
            if allow_sealed and self._db.execute("""
                SELECT 1 FROM attempts WHERE id=? AND status='sealed' AND finished IS NULL
            """, (attempt,)).fetchone():
                return
            raise ValueError("Attempt is not running")

    def _publish(self, batch, status, result):
        now = time.time()
        snapshot = result.get("verified_snapshot", batch["snapshot"])
        if snapshot != batch["snapshot"]:
            result = dict(result, dispatch_snapshot=batch["snapshot"])
        self._db.execute("UPDATE attempts SET status=?, result=?, finished=?, snapshot=? WHERE id=?",
                         (status, json.dumps(result, allow_nan=False), now, snapshot, batch["id"]))
        rows = self._db.execute("""
            SELECT r.* FROM requests r JOIN links l ON r.id=l.request
            WHERE l.attempt=? AND r.status='running'
        """, (batch["id"],)).fetchall()
        executed = set(batch["targets"])
        for row in rows:
            item = _decode(row)
            pending = item["pending"]
            failure = item["failure"]
            outcome = status
            if status in ("passed", "failed"):
                if status == "failed":
                    failure = "failed"
                pending = [t for t in pending if t not in executed]
                outcome = "pending" if pending else (failure or status)
            elif status in ("changed", "interrupted"):
                pending = item["targets"]
            self._db.execute("""
                UPDATE requests SET status=?, pending=?, failure=?, finished=?, snapshot=? WHERE id=?
            """, (outcome, json.dumps(pending), failure, None if outcome == "pending" else now,
                  snapshot, item["id"]))

    def finish(self, attempt, status, result):
        """Publish the verifier's aggregate verdict exactly once to all subscribers."""
        if status not in ("passed", "failed", "changed", "interrupted", "blocked") or not isinstance(result, dict):
            raise ValueError("Invalid attempt result")
        with self._transaction():
            batch = self._active()
            if not batch or batch["id"] != attempt or batch["status"] != "sealed":
                raise ValueError("Attempt is not sealed")
            self._publish(batch, status, result)

    def recover(self):
        """Interrupt any orphaned attempt after the owner has reconciled its children."""
        with self._transaction():
            batch = self._active()
            if batch:
                self._publish(batch, "interrupted", {"error": "Coordinator exited before publication"})
                return batch["id"]
            return None

    def sender(self, handle):
        """Return the submitting session. Older unattributed requests cannot be withdrawn."""
        row = self._db.execute("SELECT session FROM senders WHERE request=?", (handle,)).fetchone()
        return row[0] if row else None

    def cancel(self, handle, *, sender=""):
        """Withdraw only this subscription, retaining all prior attempts."""
        with self._transaction():
            if sender is None or self.sender(handle) != sender:
                raise ValueError("Only the submitting session can cancel an attributed request")
            updated = self._db.execute("""
                UPDATE requests SET status='cancelled', finished=?
                WHERE id=? AND status IN ('pending','running','interrupted','changed','blocked')
            """, (time.time(), handle))
            if not updated.rowcount:
                raise ValueError("Unknown or completed request")

    def state(self, handle):
        """Check a watched handle without loading its full evidence."""
        row = self._db.execute("SELECT status FROM requests WHERE id=?", (handle,)).fetchone()
        if not row:
            raise ValueError("Unknown request")
        return row[0]

    def overview(self, watched, *, progress=False):
        """Sample watched states and outstanding work together without loading evidence."""
        with self._transaction(read=True):
            checks, active = {}, []
            for handle in watched:
                try:
                    checks[handle] = self.state(handle)
                except ValueError:
                    checks[handle] = "unavailable"
            for item in self.pending():
                entry = {key: item[key] for key in ("id", "task", "root", "kind", "stage", "status")}
                entry.update(sender=self.sender(item["id"]), targets=len(item["targets"]))
                if progress:
                    entry.update(self._progress(item))
                active.append(entry)
            if progress:
                for handle, status in checks.items():
                    # A cancelled subscriber can still have a running shared attempt.
                    if status == "cancelled" and (attempt := self._last_attempt(handle)):
                        checks[handle] = {"status": status, "latest": attempt}
            return checks, active

    def _progress(self, item):
        state = {"id": item["id"], "status": item["status"]}
        if item["pending"] != item["targets"]:
            state["remaining"] = item["pending"]
        if item["failure"]:
            state["failure"] = item["failure"]
        if attempt := self._last_attempt(item["id"]):
            state["latest"] = attempt
        return state

    def progress(self, handle):
        """Observe a single request and its latest linked attempt in one read transaction."""
        with self._transaction(read=True):
            row = self._db.execute("SELECT id,status,targets,pending,failure FROM requests WHERE id=?",
                                   (handle,)).fetchone()
            if not row:
                raise ValueError("Unknown request")
            return self._progress(_decode(row))

    def _last_attempt(self, handle):
        row = self._db.execute("""
            SELECT a.id, a.status FROM attempts a JOIN links l ON a.id=l.attempt
            WHERE l.request=? ORDER BY a.rowid DESC LIMIT 1
        """, (handle,)).fetchone()
        return dict(row) if row else None

    def status(self, handle):
        """Read a request and its ordered attempts in the same transaction."""
        with self._transaction(read=True):
            row = self._db.execute("SELECT * FROM requests WHERE id=?", (handle,)).fetchone()
            if not row:
                raise ValueError("Unknown request")
            attempts = self._db.execute("""
                SELECT a.* FROM attempts a JOIN links l ON l.attempt=a.id
                WHERE l.request=? ORDER BY a.rowid
            """, (handle,))
            return {**_decode(row), "attempts": [_decode(a) for a in attempts]}

    def pending(self):
        """List live and unresolved requests across checkouts and environments."""
        rows = self._db.execute("""
            SELECT * FROM requests WHERE status IN ('pending','running','interrupted','changed','blocked')
            ORDER BY rowid
        """)
        actions = {
            "pending": "Drain from the matching checkout and context",
            "running": "Wait for publication",
            "interrupted": "Resubmit after cleanup or cancel this handle",
            "changed": "Resubmit on stable inputs or cancel this handle",
            "blocked": "Inspect the attempt and resubmit with a reason or cancel this handle",
        }
        return [{**_decode(r), "waiting_for": actions[r["status"]]} for r in rows]

    def latest(self, root, context, kind):
        """Return the last completed diagnostic reference, never a cached verdict."""
        row = self._db.execute("""
            SELECT * FROM attempts WHERE root=? AND context=? AND kind=?
            AND status IN ('passed','failed') ORDER BY rowid DESC LIMIT 1
        """, (root, context, kind)).fetchone()
        return _decode(row) if row else None

    def prune(self, cutoff, *, preserve=()):
        """Forget old terminal subscriptions and return IDs of disposable logs."""
        with self._transaction():
            expired = self._db.execute("""
                SELECT id FROM requests WHERE finished<? AND status IN ('passed','failed','cancelled')
            """, (cutoff,)).fetchall()
            self._db.executemany("DELETE FROM requests WHERE id=?",
                                 (row for row in expired if row["id"] not in preserve))
            rows = self._db.execute("""
                SELECT id FROM attempts WHERE finished<?
                AND NOT EXISTS (SELECT 1 FROM links WHERE attempt=attempts.id OR previous=attempts.id)
            """, (cutoff,)).fetchall()
            self._db.executemany("DELETE FROM attempts WHERE id=?", rows)
            return [r["id"] for r in rows]
