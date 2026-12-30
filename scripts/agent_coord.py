"""Local session directory, inbox and test-repair handoffs for Fluxen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

import agent_queue
from check_queue import HOME

ROOT = Path(__file__).resolve().parents[1]
LEASE = 1800
WAKE_TTL = 2 * 3600
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, task TEXT, root TEXT, paths TEXT, updated REAL
);
CREATE TABLE IF NOT EXISTS checkins (session TEXT PRIMARY KEY, shared INTEGER NOT NULL);
CREATE TRIGGER IF NOT EXISTS checkin_left AFTER DELETE ON sessions BEGIN
    DELETE FROM checkins WHERE session=OLD.id;
END;
CREATE TABLE IF NOT EXISTS spans (
    session TEXT, path TEXT, opening BLOB, digest BLOB, PRIMARY KEY(session, path)
);
CREATE TABLE IF NOT EXISTS span_versions (
    session TEXT, path TEXT, version BLOB, PRIMARY KEY(session, path)
);
CREATE TRIGGER IF NOT EXISTS span_replaced AFTER INSERT ON spans BEGIN
    DELETE FROM span_versions WHERE session=NEW.session AND path=NEW.path;
END;
CREATE TRIGGER IF NOT EXISTS span_released AFTER DELETE ON spans BEGIN
    DELETE FROM span_versions WHERE session=OLD.session AND path=OLD.path;
END;
CREATE TABLE IF NOT EXISTS inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sender TEXT, recipient TEXT,
    body TEXT, handle TEXT, sent REAL, seen REAL
);
CREATE INDEX IF NOT EXISTS unread ON inbox(recipient, seen);
CREATE TABLE IF NOT EXISTS repairs (
    original TEXT PRIMARY KEY, requester TEXT, root TEXT, path TEXT, goal TEXT,
    helper TEXT, claimed REAL, replacement TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS repair_spans (
    original TEXT PRIMARY KEY, opening BLOB, digest BLOB
);
CREATE TABLE IF NOT EXISTS watches (
    session TEXT, handle TEXT, created REAL, PRIMARY KEY(session, handle)
);
CREATE TABLE IF NOT EXISTS wakeups (
    id INTEGER PRIMARY KEY AUTOINCREMENT, handle TEXT UNIQUE, root TEXT,
    requester TEXT, task TEXT, lead TEXT, lead_task TEXT, expires REAL, message INTEGER
);
CREATE TABLE IF NOT EXISTS coverage_offers (
    lead TEXT, handle TEXT, requester TEXT, expires REAL, PRIMARY KEY(lead,handle)
);
CREATE TRIGGER IF NOT EXISTS coverage_left AFTER DELETE ON sessions BEGIN
    DELETE FROM coverage_offers WHERE lead=OLD.id OR requester=OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS coverage_dropped AFTER DELETE ON watches BEGIN
    DELETE FROM coverage_offers WHERE lead=OLD.session AND handle=OLD.handle;
END;
"""


def identity(*, required=True):
    """Use a stable short local name without exposing raw host thread identifiers."""
    for key in ("CODEX_THREAD_ID", "CODEX_SESSION_ID", "CLAUDE_CODE_SESSION_ID", "FLUXEN_AGENT_SESSION"):
        if value := os.getenv(key):
            return hashlib.sha256(value.encode()).hexdigest()[:12]
    if required:
        raise ValueError("Set FLUXEN_AGENT_SESSION to a stable per-session name outside Codex")
    return None


def _span(path):
    name, separator, suffix = path.partition("#")
    if not separator:
        return name, None
    match = re.fullmatch(r"L([1-9]\d*)-L([1-9]\d*)", suffix)
    if not match or int(match[2]) < int(match[1]):
        raise ValueError("Use FILE#L10-L25 for an inclusive line range")
    return name, (int(match[1]) - 1, int(match[2]))


def _signature(lines):
    return hashlib.sha256(lines[0]).digest(), hashlib.sha256(b"".join(lines)).digest()


def _text(value):
    if not value.strip() or len(value) > 1500 or not value.isprintable():
        raise ValueError("Supply a short, single-line message without control characters")
    return value


def _integration_owner(root, file, targets):
    """Limit repair transfers to an unambiguous Cargo integration test."""
    match = re.fullmatch(r"crates/[\w-]+/tests/([\w-]+)\.rs", file)
    path = Path(root) / file
    if not match or not path.is_file() or path.resolve() != path:
        return False
    manifest = (path.parents[1] / "Cargo.toml").read_text()
    if re.search(r"(?m)^\s*(autotests\s*=|\[\[test\]\])", manifest):
        return False
    package = re.search(r'(?m)^\[package\]\s*\nname\s*=\s*"([\w-]+)"', manifest)
    return bool(package and targets == [f"{package[1]}:{match[1]}"])


class Board:
    """One short transaction per interaction. Never hold a lock while waiting for a peer."""

    def __init__(self, home, root, session):
        self.root, self.session = str(root.resolve()), session
        self.home = home
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.queue = agent_queue.Queue(home / "checks.sqlite")
        self.db = sqlite3.connect(home / "sessions.sqlite", isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def __enter__(self):
        self.db.execute("BEGIN IMMEDIATE")
        self.now = time.time()
        self.db.execute("DELETE FROM inbox WHERE seen IS NOT NULL AND seen<?", (self.now - 30 * 86400,))
        self.db.execute("DELETE FROM watches WHERE created<?", (self.now - 30 * 86400,))
        self.db.execute("DELETE FROM sessions WHERE updated<?", (self.now - LEASE,))
        self.db.execute("DELETE FROM wakeups WHERE expires<=?", (self.now,))
        self.db.execute("DELETE FROM coverage_offers WHERE expires<=?", (self.now,))
        self._lost_coverage()
        self.db.execute("DELETE FROM spans WHERE session NOT IN (SELECT id FROM sessions)")
        self.db.execute("""UPDATE repairs SET helper=NULL, claimed=NULL
                           WHERE replacement IS NULL AND helper NOT IN (SELECT id FROM sessions)""")
        self.db.execute("UPDATE sessions SET updated=? WHERE id=? AND root=?",
                        (self.now, self.session, self.root))
        return self

    def __exit__(self, *exc):
        try:
            self.db.__exit__(*exc)
        finally:
            self.db.close()
            self.queue.__exit__(*exc)

    def _active(self):
        return [dict(row, paths=json.loads(row["paths"])) for row in
                self.db.execute("SELECT * FROM sessions ORDER BY id")]

    def _me(self):
        for peer in self._active():
            if peer["id"] == self.session and peer["root"] == self.root:
                return peer
        raise ValueError("Join the selected checkout first. Leases expire after 30 minutes of inactivity.")

    def _path(self, value):
        name, bounds = _span(value)
        file = (Path(self.root) / name).resolve()
        path = file.relative_to(self.root)
        if (not path.parts or file.is_dir() or name.endswith(("/", "\\")) or any(c in name for c in "*?[]")
                or path.parts[0] in (".git", ".sl", ".cache", ".planning", ".secrets", "target")):
            raise ValueError("Claim individual source files or line ranges, never directories or patterns")
        return path.as_posix() + (f"#L{bounds[0]+1}-L{bounds[1]}" if bounds else "")

    def _set_paths(self, peer, paths):
        for row in self.db.execute("SELECT path FROM spans WHERE session=?", (peer,)).fetchall():
            if row["path"] not in paths:
                self.db.execute("DELETE FROM spans WHERE session=? AND path=?", (peer, row["path"]))
        self.db.execute("UPDATE sessions SET paths=? WHERE id=?", (json.dumps(sorted(paths)), peer))

    @staticmethod
    def _locations(saved, bounds, lines, *, unchanged=False):
        if not saved:
            return []
        start, end = bounds
        if unchanged and end <= len(lines) and _signature(lines[start:end]) == tuple(saved):
            return [bounds]
        count = end - start
        return [(i, i + count) for i in range(len(lines) - count + 1)
                if hashlib.sha256(lines[i]).digest() == saved[0]
                and _signature(lines[i:i + count]) == tuple(saved)]

    def _range_conflict(self, peer, held, area, lines, version, bounds):
        unchanged = self.db.execute(
            "SELECT 1 FROM span_versions WHERE session=? AND path=? AND version=?",
            (peer, held, version)).fetchone()
        matches = self._locations(self._saved(peer, held), area, lines, unchanged=bool(unchanged))
        if matches and all(end <= bounds[0] or start >= bounds[1] for start, end in matches):
            return None
        if len(matches) != 1:
            return "changed or ambiguous range, request a refreshed claim"
        return "overlap"

    def _saved(self, peer, held):
        return self.db.execute("SELECT opening,digest FROM spans WHERE session=? AND path=?",
                               (peer, held)).fetchone()

    def _revoke(self, task=None):
        self.db.execute("""INSERT INTO inbox(sender,recipient,body,handle,sent)
                           SELECT lead, requester, 'Lead left. Recheck coverage.', handle, ? FROM wakeups
                           WHERE lead=? AND message IS NULL AND (? IS NULL OR root<>? OR lead_task<>?)""",
                        (self.now, self.session, task, self.root, task))
        self.db.execute("""DELETE FROM wakeups WHERE message IS NULL AND
                           ((requester=? AND (? IS NULL OR root<>? OR task<>?)) OR
                            (lead=? AND (? IS NULL OR root<>? OR lead_task<>?)))""",
                        (self.session, task, self.root, task, self.session, task, self.root, task))

    def _register(self, task, *, implicit=False, checkin=False):
        task = _text(task)
        active = self.db.execute("SELECT root, task FROM sessions WHERE id=?", (self.session,)).fetchone()
        if active:
            if not implicit and tuple(active) != (self.root, task):
                raise ValueError("Leave the previous task before switching tasks or checkouts")
            return
        self.db.execute("INSERT INTO sessions VALUES (?,?,?,'[]',?)",
                        (self.session, task, self.root, self.now))
        self._revoke(task)
        peers = self._neighbors()
        if len(peers) == 1:
            enrolled = self.db.execute("UPDATE checkins SET shared=1 WHERE session=?", (peers[0],)).rowcount
            if enrolled or checkin:
                self.send(peers[0], "A second coordinator joined this checkout. Check shared work before editing.")

    def _neighbors(self):
        return [r[0] for r in self.db.execute("SELECT id FROM sessions WHERE root=? AND id<>? ORDER BY id",
                                               (self.root, self.session))]

    def join(self, task, paths):
        """Register or renew edit scope. Conflicts never replace another session's claim."""
        self._register(task)
        return self.claim(paths)

    def sync(self, task, paths):
        """Register even when alone and combine a cheap presence check with optional claims."""
        self._register(task, checkin=True)
        peers = self._neighbors()
        previous = self.db.execute("SELECT shared FROM checkins WHERE session=?", (self.session,)).fetchone()
        self.db.execute("INSERT OR REPLACE INTO checkins VALUES (?,?)", (self.session, int(bool(peers))))
        result = {"mode": "shared" if peers else "solo", "self": self.session}
        if not previous:
            result["joined"] = True
        elif previous["shared"] and not peers:
            result["reconcile"] = True
        if peers:
            result["peers"] = peers
        if paths:
            result["conflicts"] = self.claim(paths)["conflicts"]
        unread = self.db.execute("SELECT COUNT(*) FROM inbox WHERE recipient=? AND seen IS NULL",
                                 (self.session,)).fetchone()[0]
        if unread:
            result["unread"] = unread
        return result

    def claim(self, paths, *, strict=False):
        """Claim disjoint files and ranges. Return only contested spans to their owners."""
        claimed = set(self._me()["paths"])
        others = [p for p in self._active() if p["id"] != self.session and p["root"] == self.root]
        conflicts = []
        for value in paths:
            path = self._path(value)
            name, bounds = _span(path)
            if bounds:
                content = (Path(self.root) / name).read_bytes()
                lines = content.splitlines(keepends=True)
                version = hashlib.sha256(content).digest()
                if bounds[1] > len(lines):
                    raise ValueError(f"Range exceeds the file length: {path}")
            before = len(conflicts)
            for other in others:
                for held in other["paths"]:
                    file, area = _span(held)
                    if name.casefold() != file.casefold():
                        continue
                    reason = "overlap"
                    if bounds and area:
                        reason = self._range_conflict(other["id"], held, area, lines, version, bounds)
                        if reason is None:
                            continue
                    conflicts.append(dict(path=path, held=held, owner=other["id"], reason=reason))
            if before == len(conflicts):
                if bounds:
                    self.db.execute("INSERT OR REPLACE INTO spans VALUES (?,?,?,?)",
                                    (self.session, path, *_signature(lines[slice(*bounds)])))
                    self.db.execute("INSERT INTO span_versions VALUES (?,?,?)", (self.session, path, version))
                claimed.add(path)
        if strict and conflicts:
            raise ValueError(f"Conflicting edit claim: {conflicts[0]}")
        self._set_paths(self.session, claimed)
        return dict(self._me(), conflicts=conflicts)

    def refresh(self, previous, current):
        """Replace one owned range after editing it, retaining the old claim on conflict."""
        old, new = self._path(previous), self._path(current)
        if (old not in self._me()["paths"] or _span(old)[0] != _span(new)[0]
                or not _span(new)[1]):
            raise ValueError("Refresh an owned claim with an exact range in the same file")
        if self.db.execute("""SELECT 1 FROM repairs WHERE replacement IS NULL AND path=?
                              AND (helper=? OR (helper IS NULL AND requester=?))""",
                           (old, self.session, self.session)).fetchone():
            raise ValueError("Finish the repair before changing its scope")
        self._set_paths(self.session, set(self._me()["paths"]) - {old})
        return self.claim([new], strict=True)

    def release(self, paths):
        """Release only this session's listed claims, or all its paths when leaving."""
        current = set(self._me()["paths"])
        updated = current - {self._path(p) for p in paths} if paths else set()
        if not paths:
            self.db.execute("DELETE FROM sessions WHERE id=?", (self.session,))
            self._revoke()
        else:
            self._set_paths(self.session, updated)
        self.db.executemany("""UPDATE repairs SET helper=NULL, claimed=NULL WHERE helper=?
                               AND replacement IS NULL AND path=?""",
                            [(self.session, path) for path in current - updated])
        return sorted(updated)

    def finish(self):
        """Close a reviewed assignment in one transaction, retaining incomplete obligations."""
        self._me()
        state = self.status(brief=True)
        open_checks = {key: value for key, value in state["checks"].items()
                       if value not in ("passed", "cancelled")}
        open_checks.update({r["id"]: r["status"] for r in state["outstanding"] if r["sender"] == self.session})
        launch = state["launch"] or {}
        duties = {
            "checks": open_checks,
            "mail": [m["id"] for m in state["inbox"]],
            "repairs": [r["original"] for r in state["repairs"]
                        if not r["replacement"] and self.session in (r["requester"], r["helper"])],
            "wakeups": [r["id"] for r in state.get("wakeups", [])],
            "launch": launch.get("error") or launch.get("session") == self.session,
        }
        if pending := {key: value for key, value in duties.items() if value}:
            return {"open": pending}
        cleared = self.db.execute("DELETE FROM watches WHERE session=?", (self.session,)).rowcount
        self.release([])
        return {"finished": True, "cleared": cleared, "peers": len(self._neighbors())}

    def _lost_coverage(self):
        lost = self.db.execute("""SELECT id,lead,requester,handle FROM wakeups AS w
                                  WHERE message IS NULL AND NOT EXISTS
                                  (SELECT 1 FROM watches WHERE session=w.lead AND handle=w.handle)""")
        for job in lost.fetchall():
            self.db.execute("""INSERT INTO inbox(sender,recipient,body,handle,sent)
                               VALUES (?,?, 'Lead stopped watching. Recheck coverage.',?,?)""",
                            (job["lead"], job["requester"], job["handle"], self.now))
            self.db.execute("DELETE FROM wakeups WHERE id=?", (job["id"],))

    def watch(self, handle, *, cover=False):
        """Watch a receipt. Only explicit coverage permits a peer to park once."""
        receipt = self.queue.status(handle)
        if cover:
            self._me()
            requester = self.queue.sender(handle)
            if receipt["root"] != self.root or requester not in self._neighbors():
                raise ValueError("Cover an active peer's request in this checkout")
            if receipt["status"] in ("pending", "running") and not self.db.execute(
                    "SELECT 1 FROM wakeups WHERE handle=?", (handle,)).fetchone():
                self.db.execute("INSERT OR REPLACE INTO coverage_offers VALUES (?,?,?,?)",
                                (self.session, handle, requester, self.now + LEASE))
        self.db.execute("INSERT OR IGNORE INTO watches VALUES (?,?,?)", (self.session, handle, self.now))
        return receipt["status"]

    def park(self, lead, handle):
        """Ask an agreed lead for one durable reply on this session's own pending check."""
        me = self._me()
        owner = next((p for p in self._active() if p["id"] == lead and p["root"] == self.root), None)
        if not owner or lead == self.session:
            raise ValueError("Choose an active lead in the same checkout")
        if self.queue.sender(handle) != self.session or self.queue.status(handle)["root"] != self.root:
            raise ValueError("Park only your own request in this checkout")
        state = self.watch(handle)
        if state not in ("pending", "running"):
            return {"state": "ready", "status": state}
        if me["paths"] or self.db.execute("""SELECT 1 FROM repairs WHERE (helper=? OR requester=?)
                                            AND replacement IS NULL""", (self.session, self.session)).fetchone():
            raise ValueError("Resolve private repairs and release claims before parking")
        if self.db.execute("SELECT 1 FROM inbox WHERE recipient=? AND seen IS NULL", (self.session,)).fetchone():
            raise ValueError("Read and acknowledge private messages before parking")
        launch = self._launch() or {}
        if launch.get("error") or launch.get("session") == self.session:
            raise ValueError("Verify launch ownership and finish your own launch before parking")
        if self.db.execute("""SELECT 1 FROM wakeups WHERE (lead=? OR requester=?) AND message IS NULL""",
                           (self.session, lead)).fetchone():
            raise ValueError("A covering lead must stay active")
        row = self.db.execute("SELECT * FROM wakeups WHERE handle=?", (handle,)).fetchone()
        if not row:
            consent = self.db.execute("""SELECT 1 FROM coverage_offers AS o JOIN watches AS w
                                         ON w.session=o.lead AND w.handle=o.handle
                                         WHERE o.lead=? AND o.handle=? AND o.requester=?""",
                                      (lead, handle, self.session)).fetchone()
            if not consent:
                raise ValueError("The lead must accept this request with watch HANDLE --cover")
            self.db.execute("DELETE FROM coverage_offers WHERE handle=?", (handle,))
            self.db.execute("""INSERT INTO wakeups
                               (handle,root,requester,task,lead,lead_task,expires) VALUES (?,?,?,?,?,?,?)""",
                            (handle, self.root, self.session, me["task"], lead, owner["task"], self.now + WAKE_TTL))
            row = self.db.execute("SELECT * FROM wakeups WHERE handle=?", (handle,)).fetchone()
        if (row["requester"], row["root"], row["task"], row["lead"], row["lead_task"]) != (
                self.session, self.root, me["task"], lead, owner["task"]):
            raise ValueError("Revoke the previous handoff before changing leads")
        return {"state": "parked", "id": row["id"], "expires": row["expires"]}

    def unpark(self, number):
        """Revoke one outstanding handoff without cancelling its underlying check."""
        changed = self.db.execute("""DELETE FROM wakeups WHERE id=? AND requester=? AND root=? AND task=?
                                     AND message IS NULL""", (number, self.session, self.root, self._me()["task"]))
        if not changed.rowcount:
            raise ValueError("No matching open handoff")
        return number

    def wake(self, number):
        """Record one local terminal hint. Only the host can resume an assigned worker."""
        row = self.db.execute("""SELECT * FROM wakeups WHERE id=? AND lead=? AND root=? AND lead_task=?""",
                              (number, self.session, self.root, self._me()["task"])).fetchone()
        if not row:
            raise ValueError("Unknown, expired or revoked handoff for this lead")
        peer, handle = row["requester"], row["handle"]
        if self.queue.sender(handle) != peer or self.queue.status(handle)["root"] != self.root:
            raise ValueError("Request ownership changed")
        recipient = self.db.execute("SELECT root, task FROM sessions WHERE id=?", (peer,)).fetchone()
        if recipient and tuple(recipient) != (self.root, row["task"]):
            raise ValueError("Recipient assignment changed")
        state = self.queue.state(handle)
        if state in ("pending", "running"):
            return {"state": "waiting", "status": state}
        message = row["message"]
        if message is None:
            body = f"Wake {row['id']}. Recheck the shared result before acting."
            message = self.db.execute("""INSERT INTO inbox(sender,recipient,body,handle,sent)
                                         VALUES (?,?,?,?,?)""", (self.session, peer, body, handle, self.now)).lastrowid
            self.db.execute("UPDATE wakeups SET message=? WHERE id=?", (message, row["id"]))
        return {"state": "recorded", "new": row["message"] is None, "message": message,
                "recipient": peer, "handle": handle, "status": state}

    def submitted(self, task, handle):
        """Associate a new request with its sender without changing an existing task or claim."""
        self._register(task, implicit=True)
        self.watch(handle)

    def send(self, recipient, message, handle=None):
        """Deliver text only. A referenced check confers no execution or edit permissions."""
        self._me()
        if handle:
            self.queue.status(handle)
        peers = {p["id"] for p in self._active()} - {self.session}
        if recipient != "all" and recipient not in peers:
            raise ValueError("Unknown or inactive recipient")
        targets = peers if recipient == "all" else {recipient}
        for peer in targets:
            self.db.execute("""INSERT INTO inbox(sender,recipient,body,handle,sent) VALUES (?,?,?,?,?)""",
                            (self.session, peer, _text(message), handle, self.now))
        return sorted(targets)

    def ack(self, item):
        """Acknowledge one message or stop following a check, never another reader's copy."""
        if item.isdecimal():
            changed = self.db.execute("UPDATE inbox SET seen=? WHERE id=? AND recipient=? AND seen IS NULL",
                                      (self.now, item, self.session))
        else:
            changed = self.db.execute("DELETE FROM watches WHERE session=? AND handle=?", (self.session, item))
            self.db.execute("DELETE FROM wakeups WHERE requester=? AND handle=? AND message IS NULL",
                            (self.session, item))
            self._lost_coverage()
        if not changed.rowcount:
            raise ValueError("No matching unread message or watched check")
        return item

    def offer(self, original, path, goal):
        """Offer a specific failing test and retain the original evidence."""
        self._me()
        receipt = self.queue.status(original)
        path = self._path(path)
        if (receipt["root"] != self.root or receipt["status"] != "failed"
                or self.queue.sender(original) != self.session):
            raise ValueError("Use your own failed check in this checkout")
        file, area = _span(path)
        python = receipt["kind"] == "python" and re.fullmatch(r"tests/scripts/test_\w+[.]py", file)
        native = receipt["kind"] == "integration" and _integration_owner(self.root, file, receipt["targets"])
        if not ((python and receipt["targets"] == [file]) or native):
            raise ValueError("Use a focused integration or python request covering this test file")
        if not (Path(self.root) / file).is_file():
            raise ValueError("Name an existing test file")
        if area and file in self._me()["paths"]:
            raise ValueError("Narrow your whole-file claim with refresh before offering a range")
        self.claim([path], strict=True)
        self.db.execute("INSERT INTO repairs(original, requester, root, path, goal) VALUES (?,?,?,?,?)",
                        (original, self.session, self.root, path, _text(goal)))
        if area:
            self.db.execute("INSERT INTO repair_spans VALUES (?,?,?)",
                            (original, *self._saved(self.session, path)))
        self.watch(original)
        return original

    def _repair(self, original):
        self._me()
        row = self.db.execute("SELECT * FROM repairs WHERE original=? AND root=?",
                              (original, self.root)).fetchone()
        if not row:
            raise ValueError("Unknown repair in this checkout")
        return row

    def withdraw(self, original):
        """Close an untaken offer without releasing edits or altering the failed check."""
        job = self._repair(original)
        if job["requester"] != self.session or job["helper"] or job["replacement"]:
            raise ValueError("Only the requester can withdraw an untaken offer")
        self.db.execute("DELETE FROM repair_spans WHERE original=?", (original,))
        self.db.execute("DELETE FROM repairs WHERE original=?", (original,))
        return original

    def take(self, original):
        """Atomically transfer the exact test path to one eligible helper."""
        job = self._repair(original)
        if job["requester"] == self.session or job["helper"] or job["replacement"]:
            raise ValueError("Repair unavailable or already taken")
        path = job["path"]
        name, bounds = _span(path)
        if name.startswith("crates/") and not _integration_owner(self.root, name, self.queue.status(original)["targets"]):
            raise ValueError("The test file no longer belongs to the offered target")
        if bounds:
            saved = self.db.execute("SELECT opening,digest FROM repair_spans WHERE original=?",
                                    (original,)).fetchone()
            lines = (Path(self.root) / name).read_bytes().splitlines(keepends=True)
            matches = self._locations(saved, bounds, lines)
            if len(matches) != 1:
                raise ValueError("Repair range changed or is ambiguous. Request a fresh offer.")
            current, = matches
            path = f"{name}#L{current[0] + 1}-L{current[1]}"
        for peer in self._active():
            if peer["id"] == job["requester"] and peer["root"] == self.root:
                if (bounds and job["path"] in peer["paths"]
                        and self._saved(peer["id"], job["path"]) != saved):
                    raise ValueError("Requester has renewed this claim for a different range")
                self._set_paths(peer["id"], set(peer["paths"]) - {job["path"]})
        self.claim([path], strict=True)
        if bounds and tuple(self._saved(self.session, path)) != tuple(saved):
            raise ValueError("Repair range changed during transfer")
        self.db.execute("UPDATE repairs SET helper=?, claimed=?, path=? WHERE original=?",
                        (self.session, self.now, path, original))
        self.watch(original)
        return dict(self._repair(original))

    def handback(self, original, replacement, note):
        """Link one new covering run for both sessions. Never certify a fix automatically."""
        job = self._repair(original)
        if job["helper"] != self.session or job["replacement"] or job["path"] not in self._me()["paths"]:
            raise ValueError("Only the current test author can return this repair")
        old, new = self.queue.status(original), self.queue.status(replacement)
        covers = (set(old["targets"]) <= set(new["targets"]) if old["kind"] in agent_queue.FOCUSED
                  else old["targets"] == new["targets"])
        if (new["root"] != self.root or old["kind"] != new["kind"] or not covers
                or old["context"] != new["context"] or old["evidence"] != new["evidence"]
                or (old["stage"] in ("strict", "final") and old["stage"] != new["stage"])
                or new["submitted"] < job["claimed"] or new["stage"] in ("red", "probe")
                or any(a["started"] < job["claimed"] for a in new["attempts"])
                or new["status"] in ("blocked", "cancelled", "interrupted", "changed")):
            raise ValueError("A fresh request covering the original targets is required")
        self.db.execute("UPDATE repairs SET replacement=?, note=? WHERE original=?",
                        (replacement, _text(note), original))
        self.db.execute("DELETE FROM repair_spans WHERE original=?", (original,))
        self.watch(replacement)
        self.db.execute("INSERT OR IGNORE INTO watches VALUES (?,?,?)", (job["requester"], replacement, self.now))
        self.release([job["path"]])
        return dict(self._repair(original))

    def prune(self, cutoff):
        """Retain original failures while a repair or a recent subscription still refers to them."""
        for row in self.db.execute("""SELECT original, replacement FROM repairs
                                     WHERE replacement IS NOT NULL AND claimed<?""", (cutoff,)).fetchall():
            try:
                finished = self.queue.status(row["replacement"])["finished"]
            except ValueError:
                finished = 0
            if finished is not None and finished < cutoff:
                self.db.execute("DELETE FROM repairs WHERE original=?", (row["original"],))
        keep = {row[0] for row in self.db.execute("""
            SELECT original FROM repairs UNION SELECT replacement FROM repairs WHERE replacement IS NOT NULL
            UNION SELECT handle FROM watches WHERE created>=?
        """, (cutoff,))}
        return self.queue.prune(cutoff, preserve=keep)

    def _launch(self):
        try:
            data = json.loads((self.home / "active.json").read_text(encoding="utf-8"))
            if not re.fullmatch("[0-9a-f]{32}", data["id"]):
                raise ValueError("Unrecognized active check")
            directory = self.home / data["id"]
            info = {"attempt": data["id"], "root": data["root"], "supervisor": data["pid"]}
            if data.get("session"):
                info["session"] = data["session"]
            if (directory / "local.json").is_file():
                note = json.loads((directory / "local.json").read_text(encoding="utf-8"))
                info.update(task=note["task"], session=note["session"], kind="local")
            if (directory / "first.json").is_file():
                info["first"] = json.loads((directory / "first.json").read_text(encoding="utf-8"))
            return info
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError):
            return {"error": "Unverified launch record. Check ownership before proceeding."}

    def status(self, brief=False, *, progress=False):
        """Read the directory, open offers and personal inbox without consuming messages."""
        messages = self.db.execute("SELECT * FROM inbox WHERE recipient=? AND seen IS NULL ORDER BY id",
                                   (self.session,))
        jobs = self.db.execute("SELECT * FROM repairs WHERE replacement IS NULL OR requester=? OR helper=?",
                               (self.session, self.session))
        watched = self.db.execute("SELECT handle FROM watches WHERE session=? ORDER BY created", (self.session,))
        checks, active = self.queue.overview((row[0] for row in watched), progress=progress)
        sessions = self._active()
        if brief:
            for peer in sessions:
                peer["claims"] = len(peer.pop("paths"))
                peer["checkout"] = "here" if peer.pop("root") == self.root else "other"
                peer.pop("updated")
            for check in active:
                check["checkout"] = "here" if check.pop("root") == self.root else "other"
        state = {"self": self.session, "sessions": sessions, "inbox": list(map(dict, messages)),
                 "repairs": list(map(dict, jobs)), "checks": checks, "outstanding": active,
                 "launch": self._launch()}
        wakeups = self.db.execute("""SELECT id,handle,requester,lead,expires FROM wakeups
                                     WHERE root=? AND (lead=? OR requester=?) AND message IS NULL ORDER BY id""",
                                  (self.root, self.session, self.session))
        pending = [dict(row, status=self.queue.state(row["handle"])) for row in wakeups]
        if pending:
            state["wakeups"] = pending
        return state

    def _selected(self, handle):
        me = self._me()
        if not self.db.execute("SELECT 1 FROM watches WHERE session=? AND handle=?",
                               (self.session, handle)).fetchone() and self.queue.sender(handle) != self.session:
            raise ValueError("Watch the selected handle first")
        check = self.queue.progress(handle)
        if latest := check.get("latest"):
            active = self._launch()
            if active and active.get("error"):
                check["error"] = active["error"]
            elif active and active["attempt"] == latest["id"] and "first" in active:
                check["first"] = active["first"]
        messages = self.db.execute("SELECT * FROM inbox WHERE recipient=? AND seen IS NULL ORDER BY id",
                                   (self.session,))
        return {"self": self.session, "task": me["task"], "inbox": list(map(dict, messages)), "check": check}

    @staticmethod
    def _cursor(facts):
        return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()[:24]

    def pulse(self, since=None, handle=None):
        """Return a new snapshot unless it matches the caller's last observation."""
        if handle is not None:
            state = self._selected(handle)
            digest = self._cursor((self.root, state))
            return {"unchanged": True} if digest == since else dict(state, cursor=digest)
        state = self.status(progress=True)
        for peer in state["sessions"]:
            peer.pop("updated")
        # A refreshed range can protect different content at the same coordinates.
        spans = self.db.execute("""
            SELECT session, path, hex(opening), hex(digest), hex(version)
            FROM spans LEFT JOIN span_versions USING(session, path)
            ORDER BY session, path
        """)
        facts = (self.root, state, list(map(tuple, spans)))
        digest = self._cursor(facts)
        if digest == since:
            return {"unchanged": True}
        for group in ("sessions", "repairs", "outstanding"):
            for entry in state[group]:
                self._shorten_root(entry)
        if state["launch"]:
            self._shorten_root(state["launch"])
        return dict(state, cursor=digest)

    def _shorten_root(self, entry):
        root = entry.get("root")
        if not isinstance(root, str) or not os.path.isabs(root):
            return
        try:
            relative = os.path.relpath(root, self.root)
        except ValueError:
            return
        if len(relative) < len(root) and os.path.normpath(os.path.join(self.root, relative)) == root:
            entry["root"] = relative


def _pulse(since, wait, handle=None):
    if not 0 <= wait <= 300 or (wait and not since):
        raise ValueError("Use --wait with --since and a duration of 0 to 300 seconds")
    deadline = time.monotonic() + wait
    session = identity()
    while True:
        with Board(HOME, ROOT, session) as board:
            result = board.pulse(since, handle)
        remaining = deadline - time.monotonic()
        if not result.get("unchanged") or remaining <= 0:
            return result
        time.sleep(min(1, remaining))


def main(argv=None):
    """Interact with peers on this OS account. No command starts a build or test."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, fields in {"join": ("task", "paths*"), "claim": ("paths+",), "release": ("paths+",),
                           "sync": ("task", "paths*"), "finish": (),
                           "refresh": ("previous", "current"),
                           "status": (), "watch": ("handle",), "ack": ("item",),
                           "park": ("lead", "handle"), "wake": ("number",), "unpark": ("number",),
                           "offer": ("original", "path", "goal"), "take": ("original",),
                           "withdraw": ("original",),
                           "handback": ("original", "replacement", "note")}.items():
        child = commands.add_parser(action)
        if action == "status":
            child.add_argument("--brief", action="store_true", help="Show claim counts instead of full paths")
        if action == "watch":
            child.add_argument("--cover", action="store_true", help="Accept one handoff from the active requester")
        for field in fields:
            child.add_argument(field.rstrip("*+"), nargs=field[-1] if field[-1] in "*+" else None)
    commands.add_parser("leave").set_defaults(action="release", paths=[])
    pulse = commands.add_parser("pulse", help="Refresh on change, without acknowledging messages")
    pulse.add_argument("--since", help="Cursor from the last successful observation")
    pulse.add_argument("--handle", help="Watch one assigned check and all personal messages")
    pulse.add_argument("--wait", type=int, default=0, help="Foreground wait in seconds, up to 300")
    send = commands.add_parser("send")
    send.add_argument("recipient")
    send.add_argument("message")
    send.add_argument("--handle")
    args = vars(parser.parse_args(argv))
    try:
        action = args.pop("action")
        if action == "pulse":
            result = _pulse(**args)
            print(json.dumps(result, separators=(",", ":")))
            return 0
        with Board(HOME, ROOT, identity()) as board:
            result = getattr(board, action)(**args)
        print(json.dumps(result, indent=None if args.get("brief") or action in ("sync", "finish") else 2))
        if isinstance(result, dict) and (result.get("conflicts") or result.get("open")):
            return 3
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"Coordination failed: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
