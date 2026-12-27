"""Job state in SQLite: pending / running / done / failed / needs_human, with leases."""
import json
import os
import sqlite3
import time
import uuid
from pathlib import Path

STATUSES = ("pending", "running", "done", "failed", "needs_human")

SQL = """
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY,
  status TEXT NOT NULL CHECK (status IN ('pending','running','done','failed','needs_human')),
  fingerprint TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  owner TEXT,
  lease_until REAL,
  checkpoint TEXT,
  outputs TEXT,
  message TEXT,
  updated REAL NOT NULL
);
"""


class LeaseLost(RuntimeError):
    """Another worker took the job over; this one must stop writing."""


class JobStore:
    def __init__(self, path, lease_s=900, clock=time.time):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.clock, self.lease_s = clock, lease_s
        self.owner = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SQL)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def get(self, job_id):
        row = self.db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            return None
        job = dict(row)
        for key in ("checkpoint", "outputs"):
            job[key] = json.loads(job[key]) if job[key] else None
        return job

    def all(self):
        ids = [r[0] for r in self.db.execute("SELECT job_id FROM jobs ORDER BY job_id")]
        return [self.get(i) for i in ids]

    def reclaim(self):
        """Return jobs whose lease ran out (killed process, closed laptop) to pending."""
        now = self.clock()
        return self.db.execute(
            "UPDATE jobs SET status='pending', owner=NULL, lease_until=NULL, updated=? "
            "WHERE status='running' AND lease_until<?", (now, now)).rowcount

    def claim(self, job_id, fingerprint):
        """Atomically start a job. False if another live worker holds it.

        A checkpoint survives only while the fingerprint is unchanged.
        """
        now = self.clock()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            job = self.get(job_id)
            if job and job["status"] == "running" and job["lease_until"] >= now:
                self.db.execute("ROLLBACK")
                return False
            same = bool(job) and job["fingerprint"] == fingerprint
            self.db.execute(
                "INSERT INTO jobs (job_id,status,fingerprint,attempts,owner,lease_until,checkpoint,updated) "
                "VALUES (?,'running',?,?,?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET status='running',"
                "fingerprint=excluded.fingerprint,attempts=excluded.attempts,owner=excluded.owner,"
                "lease_until=excluded.lease_until,checkpoint=excluded.checkpoint,outputs=NULL,message=NULL,"
                "updated=excluded.updated",
                (job_id, fingerprint, (job["attempts"] if same else 0) + 1, self.owner, now + self.lease_s,
                 json.dumps(job["checkpoint"]) if same and job["checkpoint"] is not None else None, now))
            self.db.execute("COMMIT")
            return True
        except BaseException:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def _owned_update(self, job_id, assignments, values):
        n = self.db.execute(
            f"UPDATE jobs SET {assignments}, updated=? WHERE job_id=? AND status='running' AND owner=?",
            (*values, self.clock(), job_id, self.owner)).rowcount
        if n != 1:
            raise LeaseLost(job_id)

    def heartbeat(self, job_id):
        self._owned_update(job_id, "lease_until=?", (self.clock() + self.lease_s,))

    def checkpoint(self, job_id, data):
        self._owned_update(job_id, "checkpoint=?, lease_until=?",
                           (json.dumps(data, sort_keys=True), self.clock() + self.lease_s))

    def finish(self, job_id, status, outputs=None, message=None):
        if status not in ("done", "failed", "needs_human"):
            raise ValueError(status)
        extra = ", checkpoint=NULL" if status == "done" else ""
        self._owned_update(job_id, "status=?, outputs=?, message=?, owner=NULL, lease_until=NULL" + extra,
                           (status, json.dumps(outputs, sort_keys=True) if outputs is not None else None, message))
