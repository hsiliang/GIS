"""Run small, idempotent steps and record them in the job store.

A step is skipped when its fingerprint (inputs, parameters, code) is unchanged
and every recorded output still has the recorded hash.
"""
import inspect
import threading
import time
from pathlib import Path

from .atomic import canonical_json, sha256_file, sha256_text, write_text
from .retry import NeedsHuman, RetryableError, wait_for_network_window


class Step:
    """One unit of work. `run(ctx)` writes the files in `outputs` and returns nothing.

    inputs:  files whose content decides the result (a missing one is an error)
    params:  JSON values that decide the result
    code:    extra modules/functions whose source decides the result
    network: do not start inside the daily quiet window
    """

    def __init__(self, job_id, run, outputs, inputs=(), params=None, code=(), network=False):
        self.job_id, self.run, self.network = job_id, run, network
        self.outputs = [Path(p) for p in outputs]
        self.inputs = [Path(p) for p in inputs]
        self.params, self.code = params or {}, (inspect.getmodule(run) or run, *code)

    def fingerprint(self, base):
        source = sorted({sha256_file(inspect.getsourcefile(c)) for c in self.code})
        return sha256_text(canonical_json({
            "job": self.job_id, "params": self.params, "code": source,
            "inputs": {_rel(p, base): sha256_file(p) for p in self.inputs},
            "outputs": [_rel(p, base) for p in self.outputs],
        }))


class Context:
    def __init__(self, store, step):
        self._store, self._id = store, step.job_id
        self.step = step
        self.resume = store.get(step.job_id)["checkpoint"]

    def checkpoint(self, data):
        """Save progress. After a crash the next run sees it as ctx.resume."""
        self._store.checkpoint(self._id, data)


class _Heartbeat:
    """Renew the lease from a second connection while a long step runs."""

    def __init__(self, store, job_id, db_path):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, args=(store, job_id, db_path), daemon=True)

    def _loop(self, store, job_id, db_path):
        from .state import JobStore, LeaseLost
        mine = JobStore(db_path, store.lease_s, store.clock)
        mine.owner = store.owner
        try:
            while not self.stop.wait(store.lease_s / 3):
                mine.heartbeat(job_id)
        except LeaseLost:
            pass
        finally:
            mine.close()

    def __enter__(self):
        self.thread.start()

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def _rel(path, base):
    path, base = Path(path).resolve(), Path(base).resolve()
    return path.relative_to(base).as_posix() if path.is_relative_to(base) else path.name


class Runner:
    def __init__(self, store, base, quiet=None, sleep=time.sleep, log=print, heartbeat=True):
        self.store, self.base, self.quiet = store, Path(base), quiet
        self.sleep, self.log, self.heartbeat = sleep, log, heartbeat
        self.db_path = store.db.execute("PRAGMA database_list").fetchone()["file"]

    def _outputs_ok(self, job):
        recorded = job["outputs"] or {}
        return bool(recorded) and all(
            (self.base / rel).is_file() and sha256_file(self.base / rel) == digest
            for rel, digest in recorded.items())

    def run(self, step, force=False):
        """Return 'skipped', 'done', 'busy', 'failed' or 'needs_human'."""
        self.store.reclaim()
        outside = [p.name for p in step.outputs if not p.resolve().is_relative_to(self.base.resolve())]
        if outside:
            raise ValueError(f"{step.job_id}: outputs outside the workspace: {outside}")
        fp = step.fingerprint(self.base)
        job = self.store.get(step.job_id)
        if not force and job and job["fingerprint"] == fp:
            if job["status"] == "done" and self._outputs_ok(job):
                self.log(f"skip  {step.job_id}")
                return "skipped"
            if job["status"] == "needs_human":
                self.log(f"park  {step.job_id}: {job['message']}")
                return "needs_human"
        if step.network and self.quiet:
            waited = wait_for_network_window(self.quiet, self.sleep)
            if waited:
                self.log(f"waited {waited:.0f} s for the network window")
        if not self.store.claim(step.job_id, fp):
            self.log(f"busy  {step.job_id}")
            return "busy"
        self.log(f"start {step.job_id}")
        try:
            if self.heartbeat:
                with _Heartbeat(self.store, step.job_id, self.db_path):
                    step.run(Context(self.store, step))
            else:
                step.run(Context(self.store, step))
            missing = [p.name for p in step.outputs if not p.is_file()]
            if missing:
                raise RuntimeError(f"step finished without its outputs: {missing}")
        except NeedsHuman as e:
            self.store.finish(step.job_id, "needs_human", message=str(e))
            self.log(f"park  {step.job_id}: {e}")
            return "needs_human"
        except Exception as e:
            # Only the type and our own messages are kept; other errors may quote private values.
            known = isinstance(e, (RetryableError, RuntimeError))
            text = f"{type(e).__name__}: {e}" if known else type(e).__name__
            self.store.finish(step.job_id, "failed", message=text)
            self.log(f"fail  {step.job_id}: {text}")
            return "failed"
        self.store.finish(step.job_id, "done", outputs={_rel(p, self.base): sha256_file(p) for p in step.outputs})
        self.log(f"done  {step.job_id}")
        return "done"


def write_handoff(store, path, next_command, notes=()):
    """state/HANDOFF.md: what is done, what is not, and the next command (plan F.3)."""
    jobs = store.all()
    lines = ["# HANDOFF", "", f"Next command: `{next_command}`", ""]
    for status in ("done", "running", "pending", "failed", "needs_human"):
        group = [j for j in jobs if j["status"] == status]
        lines += [f"## {status} ({len(group)})", ""]
        lines += [f"- {j['job_id']}" + (f": {j['message']}" if j["message"] else "") for j in group] + [""]
    if notes:
        lines += ["## Open questions", "", *[f"- {n}" for n in notes], ""]
    write_text(path, "\n".join(lines))
