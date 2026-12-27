#!/usr/bin/env python3
"""Workspace commands for the pilot. Safe to stop and repeat at any time.

  run.py init            create the folders and the state database, validate the config
  run.py fetch [NAME..]  download the open sources (T10); finished ones are skipped
  run.py tiles [LAYER..] download the NLSC map tiles (T11), slowly; finished blocks are skipped
  run.py status          list jobs and refresh state/HANDOFF.md
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pilot.common import config as cfgmod
from pilot.common.crs import load_center
from pilot.common.dataset import require_private
from pilot.common.runner import Runner, write_handoff
from pilot.common.state import JobStore
from pilot.fetch import open_sources, tiles

CMD = ".venv/bin/python scripts/pilot/run.py"


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=cfgmod.DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    p = sub.add_parser("fetch")
    p.add_argument("names", nargs="*")
    p.add_argument("--force", action="store_true", help="run the step again; intact files are still kept")
    p = sub.add_parser("tiles")
    p.add_argument("names", nargs="*")
    sub.add_parser("status")
    args = ap.parse_args(argv)

    config = cfgmod.load(args.config)
    ws = cfgmod.Workspace(config, root)
    for path in (ws.raw, ws.work):
        require_private(path / "x", root)
    ws.create()
    state = config["state"]
    with JobStore(ws.work / state["db"], state["lease_s"]) as store:
        results = []
        if args.cmd == "fetch":
            steps = {s.job_id.split("/")[1]: s for s in open_sources.steps(ws, load_center(ws.center))}
            unknown = set(args.names) - set(steps)
            if unknown:
                ap.error(f"unknown source {sorted(unknown)}; known: {sorted(steps)}")
            runner = Runner(store, ws.root, config["network"]["quiet"])
            results = [runner.run(steps[n], args.force) for n in args.names or steps]
        if args.cmd == "tiles":
            unknown = set(args.names) - set(config["tiles"]["layers"])
            if unknown:
                ap.error(f"unknown layer {sorted(unknown)}; known: {sorted(config['tiles']['layers'])}")
            steps = tiles.steps(ws, load_center(ws.center))
            runner = Runner(store, ws.root, config["network"]["quiet"])
            for s in steps:
                if not args.names or s.job_id.split("/")[1] in args.names:
                    results.append(runner.run(s))
                    if results[-1] == "failed":
                        break  # the server is refusing or away: do not hammer it with the next block
        store.reclaim()
        jobs = store.all()
        open_jobs = [j for j in jobs if j["status"] != "done"]
        write_handoff(store, ws.work / state["handoff"], f"{CMD} fetch" if open_jobs or not jobs else f"{CMD} status")
        for j in jobs:
            print(f"{j['status']:12} {j['job_id']}  attempts={j['attempts']}" + (f"  {j['message']}" if j["message"] else ""))
        print("workspace ready" if args.cmd == "init" else f"{len(jobs) - len(open_jobs)}/{len(jobs)} jobs done")
    return 1 if set(results) & {"failed", "busy"} else 0


if __name__ == "__main__":
    sys.exit(main())
