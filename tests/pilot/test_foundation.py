import csv
import datetime
import http.server
import json
import os
import re
import signal
import socketserver
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from unittest import mock

from .helpers import FAKE_LAT, FAKE_LON, QUICK, ROOT, TempCase

from pilot import check_privacy, media_inventory
from pilot.common import atomic, config, crs, download, ids, retry, schema
from pilot.common.runner import Runner, Step, write_handoff
from pilot.common.state import JobStore, LeaseLost
from pilot.fetch import open_sources
from shapely.geometry import box


class ConfigAndSchemas(TempCase):
    def test_project_config_is_valid(self):
        self.assertEqual(config.load()["pilot_id"], "P1")

    def test_config_with_a_missing_or_unknown_field_is_rejected(self):
        good = config.load()
        for change in (lambda c: c["network"].pop("retry"), lambda c: c["area"].update(typo_m=1)):
            c = json.loads(json.dumps(good))
            change(c)
            (self.tmp / "c.yaml").write_text(json.dumps(c))
            with self.assertRaises(schema.SchemaError):
                config.load(self.tmp / "c.yaml")

    def test_paths_cannot_leave_the_project(self):
        c = config.load()
        c["paths"]["work"] = "../elsewhere"
        with self.assertRaises(ValueError):
            config.Workspace(c, self.tmp)

    def test_every_schema_uses_supported_keywords_only(self):
        def walk(s):
            schema.errors(None, {k: v for k, v in s.items() if k not in ("type", "$ref")})
            for v in [*s.get("properties", {}).values(), *s.get("$defs", {}).values(), s.get("items"),
                      s.get("additionalProperties")]:
                if isinstance(v, dict):
                    walk(v)
        files = sorted(schema.SCHEMA_DIR.glob("*.schema.json"))
        self.assertGreater(len(files), 10)
        for f in files:
            walk(atomic.read_json(f))

    def test_unsupported_keyword_is_an_error(self):
        with self.assertRaises(schema.SchemaError):
            schema.errors(1, {"multipleOf": 2})

    def test_errors_do_not_echo_values(self):
        found = schema.errors({"a": "SECRET"}, {"type": "object", "properties": {"a": {"type": "integer"}}})
        self.assertEqual(found, ["$.a: expected integer"])

    def test_boolean_is_not_a_number(self):
        self.assertTrue(schema.errors(True, {"type": "integer"}))


class Atomic(TempCase):
    def test_failed_write_leaves_the_old_file(self):
        p = self.tmp / "a.json"
        atomic.write_json(p, {"v": 1})
        with self.assertRaises(RuntimeError):
            with atomic.atomic_path(p) as part:
                part.write_text("half")
                raise RuntimeError
        self.assertEqual(atomic.read_json(p), {"v": 1})
        self.assertEqual([f.name for f in self.tmp.iterdir()], ["a.json"])

    def test_canonical_json_ignores_key_order(self):
        self.assertEqual(atomic.canonical_json({"a": 1, "b": 2}), atomic.canonical_json({"b": 2, "a": 1}))


class Coordinates(TempCase):
    def center(self):
        x, y = crs.to_tm2(FAKE_LON, FAKE_LAT)
        return crs.Center(x, y, 500)

    def test_degree_length_matches_the_ellipsoid(self):
        # Plan A.2: about 110,773 m per degree of latitude near 25 N, times the TM2 scale 0.9999.
        a, b = crs.to_tm2(121, 24.5), crs.to_tm2(121, 25.5)
        self.assertAlmostEqual((b[1] - a[1]) / 0.9999, 110773, delta=5)

    def test_center_never_shows_itself(self):
        c = self.center()
        self.assertEqual(repr(c), "Center(<private>)")
        self.assertNotIn(str(int(c.x)), f"{c} {[c]}")

    def test_bbox_is_rounded_outwards_and_contains_the_circle(self):
        c = self.center()
        s, w, n, e = box_ = crs.fetch_bbox(c, 400)
        for v in box_:
            self.assertAlmostEqual(v * 100, round(v * 100), places=6)
        for dx, dy in ((900, 0), (-900, 0), (0, 900), (0, -900)):
            lon, lat = crs.to_wgs84(c.x + dx, c.y + dy)
            self.assertTrue(s <= lat <= n and w <= lon <= e)

    def test_frame_origin_is_a_grid_corner(self):
        ox, oy = crs.frame_origin(self.center())
        self.assertEqual((ox % 1000, oy % 1000), (0, 0))


class Retry(unittest.TestCase):
    def test_backoff_doubles_to_the_cap_and_outlasts_forty_minutes(self):
        d = list(retry.delays({**QUICK, "jitter": 0}))
        self.assertEqual(d[:8], [5, 10, 20, 40, 80, 160, 300, 300])
        self.assertGreaterEqual(sum(d), 2400)

    def test_ten_minute_outage_is_survived(self):
        clock = [0.0]

        def fetch():
            if clock[0] < 600:
                raise retry.RetryableError("down")
            return "ok"
        self.assertEqual(retry.retry(fetch, QUICK, sleep=lambda s: clock.__setitem__(0, clock[0] + s)), "ok")

    def test_permanent_error_is_not_retried(self):
        calls = []

        def fetch():
            calls.append(1)
            raise retry.PermanentError("404")
        with self.assertRaises(retry.PermanentError):
            retry.retry(fetch, QUICK, sleep=lambda s: self.fail("slept"))
        self.assertEqual(len(calls), 1)

    def test_quiet_window(self):
        q = {"start": "03:50", "end": "04:20", "timezone": "Asia/Taipei"}
        at = lambda h, m: retry.quiet_wait(q, datetime.datetime(2026, 1, 1, h, m))
        self.assertEqual([at(3, 49), at(3, 50), at(4, 0), at(4, 20)], [0, 1800, 1200, 0])


class State(TempCase):
    def store(self, clock=time.time, lease=100):
        s = JobStore(self.tmp / "jobs.sqlite", lease, clock)
        self.addCleanup(s.close)
        return s

    def test_lease_expiry_returns_the_job_and_locks_out_the_old_worker(self):
        now = [0.0]
        a, b = self.store(lambda: now[0]), self.store(lambda: now[0])
        self.assertTrue(a.claim("j", "f"))
        a.checkpoint("j", {"tile": 7})
        self.assertFalse(b.claim("j", "f"))
        now[0] = 101
        self.assertEqual(b.reclaim(), 1)
        self.assertEqual(b.get("j")["status"], "pending")
        self.assertTrue(b.claim("j", "f"))
        self.assertEqual(b.get("j")["checkpoint"], {"tile": 7})
        with self.assertRaises(LeaseLost):
            a.finish("j", "done")

    def test_new_inputs_drop_the_checkpoint_and_the_attempt_count(self):
        s = self.store()
        s.claim("j", "f1")
        s.checkpoint("j", 5)
        s.finish("j", "failed", message="x")
        s.claim("j", "f2")
        self.assertEqual((s.get("j")["checkpoint"], s.get("j")["attempts"]), (None, 1))


class Running(TempCase):
    def setUp(self):
        super().setUp()
        self.store = JobStore(self.tmp / "jobs.sqlite")
        self.addCleanup(self.store.close)
        self.runner = Runner(self.store, self.tmp, log=lambda m: None)
        self.src, self.out, self.calls = self.tmp / "in.txt", self.tmp / "out.txt", 0
        self.src.write_text("1")

    def step(self, fail=None, **kw):
        def run(ctx):
            self.calls += 1
            if fail:
                raise fail
            atomic.write_text(self.out, self.src.read_text())
        return Step("s", run, [self.out], [self.src], **kw)

    def test_skips_until_something_changes(self):
        self.assertEqual([self.runner.run(self.step()) for _ in range(2)], ["done", "skipped"])
        self.src.write_text("2")
        self.assertEqual(self.runner.run(self.step()), "done")
        self.assertEqual(self.runner.run(self.step(params={"a": 1})), "done")
        self.out.write_text("damaged")
        self.assertEqual(self.runner.run(self.step(params={"a": 1})), "done")
        self.assertEqual((self.calls, self.out.read_text()), (4, "2"))

    def test_failure_is_recorded_and_retried_next_time(self):
        self.assertEqual(self.runner.run(self.step(RuntimeError("no"))), "failed")
        self.assertEqual(self.runner.run(self.step()), "done")
        self.assertEqual(self.store.get("s")["attempts"], 2)

    def test_unexpected_errors_are_stored_without_their_text(self):
        self.runner.run(self.step(ValueError("23.123456")))
        self.assertEqual(self.store.get("s")["message"], "ValueError")

    def test_needs_human_is_parked(self):
        self.assertEqual(self.runner.run(self.step(retry.NeedsHuman("which one?"))), "needs_human")
        self.assertEqual(self.runner.run(self.step()), "needs_human")
        self.assertEqual(self.calls, 1)

    def test_step_without_its_output_fails(self):
        self.assertEqual(self.runner.run(Step("n", lambda ctx: None, [self.tmp / "no"])), "failed")

    def test_output_outside_the_workspace_is_refused(self):
        with self.assertRaises(ValueError):
            self.runner.run(Step("n", lambda ctx: None, [self.tmp.parent / "no"]))

    def test_network_step_waits_for_the_window(self):
        slept = []
        r = Runner(self.store, self.tmp, {"start": "00:00", "end": "23:59", "timezone": "Asia/Taipei"}, slept.append,
                   lambda m: None)
        r.run(self.step(network=True))
        self.assertEqual(len(slept), 1)

    def test_heartbeat_keeps_a_long_step_alive(self):
        store = JobStore(self.tmp / "hb.sqlite", lease_s=0.3)
        self.addCleanup(store.close)

        def run(ctx):
            time.sleep(1.0)
            self.assertEqual(store.reclaim(), 0)
            atomic.write_text(self.out, "x")
        self.assertEqual(Runner(store, self.tmp, log=lambda m: None).run(Step("hb", run, [self.out])), "done")

    def test_handoff_lists_jobs(self):
        self.runner.run(self.step(RuntimeError("no")))
        write_handoff(self.store, self.tmp / "H.md", "next", ["ask"])
        text = (self.tmp / "H.md").read_text()
        for part in ("`next`", "failed (1)", "s: RuntimeError: no", "- ask"):
            self.assertIn(part, text)

    def test_killed_process_resumes_from_its_checkpoint(self):
        """SIGKILL in the middle of a job; the second process continues and does each unit once."""
        code = textwrap.dedent(f"""
            import sys, time
            from pathlib import Path
            sys.path.insert(0, {str(ROOT / 'scripts')!r})
            from pilot.common.atomic import write_text
            from pilot.common.runner import Runner, Step
            from pilot.common.state import JobStore
            base = Path({str(self.tmp)!r})
            def run(ctx):
                for i in range(ctx.resume or 0, 6):
                    with open(base / "units.log", "a") as f: f.write(f"{{i}}\\n")
                    ctx.checkpoint(i + 1)
                    if i == 2 and sys.argv[1] == "hang":
                        print("ready", flush=True); time.sleep(60)
                write_text(base / "o.txt", "all")
            s = JobStore(base / "kill.sqlite", lease_s=1)
            print(Runner(s, base, log=lambda m: None).run(Step("k", run, [base / "o.txt"])))
        """)
        script = self.tmp / "job.py"
        script.write_text(code)
        p = subprocess.Popen([sys.executable, str(script), "hang"], stdout=subprocess.PIPE, text=True)
        self.assertEqual(p.stdout.readline().strip(), "ready")
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        p.stdout.close()
        self.assertFalse((self.tmp / "o.txt").exists())
        time.sleep(1.1)
        again = subprocess.run([sys.executable, str(script), "go"], capture_output=True, text=True)
        self.assertEqual(again.stdout.strip(), "done", again.stderr)
        self.assertEqual((self.tmp / "units.log").read_text().split(), list("012345"))


class Server(http.server.BaseHTTPRequestHandler):
    """Range server that can cut connections, refuse, or change its file."""
    body, etag, script, seen = b"", '"v1"', [], []

    def log_message(self, *a):
        pass

    def do_GET(self):
        cls = type(self)
        rng = self.headers.get("Range")
        cls.seen.append({"range": rng, "agent": self.headers.get("User-Agent")})
        act = cls.script.pop(0) if cls.script else "ok"
        if isinstance(act, int):
            self.send_response(act)
            self.end_headers()
            return
        start = 0
        if rng and self.headers.get("If-Range", cls.etag) == cls.etag:
            start = int(re.match(r"bytes=(\d+)-", rng)[1])
        if start and start >= len(cls.body):
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(cls.body)}")
            self.end_headers()
            return
        data = cls.body[start:]
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(cls.body) - 1}/{len(cls.body)}")
        self.send_header("ETag", cls.etag)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data[:len(data) // 2] if act == "cut" else data)

    do_POST = do_GET


class Downloads(TempCase):
    def setUp(self):
        super().setUp()
        Server.body, Server.etag, Server.script, Server.seen = os.urandom(200_000), '"v1"', [], []
        # Not HTTPServer: that one does a reverse DNS lookup, which can take half a minute.
        srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.url, self.dest, self.slept = f"http://127.0.0.1:{srv.server_address[1]}/f", self.tmp / "f.bin", []

    def get(self, **kw):
        return download.download(self.url, self.dest, source_id="t", licence="x", attribution="y", policy=QUICK,
                                 sleep=self.slept.append, min_interval=0, **kw)

    def test_cut_connection_is_continued_not_restarted(self):
        Server.script = ["cut", 503, "ok"]
        rec = self.get()
        self.assertEqual(self.dest.read_bytes(), Server.body)
        self.assertEqual([s["range"] for s in Server.seen], [None, "bytes=100000-", "bytes=100000-"])
        self.assertEqual({s["agent"] for s in Server.seen}, {"gis-fetch/1.0"})
        self.assertEqual(rec["sha256"], atomic.sha256_file(self.dest))
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["f.bin", "f.bin.source.json"])

    def test_file_that_changed_on_the_server_is_not_spliced(self):
        Server.script = ["cut"]
        old = Server.body

        def change(seconds):
            Server.body, Server.etag = os.urandom(150_000), '"v2"'
        download.download(self.url, self.dest, source_id="t", licence="x", attribution="y", policy=QUICK,
                          sleep=lambda s: change(s) if Server.body is old else None, min_interval=0)
        self.assertEqual(self.dest.read_bytes(), Server.body)

    def test_complete_part_file_is_accepted(self):
        (self.tmp / "f.bin.part").write_bytes(Server.body)
        self.get()
        self.assertEqual(self.dest.read_bytes(), Server.body)

    def test_intact_file_is_not_fetched_again_and_a_damaged_one_is(self):
        self.get()
        self.get()
        self.assertEqual(len(Server.seen), 1)
        self.dest.write_bytes(b"damaged")
        self.get()
        self.assertEqual(self.dest.read_bytes(), Server.body)

    def test_not_found_stops_at_once(self):
        Server.script = [404]
        with self.assertRaises(retry.PermanentError):
            self.get()
        self.assertEqual((len(Server.seen), self.slept, list(self.tmp.iterdir())), (1, [], []))

    def test_no_connection_is_retried_for_forty_minutes(self):
        self.url = "http://127.0.0.1:9/none"
        with self.assertRaises(retry.RetryableError):
            self.get()
        self.assertGreaterEqual(sum(self.slept), 2400)

    def test_post_answers_are_never_continued(self):
        Server.script = ["cut", "ok"]
        self.get(data={"data": "q"})
        self.assertEqual([s["range"] for s in Server.seen], [None, None])
        self.assertEqual(self.dest.read_bytes(), Server.body)

    def test_personal_columns_never_reach_the_kept_file(self):
        Server.body = "\ufeffid,owner,height\n1,Somebody,12\n".encode()
        self.get(transform=open_sources.drop_columns(["owner"]))
        self.assertEqual(list(csv.reader(self.dest.read_text().splitlines())), [["id", "height"], ["1", "12"]])
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["f.bin", "f.bin.source.json"])

    def test_renamed_personal_column_stops_the_import(self):
        Server.body = b"id,owner_name\n1,Somebody\n"
        with self.assertRaises(retry.PermanentError):
            self.get(transform=open_sources.drop_columns(["owner"]))
        self.assertEqual(list(self.tmp.iterdir()), [])


class FetchChecks(TempCase):
    def test_busy_map_server_is_retried_and_empty_answer_is_not(self):
        p = self.tmp / "o.json"
        for text, err in (("<html>busy</html>", retry.RetryableError),
                          ('{"elements":[1],"remark":"runtime error"}', retry.RetryableError),
                          ('{"elements":[]}', retry.PermanentError)):
            p.write_text(text)
            with self.assertRaises(err):
                open_sources.check_overpass(p)

    def test_query_holds_only_the_rounded_box(self):
        q = open_sources.overpass_query((22.99, 118.98, 23.02, 119.01))
        self.assertEqual(set(re.findall(r"\d+\.\d+", q)), {"22.99", "118.98", "23.02", "119.01"})

    def test_dem_index_must_match_once_and_stay_on_its_host(self):
        p = self.tmp / "i.csv"
        p.write_text("圖資名稱,連結網址\n甲(1),https://www.tgos.tw:443/a/甲(1).zip\n乙,https://evil.example/x\n")
        self.assertEqual(open_sources.find_in_index(p, "甲"), "https://www.tgos.tw:443/a/%E7%94%B2%281%29.zip")
        for match in ("乙", "丙"):
            with self.assertRaises(retry.PermanentError):
                open_sources.find_in_index(p, match)


class StableIds(TempCase):
    def reg(self):
        return ids.IdRegistry(self.tmp / "ids.json")

    def test_ids_do_not_depend_on_input_order_and_are_never_reused(self):
        a, b = self.reg().assign("building", ["b", "a", "c"]), self.reg().assign("building", ["c", "b", "a"])
        self.assertEqual(a, b)
        self.assertEqual(a["a"], "P1-B00001")
        r = self.reg()
        r.assign("building", ["a", "b"])
        r.save()
        self.assertEqual(self.reg().assign("building", ["0", "b"]), {"0": "P1-B00003", "b": "P1-B00002"})

    def test_correction_keeps_split_and_merge_record_lineage(self):
        r = self.reg()
        old_ids = r.assign("building", ["a", "b", "c", "d"])
        old = {old_ids["a"]: box(0, 0, 10, 10), old_ids["b"]: box(20, 0, 40, 10),
               old_ids["c"]: box(50, 0, 60, 10), old_ids["d"]: box(60, 0, 65, 10)}
        new = {"a2": box(0.2, 0, 10.2, 10), "b1": box(20, 0, 30, 9), "b2": box(30, 0, 40, 9),
               "cd": box(50, 0, 65, 10), "e": box(90, 0, 99, 9)}
        got = r.update_footprints(old, new)
        obj = r.data["objects"]
        self.assertEqual(got["a2"], old_ids["a"])
        for k in ("b1", "b2"):
            self.assertNotEqual(got[k], old_ids["b"])
            self.assertEqual(obj[got[k]]["supersedes"], [old_ids["b"]])
        self.assertEqual((got["cd"], obj[got["cd"]]["supersedes"]), (old_ids["c"], [old_ids["d"]]))
        self.assertEqual((obj[old_ids["b"]]["retired"], obj[old_ids["d"]]["retired"]), (True, True))
        self.assertEqual(obj[got["e"]]["supersedes"], [])
        self.assertEqual(len(set(got.values())), 5)
        r.save()


class Privacy(TempCase):
    def check(self, text, name="doc.md", *args):
        root = self.repo()
        (root / name).write_text(text)
        out = mock.Mock()
        with mock.patch("builtins.print", out):
            code = check_privacy.main(list(args), root)
        return code, " ".join(str(c.args[0]) for c in out.call_args_list)

    def test_clean_file_passes(self):
        self.assertEqual(self.check("Heights in metres: 3.17, 500 m circle, EPSG:3826.")[0], 0)

    def test_private_values_are_blocked_and_not_repeated(self):
        x, y = crs.to_tm2(FAKE_LON, FAKE_LAT)
        for text, rule in ((f"at {FAKE_LAT + 0.0012:.4f}", "coordinate-wgs84"), (f"{x + 40:.0f}, {y - 9:.0f}", "coordinate-tm2"),
                           (f"[\n{x + 40:.1f},\n{y - 9:.1f}\n]", "coordinate-tm2"), ("near secret lane 5", "private-term"),
                           ("祕密路口", "private-term"), ("see /Users" + "/someone/x", "home-path")):
            with self.subTest(rule=rule):
                code, shown = self.check(text)
                self.assertEqual(code, 1)
                self.assertIn(rule, shown)
                self.assertNotIn(text.strip(), shown)

    def test_ignored_files_are_not_scanned_but_geodata_is_blocked(self):
        self.assertEqual(self.check("Secret Lane", "local/x.md")[0], 0)
        self.assertEqual(self.check("{}", "area.geojson")[0], 1)

    def test_private_file_name_is_not_printed(self):
        code, shown = self.check("x", "Secret Lane.md")
        self.assertEqual((code, "Secret" in shown), (1, False))

    def test_missing_private_settings_is_a_failure_not_a_pass(self):
        root = self.repo()
        (root / "local/private_terms.json").unlink()
        with mock.patch("builtins.print"):
            self.assertEqual(check_privacy.main([], root), 2)

    def test_staged_and_history(self):
        root = self.repo()
        run = lambda *a: subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                                        check=True, capture_output=True)
        (root / "a.md").write_text("Secret Lane")
        with mock.patch("builtins.print"):
            self.assertEqual(check_privacy.main(["--staged"], root), 0)
            run("add", "a.md")
            self.assertEqual(check_privacy.main(["--staged"], root), 1)
            run("commit", "-qm", "x")
            (root / "a.md").write_text("clean")
            self.assertEqual(check_privacy.main([], root), 0)
            self.assertEqual(check_privacy.main(["--history"], root), 1)


class Holdout(unittest.TestCase):
    def test_only_the_scoring_code_knows_the_holdout_set(self):
        """Plan A.3: modelling code must not read the check values."""
        users = {p.name for p in (ROOT / "scripts/pilot").rglob("*.py") if "holdout" in p.read_text(encoding="utf-8")}
        self.assertEqual(users, {"score.py", "metrics.py", "holdout.py", "holdout_relief.py"})  # the last two make the set (T12)


class Media(TempCase):
    def test_duplicates_and_overlapping_entries(self):
        for n, body in (("a.bin", "1"), ("b.bin", "1"), ("c.bin", "2")):
            (self.tmp / n).write_text(body)
        e = {"rights": "own", "use": "allowed"}
        with mock.patch.object(media_inventory, "probe", return_value={}):
            r = media_inventory.build([{**e, "code": "M1", "glob": f"{self.tmp}/*.bin"}])
            self.assertEqual([(x["file_id"], x["duplicate_of"]) for x in r],
                             [("M1-01", None), ("M1-02", "M1-01"), ("M1-03", None)])
            with self.assertRaises(ValueError):
                media_inventory.build([{**e, "code": c, "glob": f"{self.tmp}/a.bin"} for c in ("M1", "M2")])


if __name__ == "__main__":
    unittest.main()
