"""Writes down the building parts that the owner's earlier stylised model draws, by running it once in a browser without a window.

    .venv/bin/python scripts/pilot/scene/q_extract.py        -> data/local/p1/q_model/parts.json and its sign sheets

local/old_q_map.json names the folder of the model. That folder is only read.
"""
import json
import subprocess
import sys
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from pilot.common.dataset import require_private  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, out, done, **k):
        self.out, self.done = out, done
        super().__init__(*a, **k)

    def do_GET(self):
        if self.path != "/q_extract.html":
            return super().do_GET()
        body = Path(__file__).with_suffix(".html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        name, body = Path(self.path).name, self.rfile.read(int(self.headers["Content-Length"]))
        if name == "done":
            self.done.append(body.decode())
        else:
            (self.out / name).write_bytes(body)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


def main():
    data = ROOT / json.loads((ROOT / "local/old_q_map.json").read_text())["folder"]
    out = require_private(ROOT / "data/local/p1/q_model/parts.json", ROOT).parent
    out.mkdir(parents=True, exist_ok=True)
    done = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, out=out, done=done, directory=str(data.parent)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as profile:
        p = subprocess.Popen([CHROME, "--headless=new", "--no-first-run", f"--user-data-dir={profile}", f"http://127.0.0.1:{server.server_port}/q_extract.html"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(180):
            if done or p.poll() is not None:
                break
            threading.Event().wait(0.5)
        p.terminate()
        p.wait()
    print("parts noted; errors by message:", done[0] if done else "no answer from the browser")
    return 0 if done and not done[0].startswith("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
