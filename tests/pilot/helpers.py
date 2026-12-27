"""Synthetic data only. The made-up centre is in the sea, far from any pilot."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

FAKE_LAT, FAKE_LON = 23.0, 119.0
QUICK = {"first_s": 5, "max_s": 300, "total_s": 2400, "jitter": 0.25}


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()

    def repo(self):
        """A throwaway git repository with a fake private centre."""
        subprocess.run(["git", "init", "-q", str(self.tmp)], check=True)
        (self.tmp / ".gitignore").write_text("local/\ndata/raw/\n")
        (self.tmp / "local").mkdir(exist_ok=True)
        (self.tmp / "local/pilot_center.json").write_text(json.dumps(
            {"center_wgs84": {"lat": FAKE_LAT, "lon": FAKE_LON}, "radius_m": 500}))
        (self.tmp / "local/private_terms.json").write_text(json.dumps({"terms": ["Secret Lane", "祕密路"]}))
        return self.tmp


def square(x, y, w, h=None):
    h = w if h is None else h
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]
