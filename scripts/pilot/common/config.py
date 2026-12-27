"""Load configs/pilot_p1.yaml and resolve paths.

The config is written in the JSON subset of YAML 1.2, plus full-line '#'
comments. It is therefore valid YAML and needs no YAML package.
"""
import json
from pathlib import Path

from .schema import validate

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "configs" / "pilot_p1.yaml"


def load(path=DEFAULT):
    text = Path(path).read_text(encoding="utf-8")
    # Blank out comment lines instead of dropping them: JSON errors keep the right line number.
    body = "\n".join("" if line.lstrip().startswith("#") else line for line in text.splitlines())
    return validate(json.loads(body), "config")


class Workspace:
    """Every path the pilot uses, from the config. `root` is replaceable for tests."""

    def __init__(self, config, root=ROOT):
        self.config, self.root = config, Path(root)
        for name, rel in config["paths"].items():
            path = (self.root / rel).resolve()
            if not path.is_relative_to(self.root.resolve()):
                raise ValueError(f"paths.{name} leaves the project folder")
            setattr(self, name, path)

    def create(self):
        for sub in self.config["work_subdirs"]:
            (self.work / sub).mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)
        return self
