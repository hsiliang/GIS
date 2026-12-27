#!/usr/bin/env python3
"""Task T04: inventory of the user's media, by code (M1, M2, ...). Metadata and hashes only.

Reads local/media_sources.json, an explicit list: files that no entry names are never
opened, because the same folder can hold unrelated private documents.
Writes local/media_inventory.json. Both files are private; the terminal shows codes only.

  {"entries": [{"code": "M1", "glob": "~/folder/file*.mp4", "rights": "own|third_party|unconfirmed",
                "use": "allowed|reference|blocked", "note": "..."}]}
"""
import glob
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pilot.common.atomic import read_json, sha256_file, write_json
from pilot.common.config import ROOT
from pilot.common.dataset import require_private
from pilot.common.schema import validate


def probe(path):
    """Size, codec, duration. Location tags are deliberately not read."""
    if path.lower().endswith((".heic", ".heif")):
        # ffprobe reports one tile of an HEIC photo, not the photo.
        p = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", path], capture_output=True, text=True)
        size = dict(line.split(": ") for line in p.stdout.splitlines() if ": " in line)
        size = {k.strip(): v for k, v in size.items()}
        if "pixelWidth" not in size:
            return {"error": "cannot be read by sips"}
        return {"codec_name": "heic", "width": int(size["pixelWidth"]), "height": int(size["pixelHeight"])}
    fields = "stream=codec_type,codec_name,width,height,avg_frame_rate:format=duration,bit_rate"
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", fields, "-of", "json", path],
                       capture_output=True, text=True)
    if p.returncode:
        return {"error": "cannot be read by ffprobe"}
    info = json.loads(p.stdout)
    video = max((s for s in info.get("streams", []) if s.get("codec_type") == "video"),
                key=lambda s: s.get("width", 0) * s.get("height", 0), default={})
    out = {k: video.get(k) for k in ("codec_name", "width", "height", "avg_frame_rate")}
    for k in ("duration", "bit_rate"):
        value = info.get("format", {}).get(k)
        out[k] = float(value) if value else None
    return out


def build(entries, old=()):
    """One record per file. A file whose size and time did not change is not hashed again."""
    known = {(r["path"], r["bytes"], r["mtime_ns"]): r for r in old}
    records, first, seen = [], {}, set()
    for e in entries:
        paths = sorted(glob.glob(os.path.expanduser(e["glob"])))
        if not paths:
            raise FileNotFoundError(f"no file for {e['code']}")
        for path in paths:
            if path in seen:
                raise ValueError(f"{e['code']}: a file is already listed under another code")
            seen.add(path)
            st = os.stat(path)
            r = known.get((path, st.st_size, st.st_mtime_ns)) or {
                "path": path, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256_file(path),
                "spec": probe(path)}
            same = first.setdefault(r["sha256"], len(records))
            records.append({**r, "code": e["code"], "rights": e["rights"], "use": e["use"], "note": e.get("note", ""),
                            "file_id": f"{e['code']}-{sum(x['code'] == e['code'] for x in records) + 1:02d}",
                            "duplicate_of": records[same]["file_id"] if same < len(records) else None})
    return records


def main(root=ROOT):
    local = Path(root) / "local"
    out = require_private(local / "media_inventory.json", root)
    entries = validate(read_json(local / "media_sources.json"), "media_sources")["entries"]
    old = read_json(out)["files"] if out.exists() else []
    records = build(entries, old)
    write_json(out, {"files": records})
    for code, n in sorted(Counter(r["code"] for r in records).items()):
        rows = [r for r in records if r["code"] == code]
        print(f"{code}: {n} file(s), rights={rows[0]['rights']}, use={rows[0]['use']}, "
              f"duplicates={sum(bool(r['duplicate_of']) for r in rows)}, unreadable={sum('error' in r['spec'] for r in rows)}")


if __name__ == "__main__":
    main()
