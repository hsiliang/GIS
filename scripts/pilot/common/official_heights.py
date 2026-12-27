"""Heights that a person read in the official 3D viewer: local/official_heights.csv (schemas/official_heights).

    building_id,height_m,read_on,note
    P1-B00001,17.4,2026-12-28,

Only a person's readings come in here; nothing in this project fetches that website. A bad line stops the
import with its line number, because a silently skipped reading would look like a missing building.
"""
import csv
import datetime

from .schema import SchemaError, validate

NAMES = {"building_id": "building_id", "building id": "building_id", "height_m": "height_m", "height m": "height_m",
         "read_on": "read_on", "date read": "read_on", "note": "note"}
NEEDED = ("building_id", "height_m", "read_on")


def read(path, known=None, today=None):
    """({building_id: reading}, [remarks]). The newest reading of a building counts; two different readings of
    one day are an error. `known`: IDs that exist; readings for others are listed in the remarks, not used."""
    today = today or datetime.date.today()
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        head = [NAMES.get(h.strip().lower()) for h in next(rows, [])]
        if None in head or len(set(head)) != len(head) or not set(NEEDED) <= set(head):
            raise SchemaError("official heights: the header must be building_id,height_m,read_on[,note]")
        out, remarks = {}, []
        for line, cells in enumerate(rows, 2):
            if not any(c.strip() for c in cells):
                continue
            if len(cells) != len(head):
                raise SchemaError(f"official heights line {line}: {len(cells)} fields instead of {len(head)}")
            r = {k: c.strip() for k, c in zip(head, cells) if c.strip()}
            try:
                r["height_m"] = float(r.get("height_m", ""))
                day = datetime.date.fromisoformat(r.get("read_on", ""))
            except ValueError:
                raise SchemaError(f"official heights line {line}: height or date is not readable") from None
            try:
                validate([r], "official_heights")
            except SchemaError as e:
                raise SchemaError(f"official heights line {line}: {e}") from None
            if day > today:
                raise SchemaError(f"official heights line {line}: the date lies in the future")
            b, old = r["building_id"], out.get(r["building_id"])
            if known is not None and b not in known:
                remarks.append(f"line {line}: this building ID does not exist (any more)")
                continue
            if old and old["read_on"] == r["read_on"] and old["height_m"] != r["height_m"]:
                raise SchemaError(f"official heights line {line}: two different readings on one day")
            if old is None or r["read_on"] >= old["read_on"]:
                out[b] = r
    return out, remarks
