"""Reads the national road standards in data/standards (docs/06-road-standards.md).

A generator asks for a number and gets it together with its basis: "law" (text of a regulation), "law_figure"
(official figure of the regulation), "guideline" (design guide) or "assumed" (our own value). Assumed values are
never handed out silently: `number(..., allow_assumed=False)` refuses them.
"""
from pathlib import Path

from .atomic import read_json
from .schema import SchemaError, validate

FOLDER = Path(__file__).resolve().parents[3] / "data/standards"
TABLES = ("road_markings", "traffic_signs", "traffic_signals", "road_design")
PARAM_KEYS = {"value", "min", "max", "typical"}


def walk_params(node, path=""):
    """Every parameter in a table as (path, parameter)."""
    if isinstance(node, dict):
        if "basis" in node and "unit" in node:
            yield path, node
        else:
            for k, v in node.items():
                yield from walk_params(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk_params(v, f"{path}[{v.get('code', i) if isinstance(v, dict) else i}]")


def check(table):
    """Rules that the schema cannot say: a number is there, limits are in order, a basis in law names its article."""
    known, bad = {s["id"] for s in table["sources"]}, []
    for path, p in walk_params(table):
        if not PARAM_KEYS & set(p):
            bad.append(f"{path}: no number")
        if "value" in p and PARAM_KEYS & set(p) != {"value"}:
            bad.append(f"{path}: a fixed value cannot also have limits")
        lo, hi, mid = p.get("min"), p.get("max"), p.get("typical")
        if lo is not None and hi is not None and lo > hi or mid is not None and (
                lo is not None and mid < lo or hi is not None and mid > hi):
            bad.append(f"{path}: limits out of order")
        if p["basis"] == "assumed":
            if not p.get("note"):
                bad.append(f"{path}: an assumed value needs a note")
        elif p.get("ref", "").split(" ")[0] not in known:
            bad.append(f"{path}: the source of this value is not listed")
    return bad


def load(name):
    if name not in TABLES:
        raise KeyError(f"unknown standards table {name}")
    table = validate(read_json(FOLDER / f"tw_{name}.json"), "road_standards")
    bad = check(table)
    if bad:
        raise SchemaError(f"{name}: " + "; ".join(bad[:10]))
    return table


def number(param, allow_assumed=True):
    """The number to build with: the fixed value, else the typical one, else the only limit there is."""
    if param["basis"] == "assumed" and not allow_assumed:
        raise ValueError("this value is assumed, not from a standard")
    for k in ("value", "typical", "min", "max"):
        if k in param:
            return param[k]
    raise ValueError("a parameter without a number")


def marking(code, table=None):
    table = table or load("road_markings")
    return next(m for m in table["markings"] if m["code"] == code)
