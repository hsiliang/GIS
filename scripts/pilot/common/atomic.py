"""Atomic writes, canonical JSON and hashing. A file is either absent or complete."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _plain(o):
    """numpy scalars and arrays."""
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"cannot write {type(o).__name__} as JSON")


def canonical_json(obj):
    """Same content gives the same text, whatever the key order was."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_plain)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(part, final):
    """Flush a finished .part file and rename it into place."""
    part, final = Path(part), Path(final)
    with open(part, "rb") as f:
        os.fsync(f.fileno())
    os.replace(part, final)
    _fsync_dir(final.parent)


@contextmanager
def atomic_path(final):
    """Yield a .part path; publish it only if the block succeeds."""
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_name(f"{final.name}.{os.getpid()}.part")
    try:
        yield part
        publish(part, final)
    finally:
        part.unlink(missing_ok=True)


def write_text(path, text):
    with atomic_path(path) as part:
        part.write_text(text, encoding="utf-8")


def write_json(path, obj, indent=1):
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=indent, allow_nan=False, default=_plain)
    write_text(path, text + "\n")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
