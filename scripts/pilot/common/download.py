"""Resumable downloads through curl, with retry, politeness and provenance.

The data goes to <name>.part first (curl -C -). It is renamed only after the
checks pass, so a finished name always means a finished file. Next to it,
<name>.source.json records where it came from.
"""
import datetime
import subprocess
import time
from pathlib import Path

from .atomic import publish, read_json, sha256_file, write_json
from .retry import PermanentError, RetryableError, retry
from .schema import validate

USER_AGENT = "gis-fetch/1.0"
RETRY_HTTP = {408, 425, 429, 500, 502, 503, 504}
# curl exit codes for DNS, connect, timeout, cut connection, TLS handshake and HTTP/2 stream faults.
RETRY_CURL = {5, 6, 7, 16, 18, 28, 35, 52, 55, 56, 92}
_last_request = {}


def _polite(url, min_interval, sleep, clock=time.monotonic):
    host = url.split("/")[2]
    wait = _last_request.get(host, -1e9) + min_interval - clock()
    if wait > 0:
        sleep(wait)
    _last_request[host] = clock()


def _headers(path):
    """Headers of the last response (redirects write several blocks)."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="latin-1").splitlines():
            if line.startswith("HTTP/"):
                out = {}
            elif ":" in line:
                k, v = line.split(":", 1)
                out[k.strip().lower()] = v.strip()
    return out


def _curl(url, part, *, resume, data, etag, max_time):
    hdr = part.with_name(part.name + ".headers")
    hdr.unlink(missing_ok=True)
    cmd = ["curl", "-q", "--silent", "--show-error", "--location", "--fail", "--globoff",
           "--proto", "=https,http", "--proto-redir", "=https,http",
           "--user-agent", USER_AGENT, "--connect-timeout", "30", "--speed-limit", "200", "--speed-time", "60",
           "--max-time", str(max_time), "--dump-header", str(hdr), "--write-out", "%{http_code}",
           "--output", str(part)]
    if resume:
        cmd += ["--continue-at", "-"]
        if etag:
            # If the file changed on the server, it answers 200 and curl exits 33: we start over.
            cmd += ["--header", f"If-Range: {etag}"]
    for k, v in (data or {}).items():
        cmd += ["--data-urlencode", f"{k}={v}"]
    p = subprocess.run([*cmd, url], capture_output=True, text=True)
    head = _headers(hdr)
    hdr.unlink(missing_ok=True)
    code = int(p.stdout) if p.stdout.isdigit() else 0
    return p.returncode, code, head


def _attempt(url, part, *, data, max_time, min_interval, sleep):
    meta = part.with_name(part.name + ".meta")
    # A POST answer is generated per request, so a half answer cannot be continued.
    resume = data is None and part.exists() and part.stat().st_size > 0
    if not resume:
        part.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
    etag = read_json(meta).get("etag") if resume and meta.exists() else None
    _polite(url, min_interval, sleep)
    rc, http, head = _curl(url, part, resume=resume, data=data, etag=etag, max_time=max_time)
    new_etag = head.get("etag", "")
    if data is None and new_etag and not new_etag.startswith("W/"):
        write_json(meta, {"etag": new_etag})
    if rc == 0:
        return head
    if resume and (rc in (33, 36) or http == 416):
        total = head.get("content-range", "").rpartition("/")[2]
        if http == 416 and total.isdigit() and int(total) == part.stat().st_size:
            return head
        part.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
        raise RetryableError("cannot resume this file, starting it again")
    if http in RETRY_HTTP or (http < 400 and rc in RETRY_CURL):
        raise RetryableError(f"temporary download fault (curl {rc}, HTTP {http})")
    part.unlink(missing_ok=True)
    meta.unlink(missing_ok=True)
    raise PermanentError(f"download refused (curl {rc}, HTTP {http})")


def download(url, dest, *, source_id, licence, attribution, policy, data=None, min_bytes=1, content_types=(),
             check=None, transform=None, recorded_url=None, max_time=3600, min_interval=1.0, sleep=time.sleep,
             on_wait=None):
    """Fetch url to dest and return the provenance record. An intact dest is not fetched again.

    check(path)          raises PermanentError/RetryableError if the content is wrong
    transform(src, dst)  writes the version that is kept (for example without personal data);
                         the raw download is then deleted
    """
    dest = Path(dest)
    side = dest.with_name(dest.name + ".source.json")
    if dest.exists() and side.exists():
        rec = read_json(side)
        if rec["sha256"] == sha256_file(dest) and rec["url"] == (recorded_url or url):
            return rec
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    meta = part.with_name(part.name + ".meta")

    def once():
        head = _attempt(url, part, data=data, max_time=max_time, min_interval=min_interval, sleep=sleep)
        kind = head.get("content-type", "").split(";")[0].strip().lower()
        try:
            if content_types and kind not in content_types:
                raise PermanentError(f"unexpected content type {kind or '(none)'}")
            if part.stat().st_size < min_bytes:
                raise PermanentError(f"file is too small ({part.stat().st_size} bytes)")
            if check:
                check(part)
        except (PermanentError, RetryableError):
            part.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            raise
        return head

    head = retry(once, policy, sleep=sleep, on_wait=on_wait)
    raw_sha = sha256_file(part)
    if transform:
        kept = dest.with_name(dest.name + ".kept.part")
        try:
            transform(part, kept)
            publish(kept, dest)
        finally:
            # The raw file holds what must not be kept, so it goes even if the transform failed.
            for p in (kept, part, meta):
                p.unlink(missing_ok=True)
    else:
        publish(part, dest)
        meta.unlink(missing_ok=True)
    rec = {
        "source_id": source_id, "url": recorded_url or url, "licence": licence, "attribution": attribution,
        "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256_file(dest), "raw_sha256": raw_sha, "bytes": dest.stat().st_size,
        "last_modified": head.get("last-modified"), "transformed": bool(transform),
    }
    write_json(side, validate(rec, "source_record"))
    return rec
