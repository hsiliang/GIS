"""Retry with exponential backoff, sized to outlast the nightly network restart."""
import datetime
import random
import time
from zoneinfo import ZoneInfo


class RetryableError(RuntimeError):
    """A temporary fault: no network, timeout, HTTP 408/425/429/5xx."""


class PermanentError(RuntimeError):
    """Trying again will not help: HTTP 4xx, wrong content."""


class NeedsHuman(RuntimeError):
    """A person must decide. Jobs that raise this are parked, not retried."""


def delays(policy, rng=None):
    """Yield waits: 5 s doubling to 5 min, with jitter, until at least total_s has been waited."""
    rng = rng or random.Random()
    base, waited = policy["first_s"], 0.0
    while waited < policy["total_s"]:
        # Jitter only lengthens the wait, so the server is never asked sooner than planned.
        d = base * (1 + policy["jitter"] * rng.random())
        waited += d
        yield d
        base = min(base * 2, policy["max_s"])


def retry(fn, policy, sleep=time.sleep, rng=None, on_wait=None):
    waits = delays(policy, rng)
    while True:
        try:
            return fn()
        except RetryableError as e:
            d = next(waits, None)
            if d is None:
                raise
            if on_wait:
                on_wait(d, e)
            sleep(d)


def _minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def quiet_wait(quiet, now=None):
    """Seconds until new network work may start (0 outside the daily quiet window)."""
    now = now or datetime.datetime.now(ZoneInfo(quiet["timezone"]))
    start, end = _minutes(quiet["start"]), _minutes(quiet["end"])
    if not start < end:
        raise ValueError("the quiet window must start and end on the same day")
    minute = now.hour * 60 + now.minute + now.second / 60
    return (end - minute) * 60 if start <= minute < end else 0.0


def wait_for_network_window(quiet, sleep=time.sleep, now=None):
    d = quiet_wait(quiet, now)
    if d > 0:
        sleep(d)
    return d
