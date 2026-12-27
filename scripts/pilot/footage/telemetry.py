"""Flight data that a DJI drone stores inside its own video file (data stream "djmd", one packet per frame).

The stream is protocol-buffer encoded without a public description; the field numbers below were found by
comparing values with what is known of the flight (docs/07). Positions are private: they are only returned
relative to the frame offset and are never printed.
"""
import math
import struct
import subprocess

LAT, LON = "3.4.4.1.2", "3.4.4.1.3"            # degrees
ALTITUDE_MM, ABOVE_START_MM = "3.4.4.2", "3.4.5.1"
GIMBAL = ("3.5.2.1", "3.5.2.2", "3.5.2.3")     # pitch, roll, yaw in tenths of a degree
FOCAL_PX = "3.2.15.1"                          # for the full video width


def _varint(b, i):
    value = shift = 0
    while True:
        if i >= len(b) or shift > 63:
            raise ValueError("broken number")
        c = b[i]
        i += 1
        value |= (c & 127) << shift
        shift += 7
        if c < 128:
            return value, i


def decode(b):
    """[(field, value)]; a value is a number, bytes, or a nested list if the bytes read as a message."""
    out, i = [], 0
    while i < len(b):
        key, i = _varint(b, i)
        field, wire = key >> 3, key & 7
        if field == 0:
            raise ValueError("field number 0")
        if wire == 0:
            v, i = _varint(b, i)
        elif wire in (1, 5):
            n = 8 if wire == 1 else 4
            if i + n > len(b):
                raise ValueError("cut off")
            v, = struct.unpack("<d" if wire == 1 else "<f", b[i:i + n])
            i += n
        elif wire == 2:
            n, i = _varint(b, i)
            if i + n > len(b):
                raise ValueError("cut off")
            v = b[i:i + n]
            i += n
            try:
                v = decode(v) if n else v
            except ValueError:
                pass
        else:
            raise ValueError("unknown wire type")
        out.append((field, v))
    return out


def flat(message, prefix=""):
    """{"3.4.4.2": value}; of repeated fields the last one counts."""
    out = {}
    for field, v in message:
        if isinstance(v, list):
            out |= flat(v, f"{prefix}{field}.")
        else:
            out[f"{prefix}{field}"] = v
    return out


def _signed(v):
    return v - 2 ** 64 if isinstance(v, int) and v >= 2 ** 63 else v


def read_packet(b, to_metres, offset):
    """{"x", "y", "altitude", "above_start", "pitch", "yaw", "focal_px"}; None for what is missing."""
    f = flat(decode(b))
    out = dict.fromkeys(("x", "y", "altitude", "above_start", "pitch", "yaw", "focal_px"))
    lat, lon = f.get(LAT), f.get(LON)
    if lat and lon and math.isfinite(lat) and math.isfinite(lon):
        x, y = to_metres(lon, lat)
        out["x"], out["y"] = x - offset[0], y - offset[1]
    if ALTITUDE_MM in f:
        out["altitude"] = _signed(f[ALTITUDE_MM]) / 1000
    out["above_start"] = _signed(f.get(ABOVE_START_MM, 0)) / 1000
    out["pitch"], out["yaw"] = _signed(f.get(GIMBAL[0], 0)) / 10, _signed(f.get(GIMBAL[2], 0)) / 10
    out["focal_px"] = f.get(FOCAL_PX)
    return out


def _run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def read_video(path, to_metres, offset, every_s=1.0):
    """[(seconds, packet dict)] of the video's djmd stream, one every `every_s` seconds. [] if it has none."""
    streams = _run("ffprobe", "-v", "error", "-show_entries", "stream=index,codec_tag_string", "-of", "csv=p=0", str(path)).decode()
    index = next((r.split(",")[0] for r in streams.splitlines() if r.endswith("djmd")), None)
    if index is None:
        return []
    rows = _run("ffprobe", "-v", "error", "-select_streams", index, "-show_entries", "packet=pts_time,size", "-of", "csv=p=0",
                str(path)).decode().split()
    data = _run("ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:{index}", "-c", "copy", "-f", "data", "-")
    out, at, due = [], 0, 0.0
    for r in rows:
        t, n = r.split(",")[:2]
        t, n = float(t), int(n)
        if t >= due - 1e-6:
            out.append((t, read_packet(data[at:at + n], to_metres, offset)))
            due += every_s
        at += n
    if at != len(data):
        raise ValueError("the packet list does not match the stream")
    return out
