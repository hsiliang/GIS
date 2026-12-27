"""House-number labels of the electronic map, read with the text recognition built into macOS (ocr.swift)."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cv2

WINDOW, OVERLAP, SCALE = 512, 96, 4
NUMBER = re.compile(r"(?<![\dA-Za-z$/一-鿿])(\d{1,4})(?:[-之Zz乙](\d{1,3}))?[號号]")


def compile_reader(folder):
    exe = Path(folder) / "ocr"
    subprocess.run(["swiftc", "-O", "-o", str(exe), str(Path(__file__).with_name("ocr.swift"))], check=True,
                   capture_output=True)
    return exe


def read_labels(rgb, reader=None):
    """[{"text", "confidence", "x", "y"}] with the middle of each label in pixels. Overlaps are merged."""
    h, w = rgb.shape[:2]
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        exe = reader or compile_reader(tmp)
        for y in range(0, max(1, h - OVERLAP), WINDOW - OVERLAP):
            for x in range(0, max(1, w - OVERLAP), WINDOW - OVERLAP):
                cut = rgb[y:y + WINDOW, x:x + WINDOW]
                image = Path(tmp) / "window.png"
                cv2.imwrite(str(image), cv2.resize(cut[:, :, ::-1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC))
                text = subprocess.run([str(exe), str(image)], check=True, capture_output=True, text=True).stdout
                for line in text.splitlines():
                    r = json.loads(line)
                    out.append({"text": r["text"], "confidence": round(r["confidence"], 3),
                                "x": round(x + (r["x"] + r["w"] / 2) / SCALE, 1), "w": round(r["w"] / SCALE, 1),
                                "y": round(y + (r["y"] + r["h"] / 2) / SCALE, 1)})
    out.sort(key=lambda r: (-r["confidence"], r["text"], r["x"], r["y"]))
    kept = []
    for r in out:
        if not any(k["text"] == r["text"] and abs(k["x"] - r["x"]) < 6 and abs(k["y"] - r["y"]) < 6 for k in kept):
            kept.append(r)
    return kept


def house_numbers(text):
    """[(number, sub-number, position 0..1 along the text)]. Neighbouring labels are often read as one text."""
    if not re.fullmatch(r"[\d\-之Zz乙號号 ]+", text):
        return []  # a shop or street name is mixed in: the position would be a guess
    text = re.sub(r"([號号])(?=\d)", r"\1 ", text)
    found = [(m[1], m[2], (m.start() + m.end()) / 2 / len(text)) for m in NUMBER.finditer(text)]
    return found if len(found) == len(re.findall("[號号]", text)) else []
