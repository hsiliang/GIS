"""Sheets with invented shop signs: common trade words on the colours seen in the street. No real names or numbers.

    signs.py OUT_FOLDER      -> boards.png (4:1 signs, 4 x 6) and fins.png (1:4 signs, 12 x 2)
"""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = ("/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Light.ttc")
WORDS = ("早餐店", "中西藥局", "牙醫診所", "便當快餐", "牛肉麵", "不動產", "五金百貨", "機車行", "眼鏡鐘錶", "美髮沙龍", "手機維修", "文具行",
         "水電材料", "乾洗店", "中醫診所", "飲料冰品", "鞋店", "服飾", "銀樓", "水果行", "茶行", "補習班", "寵物用品", "影印輸出")
COLOURS = (((196, 32, 38), "white"), ((20, 132, 72), "white"), ((30, 62, 140), "white"), ((240, 240, 236), (190, 30, 40)), ((244, 196, 24), (40, 40, 40)),
           ((224, 104, 30), "white"), ((240, 240, 236), (20, 90, 60)), ((56, 40, 92), "white"), ((38, 38, 40), (230, 220, 200)), ((28, 132, 150), "white"))


def font(size, k):
    for f in (FONTS[k % len(FONTS)], *FONTS):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    raise SystemExit("no Chinese font found")


def sign(word, k, size, upright):
    back, ink = COLOURS[k % len(COLOURS)]
    im = Image.new("RGB", size, back)
    d = ImageDraw.Draw(im)
    w, h = size
    d.rectangle([3, 3, w - 4, h - 4], outline=ink, width=3)
    if upright:
        step = (h - 50) / len(word)
        f = font(int(min(step * 0.86, w * 0.78)), k)
        for i, c in enumerate(word):
            d.text((w / 2, 25 + (i + 0.5) * step), c, ink, f, anchor="mm")
    else:
        step = min((w - 60) / len(word), h * 0.95)
        f = font(int(min(step * 0.88, h * 0.68)), k)
        for i, c in enumerate(word):
            d.text((w / 2 + (i - (len(word) - 1) / 2) * step, h / 2), c, ink, f, anchor="mm")
    return im


def sheets(out):
    out = Path(out)
    dice = random.Random(3)
    for name, size, cols, upright in (("boards", (512, 128), 4, False), ("fins", (128, 512), 12, True)):
        words, tones = list(WORDS), [i % len(COLOURS) for i in range(len(WORDS))]
        dice.shuffle(words)
        dice.shuffle(tones)
        sheet = Image.new("RGB", (size[0] * cols, size[1] * (len(WORDS) // cols)))
        for i, (word, k) in enumerate(zip(words, tones)):
            sheet.paste(sign(word, k, size, upright), (i % cols * size[0], i // cols * size[1]))
        sheet.save(out / f"{name}.png")


if __name__ == "__main__":
    sheets(sys.argv[1])
