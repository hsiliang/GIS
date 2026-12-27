#!/usr/bin/env python3
"""Masks for people and vehicles, so that they never become texture and do not disturb a reconstruction.
Runs with a SEPARATE environment that has torch: data/local/p1/tools/seg-venv/bin/python scripts/pilot/footage/mask.py

  mask.py PICTURES OUT [--every N] [--least 0.35] [--grow 12] [--fixed POLYGON.json]

Writes OUT/NAME.jpg.png (black = do not use; the naming COLMAP expects) and OUT/found.json with counts only.
Model: Mask R-CNN ResNet-50 FPN v2 of torchvision (code and weights BSD-3-Clause, trained on COCO). It knows
street-level views; seen from straight above it misses most cars (docs/07), so nadir pictures need another way.
--fixed: polygon in pixels that is always masked, for example the bonnet of the own car.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[3] / "data/local/p1/tools/torch"))

import cv2
import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

MOVING = {"person", "bicycle", "car", "motorcycle", "bus", "train", "truck", "bird", "cat", "dog", "backpack", "umbrella",
          "handbag", "suitcase", "skateboard"}
LARGE = 0.12  # share of the picture


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pictures", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--least", type=float, default=0.35, help="low on purpose: a false hole costs little, a missed face a lot")
    ap.add_argument("--grow", type=int, default=12)
    ap.add_argument("--fixed", type=Path)
    a = ap.parse_args()
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    names = weights.meta["categories"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = maskrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=a.least).eval().to(device)
    fixed = [np.int32(p) for p in json.loads(a.fixed.read_text())] if a.fixed else []
    a.out.mkdir(parents=True, exist_ok=True)
    found, kernel = {}, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.grow + 1,) * 2)
    for path in sorted(a.pictures.glob("*.jpg"))[::a.every]:
        img = cv2.imread(str(path))
        x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(device)
        with torch.no_grad():
            r = net([x])[0]
        keep = np.zeros(img.shape[:2], np.uint8)
        for label, score, mask in zip(r["labels"].tolist(), r["scores"].tolist(), r["masks"]):
            # A weak "car" as large as the street is the bonnet of the own car seen as a whole; --fixed covers that.
            if names[label] in MOVING and (score >= 0.9 or (mask[0] > 0.4).float().mean().item() < LARGE):
                found[names[label]] = found.get(names[label], 0) + 1
                keep |= (mask[0].cpu().numpy() > 0.4).astype(np.uint8)
        keep = cv2.dilate(keep, kernel)
        cv2.fillPoly(keep, fixed, 1)
        cv2.imwrite(str(a.out / f"{path.name}.png"), (1 - keep) * 255)
    (a.out / "found.json").write_text(json.dumps(found))
    print(device, json.dumps(found))


if __name__ == "__main__":
    main()
