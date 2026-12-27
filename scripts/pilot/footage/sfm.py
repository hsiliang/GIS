#!/usr/bin/env python3
"""Sparse structure from motion of the user's own video. Runs with the SEPARATE environment that has pycolmap
(no wheel for the project's Python version yet): data/local/p1/tools/sfm-venv/bin/python scripts/pilot/footage/sfm.py

  sfm.py WORK --focal PX [--track FILE]     WORK/images/*.jpg -> WORK/model.npz

WORK must be a git-ignored folder. --track: JSON list with one {"x","y","above_start","pitch"} per picture; it is
only used to choose which pictures to compare, never as a constraint, so the result can be checked against it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap


def pairs_from_track(track, overlap, near=60, height=25, pitch=35, thin=3):
    """Pictures of the same place at another time. Neighbours in time are matched separately."""
    out = []
    for i, a in enumerate(track):
        for j in range(i + overlap + 1, len(track)):
            b = track[j]
            if (i + j) % thin == 0 and None not in (a["x"], b["x"]) and abs(a["x"] - b["x"]) + abs(a["y"] - b["y"]) < near \
                    and abs(a["above_start"] - b["above_start"]) < height and abs(a["pitch"] - b["pitch"]) < pitch:
                out.append((i, j))
    return out


def save(rec, path):
    """Everything the other environment needs, as plain arrays."""
    names, rot, pos, cams = [], [], [], []
    for im in sorted((rec.images[i] for i in rec.reg_image_ids()), key=lambda im: im.name):
        m = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        m = m.matrix()
        names.append(im.name)
        rot.append(m[:, :3])
        pos.append(m[:, 3])
        cams.append(rec.cameras[im.camera_id].params)
    pts = [(p.xyz, p.error, p.track.length()) for p in rec.points3D.values()]
    np.savez_compressed(path, names=np.array(names), rotation=np.array(rot), translation=np.array(pos), camera=np.array(cams),
                        points=np.array([p[0] for p in pts]), error=np.array([p[1] for p in pts]), seen=np.array([p[2] for p in pts]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--focal", type=float, required=True, help="pixels, for the size of the extracted pictures")
    ap.add_argument("--track", type=Path)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--overlap", type=int, default=12)
    ap.add_argument("--features", type=int, default=6000)
    ap.add_argument("--masks", type=Path, help="folder of masks (black = ignore), named PICTURE.jpg.png")
    a = ap.parse_args()
    db, pics = a.work / "db.db", sorted((a.work / "images").glob("*.jpg"))
    db.unlink(missing_ok=True)
    size = pycolmap.Bitmap.read(str(pics[0]), True)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model, reader.camera_params = "SIMPLE_RADIAL", f"{a.focal},{size.width / 2},{size.height / 2},0.0"
    if a.masks:
        reader.mask_path = str(a.masks)
    ex = pycolmap.FeatureExtractionOptions()
    ex.num_threads, ex.sift.max_num_features = a.threads, a.features
    pycolmap.extract_features(db, a.work / "images", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, extraction_options=ex)
    ma, seq = pycolmap.FeatureMatchingOptions(), pycolmap.SequentialPairingOptions()
    ma.num_threads, seq.overlap, seq.quadratic_overlap = a.threads, a.overlap, True
    pycolmap.match_sequential(db, matching_options=ma, pairing_options=seq)
    if a.track:
        track = json.loads(a.track.read_text())
        pairs = pairs_from_track(track[:len(pics)], a.overlap)
        (a.work / "pairs.txt").write_text("\n".join(f"{pics[i].name} {pics[j].name}" for i, j in pairs))
        imp = pycolmap.ImportedPairingOptions()
        imp.match_list_path = str(a.work / "pairs.txt")
        pycolmap.match_image_pairs(db, matching_options=ma, pairing_options=imp)
    (a.work / "sparse").mkdir(exist_ok=True)
    op = pycolmap.IncrementalPipelineOptions()
    op.num_threads, op.min_model_size = a.threads, 15
    models = pycolmap.incremental_mapping(db, a.work / "images", a.work / "sparse", options=op)
    if not models:
        raise SystemExit("no model could be made")
    best = max(models.values(), key=lambda m: m.num_reg_images())
    save(best, a.work / "model.npz")
    print(f"pictures {len(pics)}, used {best.num_reg_images()}, points {best.num_points3D()}, "
          f"mean error {best.compute_mean_reprojection_error():.2f} px, models {len(models)}")


if __name__ == "__main__":
    main()
