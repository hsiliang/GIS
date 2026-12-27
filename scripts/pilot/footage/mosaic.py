"""Ground picture from many posed frames: every frame laid flat on the ground, then the middle value per pixel.

The median removes what moves; parked cars stay and are dealt with by masks (docs/07). Roofs and walls are in
the wrong place in this picture, because they are not on the ground: it is only for the street level.
Pictures stay in git-ignored folders.
"""
import cv2
import numpy as np

from .roof_check import lay_flat


def ground_mosaic(frames, patch, z, size, need=3, most=25, masks=None):
    """(colour median picture, number of frames per pixel). frames carry colour pictures here.
    masks: one array per frame, 255 where the frame may be used."""
    stack = []
    for i, f in enumerate(frames):
        flat = [lay_flat((*f[:3], f[3][:, :, c]), patch, z, size, least_seen=0.05) for c in range(3)]
        if flat[0] is None:
            continue
        rgb = np.dstack(flat).astype(np.float32)
        gone = rgb.max(2) == 0
        if masks is not None:
            use = lay_flat((*f[:3], masks[i]), patch, z, size, least_seen=0.05)
            gone |= use < 250
        rgb[gone] = np.nan
        stack.append(rgb)
        if len(stack) == most:
            break
    if not stack:
        return None, None
    cube = np.stack(stack)
    count = np.isfinite(cube[..., 0]).sum(0)
    out = np.zeros(cube.shape[1:], np.uint8)
    rows = 64
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for r in range(0, cube.shape[1], rows):
                out[r:r + rows] = np.nan_to_num(np.nanmedian(cube[:, r:r + rows], axis=0))
    out[count < need] = 0
    return out, count
