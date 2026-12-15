"""AnimeSharp V4 2x with the original reflected border and overlapping tiles."""

import cv2
import numpy as np
from inference import run_model


def _ramp(n, ov):
    w = np.ones(n, np.float32)
    if ov > 0:
        r = (np.arange(ov, dtype=np.float32) + 0.5) / ov
        w[:ov], w[-ov:] = r, r[::-1]
    return w


def upscale(rgb, tile=384, overlap=32, progress=None):
    """rgb: HxWx3 float32 0..1. Returns (H*s)x(W*s)x3 float32 0..1."""
    s = 2
    H, W = rgb.shape[:2]
    pad = 16
    img = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    h, w = img.shape[:2]
    tile = min(tile, max(h, w))
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    acc = np.zeros((h * s, w * s, 3), np.float32)
    wsum = np.zeros((h * s, w * s, 1), np.float32)
    n, total = 0, len(ys) * len(xs)
    for y in ys:
        for x in xs:
            t = img[y : y + tile, x : x + tile]
            th, tw = t.shape[:2]
            mh, mw = (
                (-th) % 16,
                (-tw) % 16,
            )  # several architectures need sizes divisible by 16
            if mh or mw:
                t = cv2.copyMakeBorder(t, 0, mh, 0, mw, cv2.BORDER_REFLECT_101)
            o = np.clip(run_model("anime", t)[: th * s, : tw * s], 0, 1)
            wy = _ramp(th * s, overlap * s if y > 0 or y + tile < h else 0)
            wx = _ramp(tw * s, overlap * s if x > 0 or x + tile < w else 0)
            wgt = (wy[:, None] * wx[None, :])[..., None]
            acc[y * s : (y + th) * s, x * s : (x + tw) * s] += o * wgt
            wsum[y * s : (y + th) * s, x * s : (x + tw) * s] += wgt
            n += 1
            if progress:
                progress(n / total)
    out = acc / np.maximum(wsum, 1e-6)
    return out[pad * s : (pad + H) * s, pad * s : (pad + W) * s]
