"""The DRUNet result (sigma 18; sigma 2 on faint compact blobs = freckles) is the base EVERYWHERE; the zone within
--zone-r px of confidently HARD edges is then treated by conservative local operations:

  PLATEAU  screened membrane solved only inside the zone (soft-edge pixels and everything else pinned to the base):
           the fill colour beyond the halo is extrapolated up to the edge; in thin structures only the ridge
           (medial axis) carries data -> colour unified along the stroke.
  BAND     pixels within --band-r (+ --ext) of the edge core are re-synthesised as B + alpha (A - B) from the
           plateau colours of the two sides (no over/undershoot, geometry unchanged), optional steepening.

Changes vs F2 (all masks are now smooth functions of Euclidean / geodesic distances; no cut links inside a fill):
  * feet / thin-structure split = smoothstep of the geodesic distance from the pinned exterior (was a chessboard
    dilation + Neumann cut + one-sided fade -> rectangular seams);
  * free ends of the hard-edge core (skeleton end points) are pinned discs: an edge that stops inside a fill is
    not smoothed around its end (bell-triangle tone step);
  * ridge = |grad distance| < 1 (medial axis); a ridge that the field would move by more than --own levels is
    pinned to the base in a second solve (genuine shading along rings, wide stroke ends);
  * band: inside thin structures the two one-sided models are blended across the medial axis (no ridge cracks);
  * steepening (--sharpen) and the full dead-zone trim act only where the nearest edge is a confidently hard,
    strong, straight, isolated step with a plateau on both sides, far from soft edges and edge ends (smooth weight);
  * soft specks < --soft-min-area px that lie wholly inside the halo zone are no longer pinned.
"""
import argparse

import cv2
import numpy as np
from inference import run_model
from solver import solve

from _skeletonize_various_cy import _fast_skeletonize


def apply_hysteresis_threshold(image, low, high):
    # Same 4-connected components as scipy.ndimage.label in skimage.
    count, labels = cv2.connectedComponents((image > low).astype(np.uint8), connectivity=4)
    keep = np.zeros(count, dtype=bool)
    keep[labels[image > high]] = True
    return keep[labels]


# ======================================================================================= colour helpers
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]], np.float32) / np.array([[0.95047], [1.0], [1.08883]], np.float32)


def rgb2lab(rgb):
    rgb = np.clip(rgb.astype(np.float32), 0, 1)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    xyz = lin @ _M.T
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def ell(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def pixel_max(gx, gy, shape):
    e = np.zeros(shape, np.float32)
    e[:, 1:] = np.maximum(e[:, 1:], gx)
    e[:, :-1] = np.maximum(e[:, :-1], gx)
    e[1:] = np.maximum(e[1:], gy)
    e[:-1] = np.maximum(e[:-1], gy)
    return e


def pixel_min(wx, wy, shape):
    e = np.ones(shape, np.float32)
    e[:, 1:] = np.minimum(e[:, 1:], wx)
    e[:, :-1] = np.minimum(e[:, :-1], wx)
    e[1:] = np.minimum(e[1:], wy)
    e[:-1] = np.minimum(e[:-1], wy)
    return e


# ============================================================================================== DRUNet
def _win(n, ov):
    w = np.ones(n, np.float32)
    r = (np.arange(ov, dtype=np.float32) + 0.5) / ov
    w[:ov] = r
    w[-ov:] = r[::-1]
    return w


def drunet(rgb, smap, tile=512, overlap=64, pad=48):
    """rgb H,W,3 float 0..1; smap scalar or H,W noise level in 8-bit units. Replicate padding: the frame's
    border pixels are extended, so a border row is never treated as an isolated line."""
    H, W = rgb.shape[:2]
    if np.isscalar(smap):
        smap = np.full((H, W), smap, np.float32)
    x = np.dstack([rgb, smap.astype(np.float32) / 255.0]).astype(np.float32)
    ph = max(tile, int(np.ceil((H + 2 * pad) / 8) * 8))
    pw = max(tile, int(np.ceil((W + 2 * pad) / 8) * 8))
    t0, l0 = (ph - H) // 2, (pw - W) // 2
    x = cv2.copyMakeBorder(x, t0, ph - H - t0, l0, pw - W - l0, cv2.BORDER_REPLICATE)
    acc = np.zeros((ph, pw, 3), np.float32)
    wacc = np.zeros((ph, pw, 1), np.float32)
    step = tile - overlap
    ys = sorted(set(list(range(0, ph - tile, step)) + [ph - tile]))
    xs = sorted(set(list(range(0, pw - tile, step)) + [pw - tile]))
    w2 = np.outer(_win(tile, overlap), _win(tile, overlap))[..., None]
    for y in ys:
        for xx in xs:
            region = np.s_[y:y+tile, xx:xx+tile]
            acc[region] += run_model("drunet", x[region]) * w2
            wacc[region] += w2
    return np.ascontiguousarray((acc / wacc)[t0:t0+H, l0:l0+W])


def analyse(D0, a, info, dbg=None):
    """Hard-edge core, link weights, distance to the core, soft-edge pins. Everything measured on the
    (already clean) DRUNet image."""
    h, w = D0.shape[:2]
    lab = rgb2lab(D0)
    gx = np.sqrt(((lab[:, 1:] - lab[:, :-1]) ** 2).sum(-1))
    gy = np.sqrt(((lab[1:] - lab[:-1]) ** 2).sum(-1))
    e = pixel_max(gx, gy, (h, w))  # Lab dE per pixel link
    # transition width = contrast over +-wr px along the gradient / peak gradient  (hard edge ~2.5-3 px,
    # soft shading edge > 5 px)
    labs = cv2.GaussianBlur(lab, (0, 0), 1.0)
    jxx = jyy = jxy = 0
    for c in range(3):
        sx = cv2.Sobel(labs[..., c], cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(labs[..., c], cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = jxx + sx * sx, jyy + sy * sy, jxy + sx * sy
    jxx, jyy, jxy = (cv2.GaussianBlur(j, (0, 0), a.rho) for j in (jxx, jyy, jxy))
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    nx, ny = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wr = a.width_r
    p1 = cv2.remap(lab, xx + wr * nx, yy + wr * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p2 = cv2.remap(lab, xx - wr * nx, yy - wr * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    contrast = np.sqrt(((p1 - p2) ** 2).sum(-1))
    epk = cv2.dilate(e, ell(2))
    width = contrast / np.maximum(epk, 1e-6)
    narrow = width <= a.hard_width
    seeds = (e >= a.g_hi) & narrow
    grow = (e >= a.g_lo) & (width <= a.hard_width + 1.0)
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(grow.astype(np.uint8), connectivity=8)
    has = np.zeros(n, bool)
    has[np.unique(lab_[seeds])] = True
    has[0] = False
    has &= stats[:, cv2.CC_STAT_AREA] >= a.min_area
    hard = has[lab_]
    # link weights: cut only the CORE of hard transitions (relative level beta of the local peak)
    g0l = np.maximum(a.g_lo, a.beta * cv2.dilate(e, ell(a.nms_r)))
    g0x = np.maximum(g0l[:, 1:], g0l[:, :-1])
    g0y = np.maximum(g0l[1:], g0l[:-1])
    wx = np.exp(-((gx / g0x) ** a.p)).astype(np.float32)
    wy = np.exp(-((gy / g0y) ** a.p)).astype(np.float32)
    wx[~(hard[:, 1:] | hard[:, :-1])] = 1.0
    wy[~(hard[1:] | hard[:-1])] = 1.0
    core = pixel_min(wx, wy, (h, w)) < 0.5  # band2: pixels of the hard transition core
    t = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    # soft edges = any other noticeable gradient. inside the halo zone the halo itself has a gradient ALONG
    # the normal of the hard edge (up to ~1 dE/px), so there the test uses the tangential component as well
    ts = cv2.GaussianBlur(t, (0, 0), 1.0)
    tx = cv2.Sobel(ts, cv2.CV_32F, 1, 0, ksize=3)
    ty = cv2.Sobel(ts, cv2.CV_32F, 0, 1, ksize=3)
    tn = np.maximum(np.sqrt(tx * tx + ty * ty), 1e-6)
    tx, ty = tx / tn, ty / tn
    gt = 0
    for c in range(3):
        sx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8.0
        sy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) / 8.0
        gt = gt + (sy * tx - sx * ty) ** 2
    gt = np.sqrt(gt)
    far = t > a.zone_r
    soft = (far & (e > a.g_soft)) | (~far & (t > a.soft_t) & ((e > a.g_soft_near) | (gt > a.g_soft_tan)))
    soft = cv2.morphologyEx(soft.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if a.soft_min_area > 0:  # a speck of "soft edge" that lies entirely inside the halo zone is halo residue
        ns, ls, st, _ = cv2.connectedComponentsWithStats(soft, connectivity=8)
        tmax = np.zeros(ns, np.float32)
        np.maximum.at(tmax, ls.ravel(), t.ravel())
        drop = (st[:, cv2.CC_STAT_AREA] < a.soft_min_area) & (tmax <= a.zone_r)
        drop[0] = False
        soft[drop[ls]] = 0
    softpin = (cv2.dilate(soft, ell(a.soft_dil)) > 0) & ~core
    info["hard_core_frac"] = round(float(core.mean()), 4)
    info["zone_frac"] = round(float((t <= a.zone_r).mean()), 4)
    info["softpin_frac"] = round(float(softpin.mean()), 4)
    if dbg:
        v = np.zeros((h, w, 3), np.uint8)
        v[t <= a.zone_r] = (70, 70, 70)
        v[softpin] = (60, 160, 255)
        v[core] = (255, 255, 255)
        cv2.imwrite(dbg + "_edges.png", v)
    return dict(core=core, t=t, softpin=softpin, wx=wx, wy=wy, e=e, lab=lab, width=width, epk=epk)


def find_blobs(rgb, D0, an, a, info, dbg=None):
    """Compact low-contrast blobs in the signal REMOVED by DRUNet (a faint freckle is 1-3 dE, the mottle
    ~0.3 dE at this scale) -> soft mask in [0,1] where the low noise level is used."""
    res = cv2.GaussianBlur(rgb2lab(rgb) - an["lab"], (0, 0), a.blob_sigma)
    m = np.sqrt((res ** 2).sum(-1))
    dist = np.maximum(an["t"] - 3.0, 0)
    inner = dist > 3.0
    m = np.where(dist > 1.0, m, 0.0)
    noise = float(np.median(m[inner]))
    thr = max(a.blob_min, a.blob_k * noise)
    cand = apply_hysteresis_threshold(m, 0.5 * thr, thr)
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if a.blob_area[0] <= area <= a.blob_area[1] and max(w, h) <= 1.8 * min(w, h) and area >= 0.6 * w * h:
            keep[i] = True
    mind = np.full(n, 1e3, np.float32)
    np.minimum.at(mind, lab_.ravel(), dist.ravel())
    keep &= mind >= a.blob_clear
    keep[0] = False
    mask = keep[lab_]
    info["blobs"] = int(keep.sum())
    info["blob_thr_dE"] = round(thr, 3)
    info["blob_xy"] = [[int(stats[i, 0] + stats[i, 2] // 2), int(stats[i, 1] + stats[i, 3] // 2)] for i in np.nonzero(keep)[0]][:40]
    if dbg:
        cv2.imwrite(dbg + "_blob_m.png", np.clip(m * 60, 0, 255).astype(np.uint8))
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    return np.clip(cv2.GaussianBlur(cv2.dilate(mask.astype(np.float32), ell(5)), (0, 0), 2.5), 0, 1)


def flat_fills(D0, an, a, info):
    """Small fills enclosed by hard edges (and soft-edge pins) whose interior is a plane to within
    --flat-thr levels RMS: no genuine internal shading -> their slow undulation (deviation from the plane)
    is attenuated to --flat-keep. Returns the correction to add to the base (zero elsewhere)."""
    free = (~an["core"]) & (~an["softpin"])
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    mask = np.zeros(free.shape, np.float32)
    plane = np.zeros(D0.shape, np.float32)
    t = an["t"]
    k = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < a.flat_area[0] or area > a.flat_area[1]:
            continue
        m = lab_[y:y + h, x:x + w] == i
        inner = m & (t[y:y + h, x:x + w] >= 4.0)
        if inner.sum() < 30:
            continue
        ys, xs = np.nonzero(inner)
        A = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float64)
        v = D0[y:y + h, x:x + w][inner].astype(np.float64)
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        r = (v - A @ coef) * 255.0
        rms = float(np.sqrt((r ** 2).sum(1).mean()))
        tilt = float(np.abs(coef[:2]).max() * max(w, h)) * 255.0  # plane amplitude over the fill
        if rms <= a.flat_thr and tilt <= a.flat_tilt:
            ys, xs = np.nonzero(m)
            A = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float64)
            plane[y:y + h, x:x + w][m] = (A @ coef).astype(np.float32)
            mask[y:y + h, x:x + w][m] = 1.0
            k += 1
    info["flat_fills"] = k
    info["flat_fill_frac"] = round(float(mask.mean()), 4)
    wgt = np.minimum(cv2.GaussianBlur(mask, (0, 0), 2.0) * 2.0 - 1.0, 1.0).clip(0, 1) * mask  # 0 at the fill border
    wgt = wgt * smoothstep(t, 2.0, 5.0)  # the edge band is handled by the band stage
    return (wgt * (1.0 - a.flat_keep))[..., None] * (plane - D0)


# ============================================================================ plateau field (zone-confined)
def geodesic(seed, domain, n):
    """Approximate Euclidean geodesic distance from `seed` inside `domain` (octagonal metric: alternating
    4- and 8-neighbour steps), up to n steps; unreached pixels get n + 1."""
    k8 = np.ones((3, 3), np.uint8)
    k4 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    g = np.full(seed.shape, n + 1, np.float32)
    g[seed] = 0
    cur = seed.astype(np.uint8)
    dom = (domain | seed).astype(np.uint8)
    for i in range(1, n + 1):
        nxt = cv2.dilate(cur, k4 if i % 2 else k8) & dom
        g[(nxt > 0) & (cur == 0)] = i
        cur = nxt
    return g


def core_endpoints(band2, prune):
    """Free ends of the hard-edge core (an edge that stops inside a fill, or a gap in the outline of a stroke):
    there the true boundary continues undetected, so nothing may be re-modelled around them."""
    k8 = np.ones((3, 3), np.float32)
    sk = _fast_skeletonize(np.ascontiguousarray(band2, bool))
    for _ in range(prune):  # remove short spurs of the skeleton (and shorten real branches by `prune`)
        nb = cv2.filter2D(sk.astype(np.float32), -1, k8, borderType=cv2.BORDER_CONSTANT) - sk
        sk &= nb >= 2
    nb = cv2.filter2D(sk.astype(np.float32), -1, k8, borderType=cv2.BORDER_CONSTANT) - sk
    ends = sk & (nb == 1)
    return ends


def stage_plateau(D, an, a, info, dbg=None):
    """Every mask here is a smooth function of Euclidean / geodesic distances (no rectangular structuring
    elements, no cut links inside a fill): the correction cannot have straight axis-aligned borders."""
    shape = an["t"].shape
    t, band2, softpin = an["t"], an["core"], an["softpin"]
    zr = a.zone_r
    wx = np.where(band2[:, 1:] | band2[:, :-1], 0.0, 1.0).astype(np.float32)
    wy = np.where(band2[1:] | band2[:-1], 0.0, 1.0).astype(np.float32)
    plat = ~band2
    zone = t <= zr
    # thin-structure membership s: 0 beside an ordinary edge (the pinned fill is <= zone_r away: "feet"),
    # rising smoothly to 1 with the geodesic distance from the pinned exterior (stroke interiors, slivers)
    g = geodesic(~zone, plat, int(zr + a.thin_fade + 4))
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    s = smoothstep(g, zr + 1.5, zr + 1.5 + a.thin_fade) * (plat & zone)
    ramp = smoothstep(t, zr - 3.0, zr)
    lf, lp = np.log(a.foot_d), np.log(a.pin)
    ld_feet = lf + (lp - lf) * ramp
    # ridge (medial axis) of the regions between hard edges: |grad t| drops below 1 there - a purely local,
    # shape-following measure (a thin stroke keeps its own ridge right up to a junction with a wider one)
    tgx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    tgy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    ridge = (1.0 - smoothstep(np.sqrt(tgx * tgx + tgy * tgy), a.ridge_g[0], a.ridge_g[1])) * plat
    ld_ridge = np.log(a.foot_d + (a.ridge_d - a.foot_d) * ridge)
    ld = (1.0 - s) * ld_feet + s * ld_ridge
    # free ends of the hard-edge core: pinned discs with a smooth border
    ends = core_endpoints(band2, a.end_prune)
    de = cv2.distanceTransform((~ends).astype(np.uint8), cv2.DIST_L2, 5)
    u = 1.0 - smoothstep(de, a.end_r[0] + a.end_prune, a.end_r[1] + a.end_prune)

    def weights(ld_):
        d_ = np.exp(ld_ + u * (lp - ld_)).astype(np.float32)
        d_[~zone] = a.pin
        d_[band2] = 1.0
        d_[softpin & zone] = a.pin
        return d_

    # outside the zone nothing may diffuse at all: cut the links there (pure identity)
    k3 = np.ones((3, 3), np.uint8)
    out_ = ~cv2.dilate(zone.astype(np.uint8), k3).astype(bool)
    wx[out_[:, 1:] & out_[:, :-1]] = 0.0
    wy[out_[1:] & out_[:-1]] = 0.0
    C, it = solve(D, weights(ld), wx, wy, a.lam2, a)
    if a.own[1] > 0:
        # the field may unify a thin structure along its ridge only by a halo / mottle-sized amount. Where the
        # ridge colour would move by more (a stroke that changes colour, the wide end of a stroke merging
        # into another fill, a different object reached through an opening) the ridge is pinned to the base
        # -> 2nd solve
        dv = cv2.GaussianBlur(np.abs(C - D).max(-1) * 255.0, (0, 0), 1.5)
        k = smoothstep(dv, a.own[0], a.own[1]) * (s > 0) * ridge
        k = np.clip(cv2.GaussianBlur(cv2.dilate(k, ell(2)), (0, 0), 1.5) * 1.5, 0, 1)
        info["own_px"] = int((k > 0.5).sum())
        if info["own_px"]:
            C, it = solve(D, weights(ld + k * (lp - ld)), wx, wy, a.lam2, a)
    info["cg_iters"] = it
    info["stroke_core_frac"] = round(float((s > 0.5).mean()), 4)
    info["core_ends"] = int(ends.sum())
    an["feet"], an["score"], an["ends_u"] = (plat & zone & (s <= 0)), s, u
    an["ends_wide"] = 1.0 - smoothstep(de, a.end_r[1] + a.end_prune, a.end_r[1] + a.end_prune + 8.0)
    # field actually used outside the band: correction limited and faded to zero at the zone border
    corr = C - D
    lim = a.halo_max / 255.0
    corr = lim * np.tanh(corr / lim)
    m = (1.0 - (1.0 - s) * smoothstep(t, zr - 2.0, zr)) * plat * zone
    Cm = D + m[..., None] * corr
    if dbg:
        v = np.zeros(shape + (3,), np.uint8)
        v[plat & zone] = (160, 120, 60)
        v[..., 1] = np.maximum(v[..., 1], (s * 200).astype(np.uint8))
        v[softpin & zone] = (60, 160, 255)
        v[band2] = (255, 255, 255)
        v[u > 0.5] = (0, 0, 255)
        cv2.imwrite(dbg + "_zones.png", v)
        cv2.imwrite(dbg + "_C.png", np.clip(C[..., ::-1] * 255, 0, 255).round().astype(np.uint8))
    return C, Cm


# ================================================================================== band synthesis (P1 stage C)
def orientation(rgb, sigma, rho):
    lab = cv2.GaussianBlur(rgb2lab(rgb), (0, 0), sigma)
    jxx = jyy = jxy = 0
    for c in range(3):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = jxx + gx * gx, jyy + gy * gy, jxy + gx * gy
    jxx, jyy, jxy = (cv2.GaussianBlur(j, (0, 0), rho) for j in (jxx, jyy, jxy))
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    return np.cos(th), np.sin(th)


def remap_alpha(al, k):
    """Steepen the mixing coefficient around 0.5: a^k / (a^k + (1-a)^k); 0, 0.5, 1 fixed, cannot overshoot.
    k may be a per-pixel array (1 = unchanged)."""
    if np.max(k) <= 1.0:
        return al
    al = np.clip(al, 0.0, 1.0)
    p, q = al ** k, (1.0 - al) ** k
    return p / np.maximum(p + q, 1e-12)


def hard_weights(an, a, info, dbg=None):
    """Per-pixel confidence that the nearest hard edge is a clean ISOLATED STEP (0..1, smooth):
    narrow transition, strong gradient, locally straight (no corner / tip / junction), a plateau of at least
    a few px on both sides (no thin stroke / sliver), no free end of the edge and no soft edge nearby.
    Evaluated on the edge core, eroded (conservative), carried to the band by nearest-core lookup, blurred.
    Returns (Wk for steepening, Wh for the dead-zone trim)."""
    t, core, lab = an["t"], an["core"], an["lab"]
    h, w = t.shape
    labs = cv2.GaussianBlur(lab, (0, 0), 1.0)
    jxx = jyy = jxy = 0
    for c in range(3):
        sx = cv2.Sobel(labs[..., c], cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(labs[..., c], cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = jxx + sx * sx, jyy + sy * sy, jxy + sx * sy
    jxx, jyy, jxy = (cv2.GaussianBlur(j, (0, 0), a.sharp_rho) for j in (jxx, jyy, jxy))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-9)
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    nx, ny = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    thick = cv2.dilate(t, ell(2))
    r = a.sharp_iso
    th1 = cv2.remap(thick, xx + r * nx, yy + r * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    th2 = cv2.remap(thick, xx - r * nx, yy - r * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    iso = smoothstep(np.minimum(th1, th2), a.sharp_plateau[0], a.sharp_plateau[1])
    straight = smoothstep(coh, a.sharp_coh[0], a.sharp_coh[1])
    hardw = 1.0 - smoothstep(an["width"], a.sharp_width[0], a.sharp_width[1])
    strong = smoothstep(an["epk"], a.g_hi, 2.0 * a.g_hi)
    ds = cv2.distanceTransform((~an["softpin"]).astype(np.uint8), cv2.DIST_L2, 5)
    nosoft = smoothstep(ds, 3.0, 8.0)
    noend = 1.0 - an.get("ends_wide", 0.0)
    Wh = hardw * strong
    Wk = Wh * iso * straight * nosoft * noend
    _, lbl = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    res = []
    for W in (Wk, Wh):
        lut = np.zeros(int(lbl.max()) + 1, np.float32)
        lut[lbl[core]] = W[core]
        W = lut[lbl]
        W = cv2.GaussianBlur(cv2.erode(W, ell(a.sharp_erode)), (0, 0), a.sharp_blur)
        res.append(np.clip(W, 0, 1))
    info["sharp_w_mean_band"] = round(float(res[0][t <= a.band_r].mean()), 3)
    if dbg:
        cv2.imwrite(dbg + "_sharpw.png", (res[0] * 255).astype(np.uint8))
    return res


def stage_band(D, Cm, C, an, a, info, dbg=None):
    t, band2 = an["t"], an["core"]
    h, w = t.shape
    Wk, Wh = hard_weights(an, a, info, dbg)
    nxf, nyf = orientation(D, 1.0, a.rho)
    zone = t <= a.band_r + a.ext
    band1 = t <= a.band_r
    zdist = cv2.distanceTransform(zone.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(zone)
    n = len(ys)
    inb1 = band1[ys, xs]
    nx, ny = nxf[ys, xs], nyf[ys, xs]
    in2 = band2[ys, xs]
    side = []
    for sgn in (1.0, -1.0):
        col = np.zeros((n, 3), np.float32)
        tf = np.full(n, 1e3, np.float32)
        seen = in2.copy()
        for k in range(1, a.reach + 1):
            px = np.clip(np.rint(xs + sgn * k * nx), 0, w - 1).astype(np.intp)
            py = np.clip(np.rint(ys + sgn * k * ny), 0, h - 1).astype(np.intp)
            b = band2[py, px]
            hit = (tf > 999) & seen & ~b
            col[hit] = C[py[hit], px[hit]]
            tf[hit] = k
            seen |= b
        side.append((col, tf))
    (c1, t1), (c2, t2) = side
    f1, f2 = t1 < 999, t2 < 999
    own = C[ys, xs]
    fp = D[ys, xs]
    wk, wh = Wk[ys, xs], Wh[ys, xs]
    fade = np.where(in2, 1.0, smoothstep(zdist[ys, xs], 0.0, 2.5))

    def synth(A, B, ok):
        """two-colour model of the base pixel between the colours A and B, and its confidence"""
        Dv = A - B
        nd = (Dv * Dv).sum(-1)
        al = ((fp - B) * Dv).sum(-1) / np.maximum(nd, 1e-9)
        cst = np.sqrt(np.maximum(nd, 1e-9))
        r_off = np.sqrt(((fp - (B + al[:, None] * Dv)) ** 2).sum(-1)) * 255.0
        r_on = np.maximum(np.maximum(-al, al - 1.0), 0.0) * cst * 255.0
        t_on = np.maximum(a.tau[0], a.over * cst * 255.0)
        tr = np.clip((a.dead / 255.0) / cst, a.trim[0], a.trim[1])
        tr = np.where(inb1, tr, np.clip((a.dead_skirt / 255.0) / cst, a.trim[0], 0.45))
        tr = a.trim[0] + (tr - a.trim[0]) * wh  # full dead zone only on confidently hard edges
        al = np.clip((al - tr) / (1 - 2 * tr), 0, 1)
        al = remap_alpha(al, 1.0 + (a.sharpen - 1.0) * wk) * fade
        cf = ok * (1.0 - smoothstep(r_off, a.tau[0], a.tau[1])) * (1.0 - smoothstep(r_on, t_on, 2.0 * t_on))
        return B + al[:, None] * Dv, cf

    # core pixels: between the plateau colours of the two sides
    m_core, c_core = synth(c1, c2, f1 & f2)
    # plateau pixels: own colour vs the colour across the core in direction 1 / 2. Inside a thin structure
    # both cores are near: the two models are blended by the difference of the distances, so the result is
    # continuous across the medial axis (no "crack" along the ridge of a stroke)
    m1, cf1 = synth(np.where(f1[:, None], c1, own), own, np.ones(n, bool))
    m2, cf2 = synth(np.where(f2[:, None], c2, own), own, np.ones(n, bool))
    w1 = 0.5 + 0.5 * np.clip((t2 - t1) / a.ridge_blend, -1.0, 1.0)
    w1 = np.where(f1 & f2, w1 * w1 * (3 - 2 * w1), np.where(f1, 1.0, 0.0)).astype(np.float32)
    model = np.where(in2[:, None], m_core, w1[:, None] * m1 + (1 - w1[:, None]) * m2)
    conf = np.where(in2, c_core, w1 * cf1 + (1 - w1) * cf2)
    cm = np.ones((h, w), np.float32)
    cm[ys, xs] = conf
    if a.conf_erode > 0:
        cm = cv2.erode(cm, ell(a.conf_erode))
    cm = np.minimum(cm, cv2.GaussianBlur(cm, (0, 0), a.conf_sigma))
    cs = cm[ys, xs]
    out = Cm.copy()
    fbp = np.where(inb1[:, None], D[ys, xs], Cm[ys, xs])
    out[ys, xs] = fbp + cs[:, None] * (model - fbp)
    info["band_frac"] = round(float(zone.mean()), 4)
    info["band_conf_mean"] = round(float(cs.mean()), 3)
    if dbg:
        cv2.imwrite(dbg + "_conf.png", (cm * 255).astype(np.uint8))
    return out


def guard(out, D, a, info):
    """Suppress new specks and streaks relative to the DRUNet base."""
    med = cv2.medianBlur(out, 5)
    ho = np.abs(out - med).max(-1)
    hd = np.abs(D - cv2.medianBlur(D, 5)).max(-1)
    k5 = np.ones((5, 5), np.uint8)
    rng = (cv2.dilate(D, k5) - cv2.erode(D, k5)).max(-1)
    bad = (ho - hd) > a.guard / 255.0 + a.guard_rel * rng
    info["guard_px"] = int(bad.sum())
    if not bad.any():
        return out
    w = np.clip(cv2.GaussianBlur(cv2.dilate(bad.astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 1.0) * 1.6, 0, 1)
    return out + w[..., None] * (med - out)


# ================================================================================================ main
def denoise(rgb, a, dbg=None):
    info = {}
    D0 = drunet(rgb, float(a.sigma))
    an = analyse(D0, a, info, dbg)
    D = D0
    if a.blobs:  # faint compact details: taken from a low-noise-level pass through a soft local mask
        blobs = find_blobs(rgb, D0, an, a, info, dbg)
        if blobs.any():
            Dlo = drunet(rgb, float(a.sigma_lo))
            D = D + blobs[..., None] * (Dlo - D)
    if a.flat:
        D = D + flat_fills(D, an, a, info)
    out = D
    if a.edges:
        C, Cm = stage_plateau(D, an, a, info, dbg)
        out = stage_band(D, Cm, Cm, an, a, info, dbg) if a.band else Cm
        if a.guard > 0:
            out = guard(out, D, a, info)
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("1/3. DRUNet base")
    g.add_argument("--sigma", type=float, default=18.0, help="base noise level (8-bit units)")
    g.add_argument("--sigma-lo", type=float, default=2.0, help="noise level of the pass used on faint compact blobs (freckles)")
    g = ap.add_argument_group("2. analysis")
    g.add_argument("--g-hi", type=float, default=6.0, help="hard edge: seed gradient, Lab dE per pixel")
    g.add_argument("--g-lo", type=float, default=3.0, help="hard edge: hysteresis low gradient")
    g.add_argument("--hard-width", type=float, default=4.2, help="hard edge: max transition width (contrast / peak gradient), px")
    g.add_argument("--width-r", type=float, default=3.5)
    g.add_argument("--min-area", type=int, default=12)
    g.add_argument("--beta", type=float, default=0.6, help="relative cut level of the transition core")
    g.add_argument("--nms-r", type=int, default=2)
    g.add_argument("--p", type=float, default=6.0)
    g.add_argument("--rho", type=float, default=2.0)
    g.add_argument("--g-soft", type=float, default=0.45, help="soft edge (pinned): gradient outside the zone, dE/px")
    g.add_argument("--g-soft-near", type=float, default=1.5, help="soft edge inside the halo zone: gradient magnitude")
    g.add_argument("--g-soft-tan", type=float, default=0.5, help="soft edge inside the halo zone: component along the hard edge")
    g.add_argument("--soft-t", type=float, default=3.5, help="soft-edge test starts this far from the hard core")
    g.add_argument("--soft-dil", type=int, default=2)
    g.add_argument("--soft-min-area", type=int, default=16, help="soft specks smaller than this inside the halo zone are not pinned")
    g.add_argument("--no-blobs", dest="blobs", action="store_false")
    g.add_argument("--blob-sigma", type=float, default=2.0)
    g.add_argument("--blob-k", type=float, default=6.0)
    g.add_argument("--blob-min", type=float, default=0.6, help="minimum blob contrast in the removed signal (Lab dE after blur)")
    g.add_argument("--blob-area", type=int, nargs=2, default=(20, 700))
    g.add_argument("--blob-clear", type=float, default=3.0)
    g.add_argument("--no-flat", dest="flat", action="store_false", help="no stronger flattening of enclosed fills")
    g.add_argument("--flat-area", type=int, nargs=2, default=(60, 30000))
    g.add_argument("--flat-thr", type=float, default=1.5, help="max RMS (8-bit levels) around a plane for a 'flat' fill")
    g.add_argument("--flat-keep", type=float, default=0.3, help="fraction of the deviation from the plane kept in a flat fill")
    g.add_argument("--flat-tilt", type=float, default=8.0, help="max plane amplitude (levels) over the fill")
    g = ap.add_argument_group("4/5. hard-edge zone")
    g.add_argument("--no-edges", dest="edges", action="store_false", help="stop after DRUNet")
    g.add_argument("--no-band", dest="band", action="store_false", help="halo / stroke field only, no band re-synthesis")
    g.add_argument("--open-fade", type=float, default=5.0, help="fade (px) of the stroke correction at openings of its outline")
    g.add_argument("--zone-r", type=float, default=7.0, help="radius (px) of the zone around hard edges that may change")
    g.add_argument("--halo-max", type=float, default=14.0, help="soft limit (levels) of the halo / stroke correction")
    g.add_argument("--lam2", type=float, default=300.0)
    g.add_argument("--foot-d", type=float, default=0.02)
    g.add_argument("--pin", type=float, default=1000.0)
    g.add_argument("--ridge-g", type=float, nargs=2, default=(0.5, 0.9), help="ridge of a thin structure: |grad of the edge distance| ramp")
    g.add_argument("--ridge-d", type=float, default=1.0, help="data weight on the ridge of thin structures (strokes)")
    g.add_argument("--own", type=float, nargs=2, default=(2.5, 6.0), help="levels: the ridge of a thin structure is pinned to the base where unification would move it by more than this (ramp)")
    g.add_argument("--thin-fade", type=float, default=8.0, help="geodesic length (px) of the feet -> thin-structure transition")
    g.add_argument("--end-prune", type=int, default=5, help="skeleton spurs shorter than this are not edge ends")
    g.add_argument("--end-r", type=float, nargs=2, default=(4.0, 10.0), help="pin radius (full, zero) around free ends of hard edges")
    g.add_argument("--band-r", type=float, default=3.0, help="half width (px) of the re-synthesised band")
    g.add_argument("--ext", type=float, default=2.0, help="skirt beyond the band that is also re-synthesised")
    g.add_argument("--reach", type=int, default=16)
    g.add_argument("--ridge-blend", type=float, default=3.0, help="px: blend width of the two one-sided models at the axis of a thin structure")
    g.add_argument("--dead", type=float, default=2.0)
    g.add_argument("--dead-skirt", type=float, default=5.0)
    g.add_argument("--trim", type=float, nargs=2, default=(0.03, 0.12))
    g.add_argument("--tau", type=float, nargs=2, default=(8.0, 16.0))
    g.add_argument("--over", type=float, default=0.10)
    g.add_argument("--conf-erode", type=int, default=1)
    g.add_argument("--conf-sigma", type=float, default=1.0)
    g.add_argument("--sharpen", type=float, default=1.2, help="edge steepening gain K on confidently hard isolated step edges (1 = off, 1.2 default, 1.4 crisp)")
    g.add_argument("--sharp-rho", type=float, default=3.0, help="steepening: scale of the straightness test")
    g.add_argument("--sharp-coh", type=float, nargs=2, default=(0.80, 0.95), help="steepening: orientation coherence ramp")
    g.add_argument("--sharp-iso", type=float, default=5.0, help="steepening: plateaus are probed this far on both sides")
    g.add_argument("--sharp-plateau", type=float, nargs=2, default=(2.0, 3.5), help="steepening: required plateau half-width ramp")
    g.add_argument("--sharp-width", type=float, nargs=2, default=(3.2, 4.0), help="steepening: transition-width ramp (1 -> 0)")
    g.add_argument("--sharp-erode", type=int, default=2)
    g.add_argument("--sharp-blur", type=float, default=2.0)
    g.add_argument("--guard", type=float, default=2.5, help="new fine detail (levels) tolerated vs the DRUNet base (0 = off)")
    g.add_argument("--guard-rel", type=float, default=0.12, help="... plus this fraction of the local contrast")
    g = ap.add_argument_group("misc")
    g.add_argument("--cg-iters", type=int, default=2000)
    g.add_argument("--tol", type=float, default=2e-4)
    return ap
