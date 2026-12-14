"""Absolute camera orientation from axis-aligned scene edges ("Manhattan world").

Minecraft geometry is built from axis-aligned blocks, so straight image edges point at one of
three vanishing points, fixed by the camera's yaw (mod 90 deg), pitch and focal length.
Scoring line segments against those vanishing points gives a drift-free orientation per frame.
"""

import cv2
import numpy as np
from scipy.optimize import minimize

from .solve import cam2world

SIGMA = np.radians(1.5)  # angular tolerance for a segment to count as pointing at a vanishing point


_CLAHE = cv2.createCLAHE(4.0, (4, 4))


def segments(gray: np.ndarray, mask: np.ndarray, min_len: float = 30.0) -> np.ndarray:
    """Line segments (x1, y1, x2, y2) whose midpoints lie in usable (unmasked) image area.

    Local contrast enhancement + blur brings out soft, shaded block edges (e.g. room corners).
    """
    img = cv2.GaussianBlur(_CLAHE.apply(np.ascontiguousarray(gray)), (0, 0), 2.5)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 0.8, 0.6, 1.0, 22.5, 0, 0.7, 1024)
    lines = lsd.detect(img)[0]
    if lines is None:
        return np.zeros((0, 4), np.float32)
    s = lines.reshape(-1, 4)
    length = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    mx = ((s[:, 0] + s[:, 2]) / 2).astype(int).clip(0, gray.shape[1] - 1)
    my = ((s[:, 1] + s[:, 3]) / 2).astype(int).clip(0, gray.shape[0] - 1)
    keep = (length >= min_len) & mask[my, mx]
    return s[keep]


def _seg_angles(seg: np.ndarray, yaw: float, pitch: float, f: float, cx: float, cy: float) -> np.ndarray:
    """For each segment, angle (rad) to the closest of the 3 vanishing-point directions."""
    C = cam2world(np.array(yaw), np.array(pitch))
    m = np.stack([(seg[:, 0] + seg[:, 2]) / 2, (seg[:, 1] + seg[:, 3]) / 2], 1)
    u = seg[:, 2:4] - seg[:, 0:2]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    best = np.full(len(seg), np.pi / 2)
    for k in range(3):
        d = C[k]  # world axis k expressed in camera coords = row k of C (C^T e_k)
        # image direction at m towards VP of d: derivative of projection of (ray(m) + t d)
        rx, ry = (m[:, 0] - cx) / f, (m[:, 1] - cy) / f
        # projection p(t) = f*(x+t dx)/(1+t dz); dp/dt at t=0 = f*(dx - x dz), f*(dy - y dz)
        vx, vy = d[0] - rx * d[2], d[1] - ry * d[2]
        nv = np.hypot(vx, vy) + 1e-12
        cosang = np.abs(u[:, 0] * vx + u[:, 1] * vy) / nv
        best = np.minimum(best, np.arccos(np.clip(cosang, 0, 1)))
    return best


def score(seg, yaw, pitch, f, cx, cy) -> float:
    w = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    a = _seg_angles(seg, yaw, pitch, f, cx, cy)
    return float(np.sum(w * np.exp(-0.5 * (a / SIGMA) ** 2)) / max(w.sum(), 1e-9))


def orient(seg, f, cx, cy, yaw0=None, pitch0=None, search=45.0, psearch=20.0, step=2.0):
    """Best (yaw, pitch, score), radians. Vectorized grid search (yaw mod 90 around yaw0), then a finer
    grid around the best cell."""
    if len(seg) < 4:
        return None
    yc = 0.0 if yaw0 is None else yaw0
    pc = 0.0 if pitch0 is None else pitch0
    ys = yc + np.radians(np.arange(-search, search + 1e-9, step))
    ps = (np.radians(np.arange(-80, 80 + 1e-9, step)) if pitch0 is None
          else pc + np.radians(np.arange(-psearch, psearch + 1e-9, step)))
    for _ in range(2):
        gy, gp = np.meshgrid(ys, ps, indexing="ij")
        sc = _grid_scores(seg, gy.ravel(), gp.ravel(), f, cx, cy)
        k = sc.argmax()
        by, bp, bs = gy.ravel()[k], gp.ravel()[k], sc[k]
        fine = np.radians(step) * np.linspace(-1, 1, 9)
        ys, ps = by + fine, bp + fine
    return by, bp, bs


def _grid_scores(seg, yaw, pitch, f, cx, cy):
    """score() for many orientations at once; yaw/pitch are 1-D arrays of equal length."""
    w = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    m = np.stack([(seg[:, 0] + seg[:, 2]) / 2, (seg[:, 1] + seg[:, 3]) / 2], 1)
    u = (seg[:, 2:4] - seg[:, 0:2]) / w[:, None]
    rx, ry = (m[:, 0] - cx) / f, (m[:, 1] - cy) / f
    C = cam2world(yaw, pitch)  # (G, 3, 3); row k = world axis k in camera coords
    best = np.full((len(yaw), len(seg)), np.pi / 2)
    for k in range(3):
        d = C[:, k, :]
        vx = d[:, :1] - rx[None] * d[:, 2:3]
        vy = d[:, 1:2] - ry[None] * d[:, 2:3]
        cosang = np.abs(u[None, :, 0] * vx + u[None, :, 1] * vy) / (np.hypot(vx, vy) + 1e-12)
        best = np.minimum(best, np.arccos(np.clip(cosang, 0, 1)))
    return (np.exp(-0.5 * (best / SIGMA) ** 2) @ w) / max(w.sum(), 1e-9)


def offset_path(segs, yaw_rel, pitch_rel, f, cx, cy, step=2, pitch_span=40, jump_cost=0.15):
    """Slowly varying offset between a drifting relative trajectory and the room-aligned orientation.

    Viterbi over a 1-degree grid of (yaw offset mod 90, pitch offset); each frame's emission is how
    well its line segments fit the offset orientation, and moving more than one grid step between
    samples costs jump_cost per extra degree. Returns per-frame (yaw_offset, pitch_offset) in radians,
    with the yaw offset unwrapped (continuous).
    """
    n = len(yaw_rel)
    ts = np.arange(0, n, step)
    oy = np.radians(np.arange(90))
    op = np.radians(np.arange(-pitch_span, pitch_span + 1))
    gy, gp = np.meshgrid(oy, op, indexing="ij")
    gy, gp = gy.ravel(), gp.ravel()
    ny, npp = len(oy), len(op)
    em = np.zeros((len(ts), ny, npp))
    for i, t in enumerate(ts):
        if len(segs[t]) >= 4:
            em[i] = _grid_scores(segs[t], yaw_rel[t] + gy, pitch_rel[t] + gp, f, cx, cy).reshape(ny, npp)
    # transitions: separable max-filter over a +-R window with linear cost (periodic in yaw)
    R = 4
    cost_y = jump_cost * np.maximum(np.abs(np.arange(-R, R + 1)) - 1, 0)
    acc = em[0].copy()
    back = np.zeros((len(ts), ny, npp, 2), np.int16)
    for i in range(1, len(ts)):
        # yaw direction (periodic)
        cand = np.stack([np.roll(acc, d, axis=0) - cost_y[d + R] for d in range(-R, R + 1)])
        by = cand.argmax(0)
        acc1 = cand.max(0)
        cand2 = np.stack([np.roll(acc1, d, axis=1) - cost_y[d + R] for d in range(-R, R + 1)])
        # don't wrap pitch
        for d in range(1, R + 1):
            cand2[d + R, :, :d] = -np.inf
            cand2[-d + R, :, -d:] = -np.inf
        bp = cand2.argmax(0)
        acc = cand2.max(0) + em[i]
        back[i, ..., 0] = by.astype(np.int16) - R  # applied after pitch step on the source of acc1
        back[i, ..., 1] = bp.astype(np.int16) - R
    # backtrack
    iy, ip = np.unravel_index(acc.argmax(), acc.shape)
    path = np.zeros((len(ts), 2), int)
    for i in range(len(ts) - 1, -1, -1):
        path[i] = (iy, ip)
        if i == 0:
            break
        dp = back[i, iy, ip, 1]
        ip = ip - dp
        dy = back[i, iy, ip, 0]
        iy = (iy - dy) % ny
    yoff = np.unwrap(np.radians(path[:, 0]) * 4) / 4
    poff = op[path[:, 1]]
    return np.interp(np.arange(n), ts, yoff), np.interp(np.arange(n), ts, poff)


def fixes_along(segs, yaw, pitch, f, cx, cy, step=2, search=3.0, min_score=0.5):
    """Refined absolute (t, yaw, pitch, score) fixes near a trajectory that is already room-aligned."""
    out = []
    for t in range(0, len(yaw), step):
        r = orient(segs[t], f, cx, cy, yaw[t], pitch[t], search=search, psearch=search, step=0.5)
        if r is not None and r[2] >= min_score:
            out.append((t, r[0], r[1], r[2]))
    return np.array(out).reshape(-1, 4)


def fov_slope(segs, rv, f_pass, h, cx, cy, ref_yaw, ref_pitch, fovs, search=3.0):
    """For each candidate vertical FOV: median ratio of (fix yaw change) / (chain yaw change) over short
    windows. Relative rotations from image alignment scale like 1/f while vanishing-point fixes depend
    on f differently, so the true FOV is where the ratio crosses 1."""
    from .solve import chain, yaw_pitch_from_C

    out = []
    for fov in fovs:
        f = h / 2 / np.tan(np.radians(fov / 2))
        yr, _ = yaw_pitch_from_C(chain(rv * (f_pass / f)))
        fx = fixes_along(segs, ref_yaw, ref_pitch, f, cx, cy, step=6, search=search)
        t = fx[:, 0].astype(int)
        ratios = []
        for i in range(len(t)):
            for j in range(i + 1, min(i + 4, len(t))):
                dc = yr[t[j]] - yr[t[i]]
                if t[j] - t[i] <= 24 and abs(dc) > np.radians(3):
                    ratios.append((fx[j, 1] - fx[i, 1]) / dc)
        out.append(np.median(ratios) if len(ratios) >= 20 else np.nan)
    return np.array(out)
