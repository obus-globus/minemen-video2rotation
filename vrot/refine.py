"""Refine per-frame yaw/pitch by aligning every frame to a panorama of the static scene.

The first solution (chained frame-to-frame rotations + edge fixes) is good to a degree or so, worse
in fast flicks. With it, all frames are merged into one panorama of the static background; each frame
is then aligned to that panorama with only its own yaw and pitch free (Gauss-Newton on intensities,
full resolution). Rebuilding the panorama from the better rotations and repeating converges in a few
rounds. Each frame is measured against the same world model, so there is no drift and no smoothing
between frames. Along the way it estimates what all frames share: a screen-fixed gain map (vignette),
the focal length, the tilt of the world axes, and optionally the scene distance of a camera that
turns about a point in front of its centre (run() has the order of the steps).
"""

import cv2
import numpy as np

from .pano import (Cam, Pano, box_inv_depth, downscale, footprint, frame_to_pano_maps, pano_to_frame_maps,
                   view_rays)
from .solve import cam2world

BIT_LOWSAT, BIT_TARGET, BIT_OTHER = 1, 2, 4


class Model:
    """Panorama image, validity and image gradients at several pyramid levels."""

    def __init__(self, pano: Pano, img: np.ndarray, valid: np.ndarray, levels):
        self.pano, self.img, self.valid = pano, img.astype(np.float32), valid.astype(np.float32)
        self.lv = {}
        for lv in levels:
            self.lv[lv] = self._level(lv)

    def _level(self, lv):
        if lv == 0:
            pano, img, valid = self.pano, self.img, self.valid
        else:
            v = downscale(self.valid, lv)
            img = downscale(self.img * self.valid, lv) / np.maximum(v, 1e-6)
            pano, valid = self.pano.level(lv), (v > 0.999).astype(np.float32)
        gu = np.zeros_like(img)
        gv = np.zeros_like(img)
        gu[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
        gv[1:-1, :] = (img[2:, :] - img[:-2, :]) * 0.5
        good = cv2.erode(valid, np.ones((3, 3), np.uint8))  # gradients need valid neighbours
        return pano, img, good, gu, gv


def splat(gray, invalid, C, cam: Cam, pano: Pano, dirs, inv=None):
    """Warp a frame into its panorama footprint. Returns box, values (float32), valid (bool).
    inv: inverse-depth map of the panorama for a camera with a pivot offset (see pano.view_rays)."""
    box = footprint(cam, C, pano)
    x, y = pano_to_frame_maps(dirs, box, C, cam, inv)
    val = cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    bad = cv2.remap(invalid, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
    ok = (bad < 0.01) & (x > 0.5) & (y > 0.5) & (x < cam.w - 1.5) & (y < cam.h - 1.5)
    return box, val, ok


def sigma_of(r: np.ndarray) -> float:
    if r.size > 20000:
        r = r[:: r.size // 20000]
    return float(1.4826 * np.median(np.abs(r))) if r.size else 0.0


def _rays(X, Y, C):
    return (C[0, 0] * X + C[0, 1] * Y + C[0, 2], C[1, 0] * X + C[1, 1] * Y + C[1, 2],
            C[2, 0] * X + C[2, 1] * Y + C[2, 2])


def _sample(img, u, v):
    return cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()


def _pack(a, width=512):
    """1-D array -> 2-D (rows, width), zero padded (cv2.remap limits map sizes to 32767 per side)."""
    out = np.zeros(-(-a.size // width) * width, np.float32)
    out[: a.size] = a
    return out.reshape(-1, width)


def _duv(d, dd, res):
    """Change of panorama (u, v) for a change dd of the (unnormalised) world ray d."""
    dx, dy, dz = d
    ddx, ddy, ddz = dd
    r2 = dx * dx + dz * dz
    n2 = r2 + dy * dy
    du = (dz * ddx - dx * ddz) / r2
    dv = (ddy * r2 - dy * (dx * ddx + dz * ddz)) / (np.sqrt(r2) * n2)
    return (du * np.float32(res)).ravel(), (dv * np.float32(res)).ravel()


def align_frame(pyr, yaw, pitch, cam: Cam, model: Model, levels=(2, 1, 0), max_iter=15, keep=0.3, subset=None,
                stride0=2, centre=(0.0, 0.0), rho=None):
    """Gauss-Newton fit of one frame's yaw/pitch to the panorama model.

    pyr: {level: (image float32, valid bool)}. Only the `keep` fraction of pixels with the strongest
    model gradient is used (flat areas carry no information); at level 0 candidates are every
    stride0-th pixel (neighbouring pixels of compressed video are far from independent).
    subset: optional {level: bool mask} to restrict the pixels further (split-half precision).
    Returns yaw, pitch, info: cost (mean |residual|), n, cov (2x2, rad^2), fterms (normal-equation
    pieces for the corrections shared by all frames, see global_update; centre = (yaw, pitch) about
    which the panorama stretch is defined)."""
    info = {"cost": np.inf, "n": 0, "cov": np.full((2, 2), np.inf), "fterms": None, "sigma": 0.0}
    for lv in levels:
        img, ok = pyr[lv]
        cl = cam.level(lv)
        pano, pimg, pvalid, gu, gv = model.lv[lv]
        st = stride0 if lv == 0 else 1
        Xs, Ys = cl.X[::st, ::st], cl.Y[::st, ::st]
        # choose pixels: valid in frame and model, strongest model gradient
        C = cam2world(np.array(yaw), np.array(pitch)).astype(np.float32)
        u, v = pano.uv(*view_rays(Xs, Ys, C, rho))
        pv = cv2.remap(pvalid, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        g2 = (cv2.remap(gu, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) ** 2
              + cv2.remap(gv, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) ** 2)
        cand = ok[::st, ::st] & (pv > 0.999)
        if subset is not None:
            cand &= subset[lv][::st, ::st]
        if cand.sum() < 200:
            info["fail"] = True
            break
        thr = np.quantile(g2[cand][:: max(1, cand.sum() // 50000)], 1 - keep)
        sel = cand & (g2 >= thr)
        X, Y, I = _pack(Xs[sel]), _pack(Ys[sel]), _pack(img[::st, ::st][sel]).ravel()
        live = _pack(np.ones(int(sel.sum()), np.float32)).ravel() > 0
        res = np.float32(pano.res)
        for it in range(max_iter):
            cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
            C = cam2world(np.array(yaw), np.array(pitch)).astype(np.float32)
            # dC/dpitch for C = Ry(yaw) Rx(-pitch)
            Cp = np.array([[0, -sy * cp, -sy * sp], [0, -sp, cp], [0, -cy * cp, -cy * sp]], np.float32)
            d, dq, which, dinv, Zc = view_rays(X, Y, C, rho, detail=True)
            u, v = pano.uv(*d)
            dup, dvp = _duv(d, tuple(Cp[i, 0] * X + Cp[i, 1] * Y + Cp[i, 2] * Zc for i in range(3)), res)
            P, w0, Gu, Gv = (_sample(a, u, v) for a in (pimg, pvalid, gu, gv))
            Jy = Gu * res  # yaw only shifts the panorama sideways
            Jp = Gu * dup + Gv * dvp
            r = I - P
            good = live & (w0 > 0.999)
            s = max(sigma_of(r[good]), 1.0)
            w = good / (1.0 + (r / (2.5 * s)) ** 2)
            A = np.array([[np.sum(w * Jy * Jy), np.sum(w * Jy * Jp)], [0, np.sum(w * Jp * Jp)]], float)
            A[1, 0] = A[0, 1]
            b = np.array([np.sum(w * Jy * r), np.sum(w * Jp * r)], float)
            if not np.isfinite(A).all() or np.trace(A) <= 0 or good.sum() < 200:
                info["fail"] = True
                return yaw, pitch, info
            A += np.eye(2) * 1e-9 * np.trace(A)
            dl = np.linalg.solve(A, b)
            step = np.hypot(*dl) * cl.fx
            if step > 3.0:  # never jump more than a few pixels of this level at once
                dl *= 3.0 / step
            # Minecraft clamps pitch at straight up / straight down; past that the picture would be upside down
            yaw, pitch = yaw + dl[0], float(np.clip(pitch + dl[1], -np.pi / 2, np.pi / 2))
            if step < (0.003 if lv == levels[-1] else 0.03):
                break
        # shared parameters. Focal length: a larger f magnifies the rendering about the image centre
        # (rays shrink towards the axis). Stretch: the panorama scaled sideways / vertically about `centre`.
        Cf = C.copy()
        Cf[:, 2] = 0
        duf, dvf = _duv(d, tuple(-a for a in _rays(X, Y, Cf)), res)
        uc, vc = pano.uv_of(*centre)
        cols = [Gu * duf + Gv * dvf, -Gu * (u.ravel() - np.float32(uc)), -Gv * (v.ravel() - np.float32(vc))]
        if rho is not None:  # inverse depth of each wall of the box
            dui, dvi = _duv(d, dq, res)
            Ji = (Gu * dui + Gv * dvi) * dinv.ravel()
            cols += [np.where(which.ravel() == k, Ji, 0) for k in range(6)]
        Jg = np.stack(cols, 1)
        Jt = np.stack([Jy, Jp], 1)
        wJg = Jg * w[:, None]
        info.update(cost=float(np.mean(np.abs(r[good]))), n=int(np.sum(good)), sigma=s,
                    cov=s * s * np.linalg.inv(A) * st * st,
                    fterms=(A, b, (Jt.T @ wJg).astype(float), (Jg.T @ wJg).astype(float), (wJg.T @ r).astype(float)))
    return yaw, pitch, info


def align_free(pyr, C, cam: Cam, model: Model, levels=(2, 1, 0), max_iter=15, keep=0.3, down=None):
    """Like align_frame, but for a camera that may turn any way (three degrees of freedom) and for
    frames whose brightness is not yet corrected.

    C is the camera-to-world rotation matrix; steps are small rotations in the camera's own frame, so
    there is no direction in which it becomes ill-conditioned. Used where "up" is not known yet.
    Together with the rotation it fits a smooth brightness factor over the frame (a quadratic in the
    screen coordinates): Minecraft's vignette darkens the corners by up to half, so the same wall is
    brighter in the middle of one frame than at the edge of another, and that must not count as misfit.
    down: the world's down direction if it is known. Minecraft's camera never rolls, so its right-hand
    side stays perpendicular to it; the fit is then held to that, which leaves two degrees of freedom.
    Returns C, info (cost, n, fail)."""
    info = {"cost": np.inf, "n": 0}
    C = np.asarray(C, float)
    gain = np.zeros(6)
    for lv in levels:
        img, ok = pyr[lv]
        cl = cam.level(lv)
        pano, pimg, pvalid, gu, gv = model.lv[lv]
        Cf = C.astype(np.float32)
        u, v = pano.uv(*_rays(cl.X, cl.Y, Cf))
        pv = cv2.remap(pvalid, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        g2 = (cv2.remap(gu, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) ** 2
              + cv2.remap(gv, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) ** 2)
        cand = ok & (pv > 0.999)
        if cand.sum() < 100:
            info["fail"] = True
            break
        sel = cand & (g2 >= np.quantile(g2[cand], 1 - keep))
        X, Y, I = _pack(cl.X[sel]), _pack(cl.Y[sel]), _pack(img[sel]).ravel()
        live = _pack(np.ones(int(sel.sum()), np.float32)).ravel() > 0
        res = np.float32(pano.res)
        one = np.ones_like(X)
        xs, ys = (X / cl.X.max()).ravel(), (Y / cl.Y.max()).ravel()
        basis = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], 1)
        for it in range(max_iter):
            Cf = C.astype(np.float32)
            d = _rays(X, Y, Cf)
            u, v = pano.uv(*d)
            P, w0, Gu, Gv = (_sample(a, u, v) for a in (pimg, pvalid, gu, gv))
            # a small rotation w in the camera frame moves the ray q = (X, Y, 1) by w x q
            J = []
            for qx, qy, qz in ((0 * X, -one, Y), (one, 0 * X, -X), (-Y, X, 0 * X)):
                du, dv = _duv(d, tuple(Cf[i, 0] * qx + Cf[i, 1] * qy + Cf[i, 2] * qz for i in range(3)), res)
                J.append(Gu * du + Gv * dv)
            J = np.concatenate([np.stack(J, 1), basis * P[:, None]], 1)
            r = I - P * (1 + basis @ gain.astype(np.float32))
            good = live & (w0 > 0.999) & np.isfinite(J).all(1)
            J[~good] = 0
            if good.sum() < 30:
                info["fail"] = True
                return C, info
            s = max(sigma_of(r[good]), 1.0)
            w = good / (1.0 + (r / (2.5 * s)) ** 2)
            A = ((J * w[:, None]).T @ J).astype(float)
            b = ((J * w[:, None]).T @ r).astype(float)
            if not np.isfinite(A).all() or np.trace(A[:3, :3]) <= 0:
                info["fail"] = True
                return C, info
            if down is not None:  # no roll: (camera right) . down = 0, with a weight well above the picture's
                jr = np.zeros(9)
                jr[1], jr[2] = -(C[:, 2] @ down), C[:, 1] @ down
                lam = 30 * np.trace(A[:3, :3]) / 3
                A += lam * np.outer(jr, jr)
                b -= lam * jr * (C[:, 0] @ down)
            A[:3, :3] += np.eye(3) * 1e-9 * np.trace(A[:3, :3])
            A[3:, 3:] += np.eye(6) * 1e-3 * np.trace(A[3:, 3:])  # keeps the brightness factor near 1 where it is not needed
            dl = np.linalg.solve(A, b)
            step = np.linalg.norm(dl[:3]) * cl.fx
            if step > 3.0:
                dl *= 3.0 / step
            C = C @ cv2.Rodrigues(dl[:3])[0]
            gain = gain + dl[3:]
            if step < 0.03:
                break
        info.update(cost=float(np.mean(np.abs(r[good]))), n=int(good.sum()))
    return C, info


def upright(Cs, apply_to=None):
    """Yaw and pitch (rad) for camera-to-world matrices given in an arbitrary world frame, for a camera
    that never rolls: find the direction that is "down" for all of them (the one every camera's right
    vector is perpendicular to) and measure against it. Yaw 0 is the first camera's heading.
    apply_to: matrices to return the angles for, if not Cs. Also returns the leftover roll (deg)."""
    Cs = np.asarray(Cs)
    out = Cs if apply_to is None else np.asarray(apply_to)
    right = Cs[:, :, 0]
    vals, vecs = np.linalg.eigh(right.T @ right)
    down = vecs[:, 0]
    if vals[1] < 1e-3 * vals[2]:  # the camera only ever tilted: any axis across "right" fits, take the mean down
        m = Cs[:, :, 1].mean(0)
        down = m - (m @ vecs[:, 2]) * vecs[:, 2]
        down /= np.linalg.norm(down)
    if down @ Cs[:, :, 1].mean(0) < 0:  # the camera's own down never points up (pitch stays within +-90)
        down = -down
    f0 = out[0][:, 2] - (out[0][:, 2] @ down) * down  # heading of the first camera, on the ground plane
    if np.linalg.norm(f0) < 1e-6:
        f0 = np.cross(out[0][:, 0], down)
    f0 /= np.linalg.norm(f0)
    G = np.stack([np.cross(down, f0), down, f0])  # world -> levelled frame (x right, y down, z forward)
    fwd = out[:, :, 2] @ G.T
    rgt = out[:, :, 0] @ G.T
    # heading from the right-hand vector: it stays well defined when looking straight up or down
    yaw = np.arctan2(-rgt[:, 2], rgt[:, 0])
    mid = np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean())  # keep it within half a turn of its middle
    yaw = mid + np.mod(yaw - mid + np.pi, 2 * np.pi) - np.pi
    pitch = np.arcsin(np.clip(fwd[:, 1], -1, 1))
    roll = np.degrees(np.arcsin(np.clip(rgt[:, 1], -1, 1)))
    return yaw, pitch, roll


def global_update(fterms, fix_f=False, walls="fixed"):
    """Gauss-Newton step for the parameters shared by all frames, with each frame's own yaw/pitch
    eliminated: (delta log f, sideways stretch, vertical stretch of the panorama[, six inverse wall
    depths of the pivot-offset model]).

    Focal length and the angular scale of the whole solution nearly cancel (a longer focal length with
    proportionally smaller rotations explains the frames almost as well; only the wide-angle parts of
    the image tell them apart). Stepping f alone against a fixed panorama therefore crawls. Solving for
    f and the stretch together moves along that valley."""
    H = g = None
    for ft in fterms:
        if ft is None:
            continue
        A, b, Cg, Dg, eg = ft
        Ai_C = np.linalg.solve(A, Cg)
        H = (Dg - Cg.T @ Ai_C) if H is None else H + Dg - Cg.T @ Ai_C
        g = (eg - Ai_C.T @ b) if g is None else g + eg - Ai_C.T @ b
    if H is None:
        return np.zeros(3)
    # optional constraints as a basis T of allowed steps: x = T z
    m = len(g)
    cols = [np.eye(m)[i] for i in range(0 if not fix_f else 1, 3)]
    if m > 3 and walls == "tied":
        cols += [np.r_[np.zeros(3), np.ones(m - 3)]]
    elif m > 3 and walls == "free":
        cols += [np.eye(m)[i] for i in range(3, m)]
    T = np.array(cols).T
    Hz = T.T @ H @ T
    Hz = Hz + np.eye(len(Hz)) * 1e-9 * np.trace(Hz)  # walls nobody looks at have no data
    return T @ np.linalg.solve(Hz, T.T @ g)


# ---------------------------------------------------------------------------------------------
# multiprocessing workers: frames come from memmaps in the work dir, models from files there
# ---------------------------------------------------------------------------------------------

_G: dict = {}


def _init(work: str):
    cv2.setNumThreads(1)
    from pathlib import Path

    work = Path(work)
    _G["work"] = work
    _G["gray"] = np.load(work / "full_gray.npy", mmap_mode="r")
    _G["bits"] = np.load(work / "full_bits.npy", mmap_mode="r")
    _G["k9"] = np.ones((9, 9), np.uint8)
    _G["cache"] = {}


def _cached(kind, path, loader):
    """Per-worker cache of the newest file of each kind (models and gain maps change between rounds)."""
    key = (kind, str(path))
    if _G["cache"].get(kind, (None,))[0] != key:
        _G["cache"][kind] = (key, loader(path))
    return _G["cache"][kind][1]


def _cam(f: float) -> Cam:
    n, h, w = _G["gray"].shape
    return _cached("cam", f, lambda f: Cam(w, h, f, f))


def _gain(path):
    import os

    return None if path is None else _cached("gain", (path, os.stat(path).st_mtime_ns), lambda k: np.load(k[0]))


def _screen():
    """HUD and other screen-fixed pixels (the file grows during refinement, see estimate_gain)."""
    import os

    path = _G["work"] / "screen_invalid.npy"
    return _cached("screen", (str(path), os.stat(path).st_mtime_ns), lambda k: np.load(k[0]).astype(np.uint8))


def frame_invalid(t: int, use_targets: bool = False) -> np.ndarray:
    """uint8 mask of frame pixels that are not static background."""
    bits = _G["bits"][t]
    bad = cv2.dilate(bits & (BIT_LOWSAT | BIT_OTHER), _G["k9"]) | _screen()
    if not use_targets:
        bad = bad | cv2.dilate((bits & BIT_TARGET), _G["k9"])
    return (bad > 0).astype(np.uint8)


def frame_image(t: int, gain) -> np.ndarray:
    g = np.asarray(_G["gray"][t]).astype(np.float32)
    return g if gain is None else g / gain


def frame_pyramid(t, levels, gain=None, use_targets=False):
    g = frame_image(t, gain)
    ok = 1.0 - frame_invalid(t, use_targets).astype(np.float32)
    return {lv: (downscale(g, lv), downscale(ok, lv) > 0.999) for lv in levels}


def _dirs(pano: Pano):
    return _cached("dirs", (pano.yaw0, pano.pit0, pano.res, pano.w, pano.h), lambda _: pano.dirs())


def _inv(pano: Pano, rho):
    """Inverse-depth map of the panorama for the pivot-offset box model, or None."""
    if rho is None:
        return None
    key = (pano.yaw0, pano.pit0, pano.res, pano.w, pano.h, tuple(float(r) for r in rho))
    return _cached("inv", key, lambda _: box_inv_depth(*_dirs(pano), rho))


def _accum_task(args):
    """Sums for the background panorama at pyramid level lv. Without a prior: per-pixel histograms
    (for a median); with one: robust weighted sums around it."""
    pano, lv, f, ts, yaw, pitch, gain_path, prior_path, scale, rho = args
    cam = _cam(f).level(lv)
    pl = pano.level(lv)
    dirs = _dirs(pl)
    inv_map = _inv(pl, rho)
    gain = _gain(gain_path)
    prior = None if prior_path is None else np.load(prior_path)
    if prior is None:
        hist = np.zeros((64, pl.h, pl.w), np.uint16)
        vv, uu = np.mgrid[0:pl.h, 0:pl.w]
    else:
        S = np.zeros((pl.h, pl.w), np.float32)
        Wt = np.zeros((pl.h, pl.w), np.float32)
    for i, t in enumerate(ts):
        g = downscale(frame_image(t, gain), lv)
        inv = downscale(frame_invalid(t).astype(np.float32), lv)
        C = cam2world(np.array(yaw[i]), np.array(pitch[i]))
        (u0, v0, u1, v1), val, ok = splat(g, inv, C, cam, pl, dirs, inv_map)
        if prior is None:
            b = np.clip(val / 4, 0, 63).astype(np.intp)
            np.add.at(hist, (b[ok], vv[v0:v1, u0:u1][ok], uu[v0:v1, u0:u1][ok]), 1)
        else:
            pr = prior[v0:v1, u0:u1]
            w = ok / (1.0 + ((val - pr) / scale) ** 2)
            w[np.isnan(pr)] = ok[np.isnan(pr)]
            S[v0:v1, u0:u1] += w * val
            Wt[v0:v1, u0:u1] += w
    return (hist,) if prior is None else (S, Wt)


def build_background(pool, workers, pano: Pano, lv, f, yaw, pitch, work, gain_path=None, prior=None, scale=6.0,
                     frames=None, rho=None):
    """Background panorama at level lv (float32, NaN where not seen)."""
    ts = np.arange(len(yaw)) if frames is None else np.asarray(frames)
    parts = [ts[i::workers] for i in range(workers)]
    pl = pano.level(lv)
    if prior is None:  # median via coarse histograms, then one robust mean around it
        res = pool.map(_accum_task, [(pano, lv, f, p, yaw[p], pitch[p], gain_path, None, scale, rho) for p in parts])
        hist = sum(r[0].astype(np.uint32) for r in res)
        cnt = hist.sum(0)
        med = (np.argmax(np.cumsum(hist, 0) * 2 >= cnt[None], 0) * 4 + 2).astype(np.float32)
        med[cnt < 3] = np.nan
        prior = med
        scale = max(scale, 6.0)
    path = work / "bg_prior.npy"
    np.save(path, prior)
    res = pool.map(_accum_task, [(pano, lv, f, p, yaw[p], pitch[p], gain_path, str(path), scale, rho) for p in parts])
    S = sum(r[0] for r in res)
    Wt = sum(r[1] for r in res)
    return np.where(Wt > 0.5, S / np.maximum(Wt, 1e-6), np.nan).astype(np.float32)


def save_model(path, pano: Pano, img):
    np.savez(path, pano=np.array([pano.yaw0, pano.pit0, pano.res, pano.w, pano.h]), img=img)


def _model(path, levels):
    def load(path):
        z = np.load(path)
        pano = Pano(*z["pano"][:3], int(z["pano"][3]), int(z["pano"][4]))
        return Model(pano, np.nan_to_num(z["img"]), np.isfinite(z["img"]), levels)

    import os

    return _cached("model", (path, levels, os.stat(path).st_mtime_ns), lambda _: load(path))


def _layers(path):
    import os

    from . import targets as tg

    return None if path is None else _cached("layers", (path, os.stat(path).st_mtime_ns), lambda k: tg.load(k[0])[1])


def _composite(base: Model, layers, alive, levels):
    """Background with the layers of the targets alive in this frame pasted in."""
    img, valid = base.img.copy(), base.valid.copy()
    for k in alive:
        t = layers[k]
        u0, v0, u1, v1 = t.box
        a = np.where(np.isfinite(t.img), t.soft, 0)
        sub = img[v0:v1, u0:u1]
        sub[:] = a * np.nan_to_num(t.img) + (1 - a) * sub
        valid[v0:v1, u0:u1][a > 0.5] = 1
    return Model(base.pano, img, valid, levels)


def _align_task(args):
    """Models are stored at pyramid level `base`; frame level lv uses model level lv - base.
    With layers_path (base must be 0), targets are part of the model instead of being masked out."""
    ts, yaw, pitch, f, model_path, gain_path, levels, base, layers_path, split, centre, rho, chain = args
    mlv = tuple(lv - base for lv in levels)
    layers = _layers(layers_path)
    model = _model(model_path, mlv if layers is None else (0,))
    gain = _gain(gain_path)
    cam = _cam(f).level(base)
    out = []
    for i, t in enumerate(ts):
        pyr = frame_pyramid(t, levels, gain, use_targets=layers is not None)
        pyr = {lv - base: v for lv, v in pyr.items()}
        m = model
        if layers is not None:
            alive = tuple(k for k, tg in enumerate(layers) if tg.start <= t < tg.end)
            m = _cached("composite", (model_path, layers_path, alive, mlv),
                        lambda _: _composite(model, layers, alive, mlv))
        y0, p0 = (yaw[i], pitch[i]) if not chain or i == 0 else (out[-1][1], out[-1][2])
        y, p, info = align_frame(pyr, y0, p0, cam, m, mlv, centre=centre, rho=rho)
        extra = None
        if split:  # two more fits on complementary checkerboard halves, for a precision estimate
            ck = _cached("checker", (cam.h, cam.w, split), lambda k: checker(*k))
            ya, pa, _ = align_frame(pyr, y, p, cam, m, mlv[-1:], subset={mlv[-1]: ck}, rho=rho)
            yb, pb, _ = align_frame(pyr, y, p, cam, m, mlv[-1:], subset={mlv[-1]: ~ck}, rho=rho)
            extra = ((ya - yb) * np.cos(p), pa - pb)
        out.append((t, y, p, info["cost"], info["n"], info["cov"], info["fterms"], extra))
    return out


def align_all(pool, yaw, pitch, f, model_path, gain_path, levels, base=0, frames=None, chunk=24,
              layers_path=None, split=0, centre=(0.0, 0.0), rho=None, chains=None):
    """Align frames to the model. Returns yaw, pitch, cost, n, cov, {frame: shared-parameter terms},
    split-half differences."""
    ts = np.arange(len(yaw)) if frames is None else np.asarray(frames)
    lp = None if layers_path is None else str(layers_path)
    if chains is not None:  # each chain: frames in the order to fit them, each starting from the one before
        return pool.map(_align_task, [(np.asarray(c), np.full(len(c), y0), np.full(len(c), p0), f, str(model_path),
                                       gain_path, levels, base, lp, 0, centre, rho, True) for c, y0, p0 in chains])
    jobs = [(ts[s:s + chunk], yaw[ts[s:s + chunk]], pitch[ts[s:s + chunk]], f, str(model_path), gain_path, levels,
             base, lp, split, centre, rho, False)
            for s in range(0, len(ts), chunk)]
    y, p = yaw.copy(), pitch.copy()
    cost = np.full(len(yaw), np.nan)
    cnt = np.zeros(len(yaw), int)
    cov = np.full((len(yaw), 2, 2), np.inf)
    half = np.full((len(yaw), 2), np.nan)
    fterms = {}
    for res in pool.imap_unordered(_align_task, jobs):
        for t, yy, pp, c, k, cv_, ft, extra in res:
            y[t], p[t], cost[t], cnt[t], cov[t] = yy, pp, c, k, cv_
            fterms[int(t)] = ft
            if extra is not None:
                half[t] = extra
    return y, p, cost, cnt, cov, fterms, half


def _gain_task(args):
    """Screen-space sums of frame / rendered background (the vignette shows up as their ratio), and how
    often each screen pixel is far off the background even after the current gain (hand, overlays)."""
    ts, yaw, pitch, f, model_path, lv, gain_path, rho = args
    model = _model(model_path, (0,))
    pano, pimg, pvalid = model.lv[0][:3]
    cam = _cam(f).level(lv)
    gain = _gain(gain_path)
    gl = None if gain is None else downscale(gain, lv)
    S, N, base_n, bad_n = (np.zeros((cam.h, cam.w), np.float32) for _ in range(4))
    for i, t in enumerate(ts):
        g = downscale(np.asarray(_G["gray"][t]).astype(np.float32), lv)
        ok = downscale(1.0 - frame_invalid(t).astype(np.float32), lv) > 0.999
        C = cam2world(np.array(yaw[i]), np.array(pitch[i]))
        u, v = frame_to_pano_maps(cam, C, pano, rho)
        P = cv2.remap(pimg, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        pv = cv2.remap(pvalid, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ratio = g / np.maximum(P, 1.0)
        base = ok & (pv > 0.999) & (P > 8)
        good = base & (ratio > 0.5) & (ratio < 2.0)
        S += np.where(good, ratio, 0)
        N += good
        base_n += base
        if gl is not None:
            bad_n += base & (np.abs(ratio / gl - 1) > 0.25)
    return S, N, base_n, bad_n


def estimate_gain(pool, workers, yaw, pitch, f, model_path, lv, shape, frames=None, sigma=0.012, gain_path=None,
                  rho=None):
    """Screen-fixed brightness gain (e.g. Minecraft's vignette): smooth map with median 1, full resolution.

    model_path: background stored at level lv. sigma: smoothing radius as a fraction of the frame width.
    With gain_path (the current gain) also returns a full-resolution mask of screen pixels that disagree
    with the background in a large share of frames: screen-fixed things the colour masks missed."""
    ts = np.arange(len(yaw)) if frames is None else np.asarray(frames)
    parts = [ts[i::workers] for i in range(workers)]
    res = pool.map(_gain_task, [(p, yaw[p], pitch[p], f, str(model_path), lv, gain_path, rho) for p in parts])
    S, N, base_n, bad_n = (sum(r[j] for r in res) for j in range(4))
    ok = (N >= 0.02 * len(ts)).astype(np.float32)
    g = np.where(ok > 0, S / np.maximum(N, 1), 0).astype(np.float32)
    sg = sigma * g.shape[1]
    # normalised convolution: smooth where known, extrapolate into never-valid (HUD) areas
    num, den = g * ok, ok
    for k in (1, 4, 16):
        nb, db = cv2.GaussianBlur(num, (0, 0), sg * k), cv2.GaussianBlur(den, (0, 0), sg * k)
        gk = nb / np.maximum(db, 1e-6)
        out = gk if k == 1 else np.where(filled, out, gk)
        filled = (db > 0.05) if k == 1 else (filled | (db > 0.05))
    out = np.where(filled, out, 1.0)
    out /= np.median(out[ok > 0]) if ok.any() else 1.0
    h, w = shape
    gain = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR).clip(0.3, 3.0).astype(np.float32)
    outlier = (base_n >= 0.05 * len(ts)) & (bad_n > 0.4 * base_n)
    outlier = cv2.morphologyEx(outlier.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    outlier = cv2.dilate(outlier, np.ones((5, 5), np.uint8))
    return gain, cv2.resize(outlier, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def f_of(fov_deg: float, h: int) -> float:
    return (h / 2) / np.tan(np.radians(fov_deg / 2))


def fov_of(f: float, h: int) -> float:
    return float(np.degrees(2 * np.arctan((h / 2) / f)))


class Solver:
    """State of the refinement: trajectory, focal length, gain map, background panorama."""

    def __init__(self, pool, workers, work, yaw, pitch, f, log=print):
        self.pool, self.workers, self.work, self.log = pool, workers, work, log
        self.yaw, self.pitch, self.f = yaw.copy(), pitch.copy(), float(f)
        n, self.h, self.w = np.load(work / "full_gray.npy", mmap_mode="r").shape
        self.n = n
        self.gain_path = None
        self.model_path = work / "model.npz"
        self.cost = self.cov = None
        self.rho = None  # pivot-offset box model: six inverse wall depths, or None for a pure rotation
        self.fix_f = False  # the focal length is given, not fitted
        self.walls = "fixed"  # inverse wall depths: "fixed" (given), "tied" (fit one common value) or "free"
        self.version = 0
        self.min_target_radius = np.radians(0.8)

    def pano(self, yaw=None, pitch=None, f=None) -> Pano:
        """Panorama grid for a trajectory; the grid of the main trajectory is kept while it still fits,
        so that successive backgrounds line up pixel for pixel."""
        main = yaw is None and f is None
        if main and getattr(self, "fixed_pano", False):
            return self._pano
        f = f or self.f
        yaw, pitch = self.yaw if yaw is None else yaw, self.pitch if pitch is None else pitch
        cam = Cam(self.w, self.h, f, f)
        if main and getattr(self, "_pano", None) is not None:
            tight = Pano.covering(yaw, pitch, cam, 1.2 * f, margin=0.0)
            pn = self._pano
            if (abs(np.log(pn.res / (1.2 * f))) < 0.02 and tight.yaw0 >= pn.yaw0 and tight.pit0 >= pn.pit0
                    and tight.yaw0 + tight.w / tight.res <= pn.yaw0 + pn.w / pn.res
                    and tight.pit0 + tight.h / tight.res <= pn.pit0 + pn.h / pn.res):
                return pn
        pn = Pano.covering(yaw, pitch, cam, 1.2 * f, margin=np.radians(3))
        if main:
            self._pano = pn
            self.B = None
        return pn

    def round(self, lv, levels, frames=None, fit_f=False, traj=None, f=None, quiet=False, split=0):
        """Build the background at level lv from the current trajectory, then align frames to it.
        fit_f: also update the focal length and the angular scale of the trajectory (global_update).
        traj/f: evaluate another trajectory/focal length without adopting it. Returns the median cost,
        the aligned trajectory and the shared-parameter step."""
        yaw, pitch = (self.yaw, self.pitch) if traj is None else traj
        f = f or self.f
        pano = self.pano(*((None, None, None) if traj is None else (yaw, pitch, f)))
        prior = self._prior(pano, lv) if traj is None else None
        B = build_background(self.pool, self.workers, pano, lv, f, yaw, pitch, self.work, self.gain_path,
                             prior=prior, frames=frames, rho=self.rho)
        save_model(self.model_path, pano.level(lv), B)
        centre = (float(np.mean(yaw)), float(np.mean(pitch)))
        y, p, cost, cnt, cov, fterms, half = align_all(self.pool, yaw, pitch, f, self.model_path, self.gain_path,
                                                       levels, base=lv, frames=frames, split=split, centre=centre,
                                                       rho=self.rho)
        ts = np.arange(self.n) if frames is None else frames
        move = np.degrees(np.hypot((y - yaw) * np.cos(pitch), p - pitch))[ts]
        c = float(np.nanmedian(cost))
        g = global_update(fterms.values(), self.fix_f, self.walls) if fit_f else np.zeros(3)
        if not quiet:
            self.log(f"  level {lv} fov {fov_of(f, self.h):.3f}: moved median {np.median(move):.4f} p95 "
                     f"{np.percentile(move, 95):.4f} deg, cost {c:.3f}"
                     + (f", step: log f {g[0]:+.5f}, stretch {g[1]:+.5f} {g[2]:+.5f}" if fit_f else "")
                     + (f", walls {np.round(self.rho, 4).tolist()}" if fit_f and self.rho is not None else ""))
        if traj is None:
            self.yaw, self.pitch, self.cost, self.cov, self.half = y, p, cost, cov, half
            self.B, self.B_pano, self.B_lv = B, pano, lv
            if fit_f:
                self.apply_global(g)
        return c, (y, p), g

    def _prior(self, pano, lv):
        """Last background, resampled to level lv, if it is on the same panorama grid (saves the median pass)."""
        if getattr(self, "B", None) is None or self.B_pano is not pano:
            return None
        pl = pano.level(lv)
        return self.B if self.B.shape == (pl.h, pl.w) else cv2.resize(self.B, (pl.w, pl.h), interpolation=cv2.INTER_LINEAR)

    def background(self, lv=0):
        """(Re)build the background from the current trajectory without aligning."""
        pano = self.pano()
        prior = self._prior(pano, lv)
        self.B = build_background(self.pool, self.workers, pano, lv, self.f, self.yaw, self.pitch, self.work,
                                  self.gain_path, prior=prior, rho=self.rho)
        self.B_pano, self.B_lv = pano, lv
        save_model(self.model_path, pano.level(lv), self.B)

    def find_targets(self, lv=2, thr=14.0, chunk=24):
        """Targets from per-pixel on/off runs of the target colour in panorama space (see targets.py)."""
        from . import targets as tg

        pano = self.pano()
        B = build_background(self.pool, self.workers, pano, lv, self.f, self.yaw, self.pitch, self.work, self.gain_path,
                             rho=self.rho)
        path = self.work / "model_presence.npz"
        save_model(path, pano.level(lv), B)
        pl = pano.level(lv)
        jobs = [(np.arange(s, min(self.n, s + chunk)), self.yaw[s:s + chunk], self.pitch[s:s + chunk], self.f, pano, lv,
                 str(path), self.gain_path, thr, self.rho) for s in range(0, self.n, chunk)]
        tr = tg.RunTracker((pl.h, pl.w))
        state = np.empty((pl.h, pl.w), np.uint8)
        for res in self.pool.imap(_presence_task, jobs):
            for t, (u0, v0, u1, v1), st in res:
                state.fill(tg.UNKNOWN)
                state[v0:v1, u0:u1] = st
                tr.push(t, state)
        runs = tr.finish(self.n)
        np.save(self.work / "runs.npy", runs)
        segs = tg.segment(runs, (pl.h, pl.w), self.n)
        s = 2**lv
        out = []
        for mask, start, end, sc, ec in segs:
            vv, uu = np.nonzero(mask)
            pad = 3  # coarse pixels
            box = (max(0, (uu.min() - pad) * s), max(0, (vv.min() - pad) * s),
                   min(pl.w * s, (uu.max() + 1 + pad) * s), min(pl.h * s, (vv.max() + 1 + pad) * s))
            box = (box[0], box[1], min(box[2], pano.w), min(box[3], pano.h))
            t = tg.Target(len(out), start, end, bool(sc), bool(ec), tuple(int(b) for b in box))
            sub = mask[box[1] // s:box[3] // s, box[0] // s:box[2] // s].astype(np.uint8)
            t.coarse = cv2.resize(sub, (box[2] - box[0], box[3] - box[1]), interpolation=cv2.INTER_NEAREST) > 0
            out.append(t)
        return pano, out

    def build_layers(self, pano, candidates):
        """Full-resolution silhouette and appearance of each candidate; returns the ones that hold up."""
        import copy

        from . import targets as tg

        tinfo = [(i, t.start, t.end, t.box) for i, t in enumerate(candidates)]
        ts = np.arange(self.n)
        parts = [ts[i::self.workers] for i in range(self.workers)]
        res = self.pool.map(_layer_task, [(p, self.yaw[p], self.pitch[p], self.f, pano, self.gain_path, tinfo, self.rho)
                                          for p in parts])
        keep = []
        for i, cand in enumerate(candidates):
            accs = [r[i] for r in res if i in r]
            if not accs:
                continue
            t = copy.copy(cand)
            S, N, P = (sum(a[j] for a in accs) for j in range(3))
            tg.finish_target(t, pano, P, N, S, t.coarse)
            if t.dir is not None and t.radius >= self.min_target_radius:
                keep.append(t)
        if len(keep) >= 10:  # leftovers much smaller than the rest are fragments
            med = np.median([t.radius for t in keep])
            keep = [t for t in keep if t.radius >= 0.4 * med]
        keep = [t for t in keep if not self._hud_leak(t, pano)]
        for i, t in enumerate(keep):
            t.id = i
        self.targets, self.targets_pano = keep, pano
        self.layers_path = self.work / "layers.pkl"
        tg.save(self.layers_path, pano, keep)
        return keep

    def target_inverse_depth(self, lv):
        """Pivot offset / distance of the targets, from their apparent size, taking them to be one-block
        cubes aligned with the world axes: a unit cube seen from direction e shows an area of
        |ex| + |ey| + |ez|. Returns 0.0 if there are no targets."""
        pano, cand = self.find_targets(lv=lv)
        tl = self.build_layers(pano, cand)
        if not tl:
            return 0.0
        dist = np.array([np.sqrt(np.abs(t.dir).sum() / (np.pi * t.radius**2)) for t in tl])
        # the median over the frames the targets were seen in, not over the targets: a few glimpses of
        # part of a target at the edge of the view must not outvote targets that were there all along
        life = np.array([max(1, t.end - t.start) for t in tl], float)
        order = np.argsort(dist)
        share = (np.cumsum(life[order]) - life[order] / 2) / life.sum()
        q25, med, q75 = np.interp([0.25, 0.5, 0.75], share, dist[order])
        self.log(f"  {len(tl)} targets, distance median {med:.2f} blocks (quartiles {q25:.2f} to {q75:.2f})")
        return float(PIVOT_OFFSET / med)

    def _hud_leak(self, t, pano) -> bool:
        """Target-coloured HUD text that escapes the screen mask looks like a target while the camera
        holds still: it sits next to masked HUD pixels and the camera barely moved during its life."""
        ts = np.arange(t.start, min(t.end, self.n))
        fwd = cam2world(self.yaw[ts], self.pitch[ts])[:, :, 2]
        if np.degrees(np.arccos(np.clip(fwd @ fwd.mean(0) / np.linalg.norm(fwd.mean(0)), -1, 1))).max() > 1.0:
            return False
        mid = int(ts[len(ts) // 2])
        C = cam2world(np.array(self.yaw[mid]), np.array(self.pitch[mid]))
        c = C.T @ t.dir
        if c[2] <= 0:
            return False
        cam = Cam(self.w, self.h, self.f, self.f)
        x, y = cam.project(c)
        r = int(np.ceil(self.f * np.tan(t.radius) * 1.5)) + 8
        x0, y0, x1, y1 = int(x) - r, int(y) - r, int(x) + r, int(y) + r
        screen = np.load(self.work / "screen_invalid.npy")
        sub = screen[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        return sub.size > 0 and sub.mean() > 0.2

    def round_layered(self, levels=(0,), split=0):
        """Align to background + target layers (both must be current: background(0), build_layers)."""
        y, p, cost, cnt, cov, _, half = align_all(
            self.pool, self.yaw, self.pitch, self.f, self.model_path, self.gain_path, levels, base=0,
            layers_path=self.layers_path, split=split, rho=self.rho)
        move = np.degrees(np.hypot((y - self.yaw) * np.cos(self.pitch), p - self.pitch))
        self.log(f"  with targets: moved median {np.median(move):.4f} p95 {np.percentile(move, 95):.4f} deg, "
                 f"cost {np.nanmedian(cost):.3f}")
        self.yaw, self.pitch, self.cost, self.cov, self.half = y, p, cost, cov, half

    def repair(self, factor=3.0):
        """Refit frames that fit the model badly, starting from their neighbours' solutions.

        A frame that starts too far off (a fast flick in the first pass) can settle on the wrong edge and
        stay there through every round. Such frames stand out by their cost. Each stretch of them is
        refitted twice, walking in from the good frame after it and from the good frame before it, and a
        frame takes the new answer if it fits clearly better. Needs the model of the last round on disk."""
        cost = np.where(np.isfinite(self.cost), self.cost, np.inf)
        bad = cost > factor * np.nanmedian(self.cost)
        idx = np.flatnonzero(bad)
        if not len(idx):
            return 0
        chains = []
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            a, b = int(run[0]), int(run[-1])
            if b + 1 < self.n:
                chains.append((np.arange(b, a - 1, -1), self.yaw[b + 1], self.pitch[b + 1]))
            if a > 0:
                chains.append((np.arange(a, b + 1), self.yaw[a - 1], self.pitch[a - 1]))
        lv = self.B_lv
        # how well the present answers fit this same model (self.cost may come from a round with target
        # layers, which is not comparable)
        now = align_all(self.pool, self.yaw, self.pitch, self.f, self.model_path, self.gain_path, (lv,), base=lv,
                        frames=idx, rho=self.rho)[2]
        res = align_all(self.pool, self.yaw, self.pitch, self.f, self.model_path, self.gain_path,
                        (lv + 3, lv + 2, lv + 1, lv), base=lv, rho=self.rho, chains=chains)
        fixed = 0
        for out in res:
            for t, y, p, c, k, cv_, ft, _ in out:
                if c < 0.8 * now[t]:
                    fixed += 1
                    now[t] = c
                    self.yaw[t], self.pitch[t], self.cost[t], self.cov[t] = y, p, c, cv_
        self.log(f"  repair: {len(idx)} poorly fitting frames refitted from their neighbours, {int(fixed)} improved")
        return int(fixed)

    def use_reference(self, ref):
        """Take focal length, gain, scene distance and the panorama from a solved run (load_reference).
        The panorama stays as it is from then on: frames are only fitted to it."""
        self.f = f_of(ref["fov"], self.h)
        self.rho = None if not ref["pivot_inv_depth"] else np.full(6, ref["pivot_inv_depth"])
        self.gain_path = str(self.work / "gain_ref.npy")
        np.save(self.gain_path, ref["gain"])
        self._pano, self.fixed_pano = ref["pano"], True
        self.B, self.B_pano, self.B_lv = ref["B"], ref["pano"], 0
        save_model(self.model_path, ref["pano"], ref["B"])

    def track(self, chunk=60):
        """Yaw and pitch of every frame against the reference panorama, with no first solution."""
        pn = self._pano
        cam = Cam(self.w, self.h, self.f, self.f)
        hx, hy = np.arctan((cam.w / 2) / cam.fx), np.arctan((cam.h / 2) / cam.fy)
        y0, y1 = pn.yaw0 + 0.6 * hx, pn.yaw0 + pn.w / pn.res - 0.6 * hx
        p0, p1 = pn.pit0 + 0.6 * hy, pn.pit0 + pn.h / pn.res - 0.6 * hy
        step = np.radians(8)
        grid = [(float(y), float(p)) for y in np.arange(min(y0, y1), max(y0, y1) + 1e-9, step)
                for p in np.arange(min(p0, p1), max(p0, p1) + 1e-9, step)]
        levels = tuple(range(max(1, int(round(np.log2(self.w / 80)))), -1, -1))
        jobs = [(np.arange(s, min(self.n, s + chunk)), self.f, str(self.model_path), self.gain_path, levels, grid,
                 self.rho) for s in range(0, self.n, chunk)]
        self.cost = np.full(self.n, np.nan)
        self.cov = np.full((self.n, 2, 2), np.inf)
        self.half = np.full((self.n, 2), np.nan)
        for res in self.pool.imap_unordered(_track_task, jobs):
            for t, y, p, c, k, cv_ in res:
                self.yaw[t], self.pitch[t], self.cost[t], self.cov[t] = y, p, c, cv_
        # keep every frame inside the panorama's own range: unwrapping would turn one frame that was
        # fitted across the seam behind the camera into a 360 degree offset for all frames after it
        mid = pn.yaw0 + pn.w / pn.res / 2
        self.yaw = mid + np.angle(np.exp(1j * (self.yaw - mid)))
        self.log(f"  tracked {self.n} frames against the reference panorama, cost median {np.nanmedian(self.cost):.3f}")

    def align_only(self, levels=(1, 0), split=0):
        """Fit all frames to the model on disk without rebuilding it."""
        y, p, cost, cnt, cov, _, half = align_all(self.pool, self.yaw, self.pitch, self.f, self.model_path,
                                                  self.gain_path, levels, base=0, split=split, rho=self.rho)
        move = np.degrees(np.hypot((y - self.yaw) * np.cos(self.pitch), p - self.pitch))
        self.log(f"  fitted to the reference: moved median {np.median(move):.4f} p95 {np.percentile(move, 95):.4f} deg, "
                 f"cost {np.nanmedian(cost):.3f}")
        self.yaw, self.pitch, self.cost, self.cov, self.half = y, p, cost, cov, half

    def repair_all(self, max_passes=4):
        """repair() until nothing improves any more (frames fixed in one pass are the good neighbours
        of the next). Returns the number of frames improved."""
        total = 0
        for _ in range(max_passes):
            k = self.repair()
            total += k
            if not k:
                break
        return total

    def level_axes(self):
        """Rotate the trajectory onto the room's axes (see axis_tilt); the background is rebuilt by the
        next round. Needs a current background."""
        w, k = axis_tilt(self.B_pano.level(self.B_lv), self.B, self.f, self.yaw, self.pitch,
                         (self.w, self.h), rho=self.rho)
        self.log(f"  levelling on the room's edges ({k} views): yaw {np.degrees(w[1]):+.3f}, tilt "
                 f"{np.degrees(w[0]):+.3f} {np.degrees(w[2]):+.3f} deg")
        w[1] -= np.radians(90) * np.round(np.median(self.yaw + w[1]) / np.radians(90))  # yaw is modulo 90
        self.yaw, self.pitch = apply_tilt(self.yaw, self.pitch, w)
        self._pano = None

    def update_gain(self, frames=None):
        """Needs the model on disk to be the background at self.B_lv from the last round()."""
        G, outlier = estimate_gain(self.pool, self.workers, self.yaw, self.pitch, self.f, self.model_path, self.B_lv,
                                   (self.h, self.w), frames=frames, gain_path=self.gain_path, rho=self.rho)
        self.version += 1
        self.gain_path = str(self.work / f"gain_{self.version}.npy")
        np.save(self.gain_path, G)
        screen = np.load(self.work / "screen_invalid.npy")
        new = outlier & ~screen
        if new.mean() > 0.002:
            self.log(f"  masking {100 * new.mean():.1f} % more of the screen (persistently unlike the background)")
            np.save(self.work / "screen_invalid.npy", screen | outlier)
        return G

    def apply_global(self, g):
        """Change focal length and stretch the trajectory about its mean (see global_update)."""
        g = np.clip(g, -0.02, 0.02)
        cy, cp = float(np.mean(self.yaw)), float(np.mean(self.pitch))
        self.f *= float(np.exp(g[0]))
        self.yaw = cy + (self.yaw - cy) * (1 + g[1])
        self.pitch = cp + (self.pitch - cp) * (1 + g[2])
        if self.rho is not None and len(g) > 3:
            self.rho = np.clip(self.rho + g[3:9], 0.0, 0.3)

    def fit_globals(self, lv, max_rounds=14, tol=5e-5, frames=None):
        """Rounds with shared-parameter updates until they stop moving. The steps shrink geometrically
        (the panorama only follows the new scale after it is rebuilt), so once the ratio is stable the
        rest of the series is applied in one go."""
        hist = []
        for it in range(max_rounds):
            _, _, g = self.round(lv, (lv + 1, lv), fit_f=True, frames=frames)
            hist.append(g)
            if np.abs(g).max() < tol:
                break
            if it % 4 == 3:
                self.update_gain(frames)
            if len(hist) >= 3:
                with np.errstate(divide="ignore", invalid="ignore"):
                    r1, r2 = hist[-1][0] / hist[-2][0], hist[-2][0] / hist[-3][0]
                if 0.2 < r1 < 0.93 and abs(r1 - r2) < 0.25:
                    extra = np.clip(hist[-1] * r1 / (1 - r1), -0.01, 0.01)
                    self.log(f"  extrapolating: log f {extra[0]:+.5f}, stretch {extra[1]:+.5f} {extra[2]:+.5f}")
                    self.apply_global(extra)
                    hist = []


def _presence_task(args):
    """Per frame, the state of each panorama pixel in view at level lv: 1 target colour, 0 background,
    255 unknown (hidden by hand/HUD, or neither target colour nor background-like)."""
    from .targets import UNKNOWN

    ts, yaw, pitch, f, pano, lv, model_path, gain_path, thr, rho = args
    cam = _cam(f).level(lv)
    pl = pano.level(lv)
    dirs = _dirs(pl)
    inv_map = _inv(pl, rho)
    gain = _gain(gain_path)
    bg = _model(model_path, (0,))  # stored at level lv
    out = []
    for i, t in enumerate(ts):
        g = downscale(frame_image(t, gain), lv)
        inv = downscale(frame_invalid(t, use_targets=True).astype(np.float32), lv)
        tb = downscale(((_G["bits"][t] & BIT_TARGET) > 0).astype(np.float32), lv)
        C = cam2world(np.array(yaw[i]), np.array(pitch[i]))
        box, val, ok = splat(g, inv, C, cam, pl, dirs, inv_map)
        u0, v0, u1, v1 = box
        x, y = pano_to_frame_maps(dirs, box, C, cam, inv_map)
        pres = cv2.remap(tb, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        b, bv = bg.img[v0:v1, u0:u1], bg.valid[v0:v1, u0:u1] > 0
        state = np.full(val.shape, UNKNOWN, np.uint8)
        state[ok & (pres < 0.05) & ((np.abs(val - b) < thr) | ~bv)] = 0
        state[ok & (pres > 0.5)] = 1
        out.append((t, box, state))
    return out


def _layer_task(args):
    """Sums inside each target's box over its life: presence-weighted intensity, frames observed,
    target-colour presence."""
    ts, yaw, pitch, f, pano, gain_path, tinfo, rho = args  # tinfo: [(key, start, end, box)]
    cam = _cam(f)
    dirs = _dirs(pano)
    inv_map = _inv(pano, rho)
    gain = _gain(gain_path)
    acc = {}
    for i, t in enumerate(ts):
        alive = [ti for ti in tinfo if ti[1] <= t < ti[2]]
        if not alive:
            continue
        g = frame_image(t, gain)
        inv = frame_invalid(t, use_targets=True).astype(np.float32)
        tb = ((_G["bits"][t] & BIT_TARGET) > 0).astype(np.float32)
        C = cam2world(np.array(yaw[i]), np.array(pitch[i]))
        for k, _, _, box in alive:
            x, y = pano_to_frame_maps(dirs, box, C, cam, inv_map)
            val = cv2.remap(g, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            bad = cv2.remap(inv, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
            pres = cv2.remap(tb, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ok = (bad < 0.01) & (x > 0.5) & (y > 0.5) & (x < cam.w - 1.5) & (y < cam.h - 1.5)
            if k not in acc:
                acc[k] = [np.zeros(val.shape, np.float32) for _ in range(3)]
            pres = np.where(ok, pres, 0)
            acc[k][0] += pres * val
            acc[k][1] += ok
            acc[k][2] += pres
    return acc


def _cost_at(img, ok, cam: Cam, model_lv, C, rho=None):
    """Mean absolute difference between a frame and the model seen with the camera-to-world rotation C;
    inf if they hardly overlap."""
    pano, pimg, pvalid = model_lv[:3]
    u, v = frame_to_pano_maps(cam, C, pano, rho)
    P = cv2.remap(pimg, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pv = cv2.remap(pvalid, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    good = ok & (pv > 0.999)
    if good.sum() < 0.4 * ok.sum() or good.sum() < 100:
        return np.inf
    return float(np.mean(np.abs(img[good] - P[good])))


def _fit_cost(img, ok, cam: Cam, model_lv, yaw, pitch, rho):
    return _cost_at(img, ok, cam, model_lv, cam2world(np.array(yaw), np.array(pitch)), rho)


def locate(pyr, cam: Cam, model: Model, levels, grid, rho=None):
    """Find a frame's direction in a panorama without a starting point: try a coarse grid of directions
    at the lowest resolution, then fit from the best few. Returns yaw, pitch, info."""
    top = levels[0]
    img, ok = pyr[top]
    cl = cam.level(top)
    costs = [(_fit_cost(img, ok, cl, model.lv[top], y, p, rho), y, p) for y, p in grid]
    best = None
    for c, y, p in sorted(costs)[:4]:
        if not np.isfinite(c):
            continue
        yy, pp, info = align_frame(pyr, y, p, cam, model, levels, rho=rho)
        if best is None or info["cost"] < best[2]["cost"]:
            best = (yy, pp, info)
    return best if best is not None else (grid[0][0], grid[0][1], {"cost": np.inf, "n": 0, "cov": np.full((2, 2), np.inf)})


def _track_task(args):
    """Fit a stretch of consecutive frames to a fixed model: the first one is located from scratch, each
    following one starts from the one before, and a frame that fits badly is located from scratch again."""
    ts, f, model_path, gain_path, levels, grid, rho = args
    model = _model(model_path, levels)
    gain = _gain(gain_path)
    cam = _cam(f)
    out = []
    recent = []
    for i, t in enumerate(ts):
        pyr = frame_pyramid(t, levels, gain)
        if i == 0:
            y, p, info = locate(pyr, cam, model, levels, grid, rho)
        else:
            y, p, info = align_frame(pyr, out[-1][1], out[-1][2], cam, model, levels, rho=rho)
            if recent and info["cost"] > 2.5 * np.median(recent):
                y2, p2, info2 = locate(pyr, cam, model, levels, grid, rho)
                if info2["cost"] < 0.8 * info["cost"]:
                    y, p, info = y2, p2, info2
        if np.isfinite(info["cost"]):
            recent = (recent + [info["cost"]])[-30:]
        out.append((int(t), y, p, info["cost"], info["n"], info["cov"]))
    return out


def checker(h, w, block):
    yy, xx = np.mgrid[0:h, 0:w]
    return ((yy // block + xx // block) % 2).astype(bool)


def scene_hue(video, i0: int, i1: int, lowsat: int = 50, samples: int = 40):
    """The hue (OpenCV, 0-179) of a room that is all one colour, or None if the scene has several.
    Looked up in a few frames spread over [i0, i1): the peak of the hue histogram of the coloured
    pixels, accepted if at least 85 % of them are within 10 of it."""
    cap = cv2.VideoCapture(str(video))
    hist = np.zeros(180)
    for t in np.unique(np.linspace(i0, max(i0, i1 - 2), samples).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, fr = cap.read()
        if ok:
            hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
            hist += np.bincount(hsv[..., 0][(hsv[..., 1] >= lowsat) & (hsv[..., 2] >= 50)], minlength=180)
    if hist.sum() == 0:
        return None
    peak = int(np.argmax(np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5), "valid")))
    dist = np.abs((np.arange(180) - peak + 90) % 180 - 90)
    return peak if hist[dist <= 10].sum() >= 0.85 * hist.sum() else None


def decode_full(video, work, i0: int, i1: int, target_hsv=(12, 35, 120, 80), lowsat: int = 50, hue_margin: int = 12):
    """Full-resolution grayscale frames [i0, i1) plus per-pixel class bits, as memmaps in work.

    Bits: low saturation (HUD text, white flashes), target colour, and "other": in a room that is all
    one colour (scene_hue), coloured pixels more than hue_margin away from its hue, which are things in
    front of the room such as another player or the first-person arm (hue_margin None: never set).
    Returns n, h, w."""
    hue0 = None if hue_margin is None else scene_hue(video, i0, i1, lowsat)
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = i1 - i0
    gray = np.lib.format.open_memmap(work / "full_gray.npy", "w+", np.uint8, (n, h, w))
    bits = np.lib.format.open_memmap(work / "full_bits.npy", "w+", np.uint8, (n, h, w))
    h0, h1, s0, v0 = target_hsv
    k9 = np.ones((9, 9), np.uint8)
    for i in range(i1):
        ok, fr = cap.read()
        if not ok:
            raise SystemExit("video ended early while decoding at full resolution")
        if i < i0:
            continue
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        gray[i - i0] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        target = (hh >= h0) & (hh <= h1) & (ss >= s0) & (vv >= v0)
        b = ((ss < lowsat) * BIT_LOWSAT) | (target * BIT_TARGET)
        if hue0 is not None:
            off = np.abs((hh.astype(np.int16) - hue0 + 90) % 180 - 90) > hue_margin
            # not next to target colour: the blend from a target into the wall passes through other hues
            near_target = cv2.dilate(target.astype(np.uint8), k9) > 0
            b |= (off & ~near_target & (ss >= lowsat) & (vv >= 50)) * BIT_OTHER
        bits[i - i0] = b
    gray.flush()
    bits.flush()
    return n, h, w


def screen_mask(hud: np.ndarray, w: int, h: int) -> np.ndarray:
    """HUD mask at full resolution. Text lines are closed sideways so that changing digits between
    static glyphs (scores, timers) are covered too."""
    m = cv2.resize(hud.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    k = max(3, round(w / 1280 * 41)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(3, k // 5) | 1, k), np.uint8))
    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0


PIVOT_OFFSET = 0.1  # blocks: Minecraft before 1.14 renders first person from this far behind the eye


def run(work, yaw, pitch, fov0, workers, log=print, targets=True, axes=True, fov_fixed=None, pivot=None,
        gain0=None, level_first=False):
    """Full refinement. yaw, pitch (rad) and fov0 (deg) come from the first solution; work holds
    full_gray.npy, full_bits.npy and screen_invalid.npy.

    axes: the scene is axis-aligned (Minecraft), so level the solution on its edges and make yaw 0 face
    along a world axis.
    fov_fixed: vertical FOV in degrees if it is known; otherwise it is fitted.
    pivot: None for a camera that turns about its own centre. For Minecraft before 1.14 (camera 0.1
    blocks behind the pivot): the distance of the scene in blocks, or "auto" to take it from the size of
    the targets, assuming they are one-block cubes.
    gain0: a gain map from an earlier run of the same setup, as the starting point.
    level_first: with axes, also level right after the coarse alignment. For a first solution whose
    vertical axis may be off by a degree (bootstrap): yaw and pitch cannot describe a view straight up
    or down about a tilted axis. Returns a dict."""
    from multiprocessing import get_context

    with get_context("spawn").Pool(workers, _init, (str(work),)) as pool:
        S = Solver(pool, workers, work, yaw, pitch, f_of(fov0, np.load(work / "full_gray.npy", mmap_mode="r").shape[1]), log)
        n, h, w = S.n, S.h, S.w
        lc = max(1, int(round(np.log2(w / 320))))
        sub = np.arange(0, n, max(1, n // 1000))
        log("refine: coarse alignment and screen-fixed gain (vignette)")
        if gain0 is not None:
            S.gain_path = str(work / "gain_0.npy")
            np.save(S.gain_path, gain0)
        for _ in range(3 if gain0 is None else 1):
            S.round(lc, (lc + 2, lc + 1, lc), frames=sub)
            S.round(lc, (lc + 1, lc), frames=sub)
            S.update_gain(sub)
        if axes and level_first:
            S.level_axes()
            S.round(lc, (lc + 1, lc), frames=sub)

        costs = {}
        if fov_fixed is not None:
            f = f_of(fov_fixed, h)
            S.fix_f = True
        else:
            log("refine: field-of-view scan")
            sub4 = np.arange(0, n, max(1, n // 500))

            def ev(fov):
                f = f_of(fov, h)
                s = S.f / f  # angles from image motion scale like 1/f
                traj = (S.yaw.mean() + (S.yaw - S.yaw.mean()) * s, S.pitch.mean() + (S.pitch - S.pitch.mean()) * s)
                for r in range(3):
                    c, traj, _ = S.round(lc + 1, (lc + 3, lc + 2, lc + 1) if r == 0 else (lc + 2, lc + 1), frames=sub4,
                                         traj=traj, f=f, quiet=True)
                costs[fov] = c
                log(f"  fov {fov:g}: cost {c:.4f}")

            c0 = float(np.clip(round(fov_of(S.f, h)), 45, 115))
            for fov in c0 + np.arange(-15, 16, 5.0):
                ev(float(fov))
            while True:
                best = min(costs, key=costs.get)
                if best == min(costs) and best > 25:
                    ev(best - 5)
                elif best == max(costs) and best < 135:
                    ev(best + 5)
                else:
                    break
            a, b, c = costs.get(best - 5), costs[best], costs.get(best + 5)
            fov = best if a is None or c is None else best + 2.5 * (a - c) / (a - 2 * b + c)
            log(f"  scan minimum at {fov:.2f} deg")
            f = f_of(fov, h)
        s = S.f / f
        S.yaw = S.yaw.mean() + (S.yaw - S.yaw.mean()) * s
        S.pitch = S.pitch.mean() + (S.pitch - S.pitch.mean()) * s
        S.f = f
        S._pano = None
        log("refine: all frames; focal length and angular scale together")
        S.round(lc, (lc + 2, lc + 1, lc))
        S.fit_globals(lc)
        S.update_gain()
        for lv in range(lc - 1, 0, -1):
            S.fit_globals(lv, max_rounds=6)
            S.update_gain()
        if axes:
            S.level_axes()
        if pivot is not None:
            inv = S.target_inverse_depth(lc) if pivot == "auto" else PIVOT_OFFSET / float(pivot)
            if inv:
                log(f"refine: camera {PIVOT_OFFSET} blocks behind its pivot, scene {PIVOT_OFFSET / inv:.2f} blocks away")
                S.rho = np.full(6, inv)
                S.fit_globals(1, max_rounds=8)
                S.update_gain()
            else:
                log("refine: no targets to take the scene distance from; assuming a camera turning about its centre")
        # the focal length fitted at reduced resolution comes out slightly long; finish at full
        # resolution, on a subset of frames to keep it affordable
        S.fit_globals(0, max_rounds=6, frames=np.arange(0, n, max(1, n // 600)))
        S.round(0, (1, 0))
        if S.repair_all():
            S.round(0, (1, 0))
        S.round(0, (0,), split=0 if targets else 64)
        tlist, tpano = [], None
        if targets:
            log("refine: targets")
            tpano, cand = S.find_targets(lv=lc)
            S.background(0)
            tlist = S.build_layers(tpano, cand)
            log(f"  {len(tlist)} targets")
            if tlist:
                S.round_layered((0,))
                S.background(0)
                S.repair_all()
                tpano, cand = S.find_targets(lv=lc)
                tlist = S.build_layers(tpano, cand)
                S.round_layered((0,), split=64)
                S.background(0)
                if S.repair_all():  # refitted against the background alone: once more with the targets
                    S.round_layered((0,), split=64)
                    S.background(0)
                tlist = S.build_layers(tpano, cand)
                log(f"  {len(tlist)} targets")
            else:
                S.round(0, (0,), split=64)
        tilt = np.zeros(3)
        if axes:
            tilt, _ = axis_tilt(S.B_pano, S.B, S.f, S.yaw, S.pitch, (S.w, S.h), rho=S.rho)
            log(f"  leftover offset to the room's axes: yaw {np.degrees(tilt[1]):+.3f}, tilt {np.degrees(tilt[0]):+.3f} "
                f"{np.degrees(tilt[2]):+.3f} deg")
        gain = np.load(S.gain_path)
        return {"tilt_left": tilt, "pivot_inv_depth": None if S.rho is None else float(S.rho[0]), "yaw": S.yaw, "pitch": S.pitch, "f": S.f, "fov": fov_of(S.f, h), "cost": S.cost, "cov": S.cov,
                "half": S.half, "gain": gain, "B": S.B, "pano": S.B_pano, "targets": tlist, "targets_pano": tpano,
                "fov_scan": sorted(costs.items())}


def axis_tilt(pano: Pano, B, f, yaw, pitch, size, n_views: int = 80, width: int = 640, rho=None):
    """Small rotation (world-frame rotation vector, rad) that takes the solution's axes onto the room's,
    from straight edges in clean views rendered from the panorama B (given at any pyramid level, with
    its own pano grid). The y component is the yaw offset, known modulo 90 degrees. Also returns the
    number of views used.

    The mosaic fixes the vertical axis only weakly (it shows up as a need for roll between views far
    apart in yaw), so the solution can sit tilted by some tenths of a degree; the vanishing points of the
    room's edges pin it down."""
    from . import manhattan as mh

    w, h = size
    lv = int(round(np.log2(w / width)))
    cam = Cam(w, h, f, f).level(lv)
    img, valid = np.nan_to_num(B), np.isfinite(B).astype(np.float32)
    rows = []
    for t in np.linspace(0, len(yaw) - 1, n_views).astype(int):
        y, p = yaw[t], pitch[t]
        u, v = frame_to_pano_maps(cam, cam2world(np.array(y), np.array(p)), pano, rho)
        view = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = cv2.remap(valid, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
        seg = mh.segments(view.clip(0, 255).astype(np.uint8), cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        c = ((cam.w - 1) / 2, (cam.h - 1) / 2)
        fit = mh.orient(seg, cam.fx, *c, y, p, search=45.0, psearch=8.0, step=1.0)
        if fit is not None and fit[2] >= 0.5:
            fit = mh.orient(seg, cam.fx, *c, fit[0], fit[1], search=1.5, psearch=1.5, step=0.25)
            rows.append((y, p, np.angle(np.exp(4j * (fit[0] - y))) / 4, fit[1] - p))
    if len(rows) < 8:
        return np.zeros(3), len(rows)
    r = np.array(rows)
    y0 = np.angle(np.exp(4j * r[:, 2]).mean()) / 4  # circular mean modulo 90
    dyaw = np.angle(np.exp(4j * (r[:, 2] - y0))) / 4
    # small world rotation w: d pitch = wz sin(yaw) - wx cos(yaw); d yaw = wy - tan(pitch) (wz cos(yaw) + wx sin(yaw))
    sy, cy, tp = np.sin(r[:, 0]), np.cos(r[:, 0]), np.tan(r[:, 1])
    A = np.concatenate([np.stack([-cy, np.zeros_like(cy), sy], 1), np.stack([-tp * sy, np.ones_like(sy), -tp * cy], 1)])
    b = np.concatenate([r[:, 3], dyaw])
    wgt = np.ones(len(b))
    for _ in range(5):  # a few rounds of reweighting against bad edge fits
        sol = np.linalg.lstsq(A * wgt[:, None], b * wgt, rcond=None)[0]
        res = b - A @ sol
        sc = max(1.4826 * np.median(np.abs(res)), 1e-4)
        wgt = 1 / (1 + (res / (2 * sc)) ** 2)
    sol[1] += y0
    return sol, len(rows)


def apply_tilt(yaw, pitch, w):
    """Rotate every camera by the world-frame rotation vector w; returns new yaw, pitch (roll dropped)."""
    from scipy.spatial.transform import Rotation

    fwd = cam2world(yaw, pitch)[:, :, 2] @ Rotation.from_rotvec(w).as_matrix().T
    return np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2])), np.arcsin(np.clip(fwd[:, 1], -1, 1))


def shift_yaw(r: dict, dy: float):
    """Rotate the whole solution about the vertical axis (trajectory, panoramas, targets)."""
    r["yaw"] = r["yaw"] + dy
    seen = set()
    for key in ("pano", "targets_pano"):
        pn = r.get(key)
        if pn is not None and id(pn) not in seen:
            pn.yaw0 += dy
            seen.add(id(pn))
    c, s_ = np.cos(dy), np.sin(dy)
    R = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    for t in r["targets"]:
        t.dir = R @ t.dir


def frame_sd(r: dict) -> np.ndarray:
    """Per-frame noise estimate (deg) for yaw and pitch: the fit's formal standard deviations, scaled so
    that they agree overall with the split-half differences."""
    formal = np.degrees(np.sqrt(np.clip(np.array([np.diag(c) for c in r["cov"]]), 0, None)))
    half = np.degrees(r["half"])
    ok = np.isfinite(half).all(1) & np.isfinite(formal).all(1) & (formal > 0).all(1)
    if ok.sum() < 20:
        return formal
    k = np.median(np.abs(half[ok]) / 2 / formal[ok], 0) / 0.6745
    return formal * k


def load_reference(run_dir) -> dict:
    """What a finished run found out about the setup, for reuse on other videos of the same setup."""
    import json
    from pathlib import Path

    run_dir = Path(run_dir)
    summ = json.loads((run_dir / "summary.json").read_text())
    z = np.load(run_dir / "work" / "refine.npz")
    p = z["pano"]
    screen = run_dir / "work" / "screen_invalid.npy"
    return {"fov": float(summ["vfov_deg"]) if "f" not in z else fov_of(float(z["f"]), z["gain"].shape[0]),
            "pivot_inv_depth": summ.get("pivot_inv_depth"), "gain": z["gain"], "B": z["B"],
            "pano": Pano(float(p[0]), float(p[1]), float(p[2]), int(p[3]), int(p[4])),
            "cost_median": float(np.nanmedian(z["cost"])),
            "screen": np.load(screen) if screen.exists() else None, "dir": str(run_dir)}


def run_tracked(work, ref, workers, log=print, targets=True):
    """Solve a video against the panorama of an earlier run (same room, same place, same settings):
    no first pass, no fitting of shared parameters. work holds full_gray.npy, full_bits.npy and
    screen_invalid.npy. Returns the same kind of dict as run()."""
    from multiprocessing import get_context

    n, h, w = np.load(work / "full_gray.npy", mmap_mode="r").shape
    with get_context("spawn").Pool(workers, _init, (str(work),)) as pool:
        S = Solver(pool, workers, work, np.zeros(n), np.zeros(n), f_of(ref["fov"], h), log)
        S.use_reference(ref)
        lc = max(1, int(round(np.log2(w / 320))))
        log(f"tracking against the panorama of {ref['dir']}")
        S.track()
        S.repair_all()
        if not targets:
            S.align_only((0,), split=64)
        ratio = float(np.nanmedian(S.cost)) / max(ref["cost_median"], 1e-6)
        if ratio > 1.6:
            log(f"  WARNING: frames fit the reference panorama {ratio:.1f}x worse than its own video did. "
                "Different place, room or settings? Then reuse only the settings, not the panorama.")
        tlist, tpano = [], None
        if targets:
            log("refine: targets")
            tpano, cand = S.find_targets(lv=lc)
            tlist = S.build_layers(tpano, cand)
            if tlist:
                S.round_layered((0,), split=64)
                if S.repair_all():
                    S.round_layered((0,), split=64)
                tlist = S.build_layers(tpano, cand)
            else:
                S.align_only((0,), split=64)
            log(f"  {len(tlist)} targets")
        return {"tilt_left": np.zeros(3), "pivot_inv_depth": None if S.rho is None else float(S.rho[0]), "yaw": S.yaw,
                "pitch": S.pitch, "f": S.f, "fov": fov_of(S.f, h), "cost": S.cost, "cov": S.cov, "half": S.half,
                "gain": ref["gain"], "B": ref["B"], "pano": ref["pano"], "targets": tlist, "targets_pano": tpano,
                "fov_scan": [], "fit_vs_reference": ratio}


def _angle(A, B):
    """Angle (rad) of the rotation between two rotation matrices."""
    return float(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))


def bootstrap(work, fov_guess, log=print, zone=(0.55, 0.45), diag=None):
    """First solution without chaining: build a low-resolution panorama while going through the video
    and fit every new frame to what is there so far, starting from the frame before.

    Frame-to-frame steps add up their errors and need the wall edges to be pulled back, which can slip
    by 90 degrees (it does on very wide views). Fitting to a growing panorama has nothing to add up.
    The frames are fitted as rotations in the first frame's own coordinates (align_free), because which
    way is up is not known at the start, and yaw and pitch about an axis that is a little off cannot
    follow a camera that passes straight up or down. "Down" is the one direction that every frame's
    right-hand side is perpendicular to (Minecraft's camera never rolls); it is found on the way and
    gives yaw and pitch at the end (see upright).

    Each frame is fitted from where the frame before was and from where the motion was heading. If
    that fits worse than usual (a fast flick, a smeared picture), a grid of directions around the last
    one and the places the camera has been before are tried too. A frame that fits nowhere is left out
    of the panorama, and tried again at the end against the whole panorama, from the fitted frames on
    either side.
    zone: the lower right part of the screen (from these fractions on) is ignored, where a
    first-person arm is drawn. Returns yaw, pitch (rad)."""
    from scipy.spatial.transform import Rotation, Slerp

    _init(str(work))
    n, h, w = _G["gray"].shape
    f = f_of(fov_guess, h)
    lc = max(1, int(round(np.log2(w / 320))))
    cam = Cam(w, h, f, f).level(lc)
    res = 1.2 * cam.fx
    pano = Pano(-np.pi, -np.pi / 2, res, int(np.floor(2 * np.pi * res)), int(np.ceil(np.pi * res)) + 1)
    dirs = pano.dirs()
    S = np.zeros((pano.h, pano.w), np.float32)
    Wt = np.zeros((pano.h, pano.w), np.float32)
    levels = (lc + 2, lc + 1, lc)
    arm = np.zeros((h, w), np.float32)
    arm[int(zone[1] * h):, int(zone[0] * w):] = 1

    def frame(t):
        g = np.asarray(_G["gray"][t]).astype(np.float32)
        bad = np.maximum(frame_invalid(t).astype(np.float32), arm)
        return {lv - lc: (downscale(g, lv), downscale(1 - bad, lv) > 0.999) for lv in levels}, downscale(bad, lc)

    # Frames go into the panorama with a weight that is 1 in the middle of the screen and falls to 0
    # at 85 % of the way to the edges: the vignette darkens the outer part, and the outline of every
    # frame would otherwise be left in the panorama as an edge that later frames lock on to.
    centre = np.clip(1 - ((cam.X / cam.X.max()) ** 2 + (cam.Y / cam.Y.max()) ** 2) / 0.85**2, 0, 1).astype(np.float32)

    def model_now():
        valid = Wt >= 0.5
        return Model(pano, np.where(valid, S / np.maximum(Wt, 0.5), 0), valid, (2, 1, 0))

    def fit(pyr, model, starts):
        best = None
        for C0 in starts:
            C1, info = align_free(pyr, C0, cam, model, (2, 1, 0), down=down)
            if not info.get("fail") and (best is None or info["cost"] < best[1]):
                best = (C1, info["cost"])
        return best or (starts[0], np.inf)

    Cs = np.zeros((n, 3, 3))
    cost = np.full(n, np.nan)
    fitted = np.zeros(n, bool)
    keys = []  # where the camera has been: one pose per 10 degrees
    # search grid around the last place (pitch, yaw offsets in degrees): fine nearby, coarse further out
    offs = {(a, b) for a in range(-16, 17, 4) for b in range(-16, 17, 4)} | {(a, b) for a in range(-30, 31, 10) for b in range(-40, 41, 10)}
    around = [cv2.Rodrigues(np.radians([a, b, 0.0]))[0] for a, b in sorted(offs) if a or b]
    C, moving, how = np.eye(3), None, 0
    recent, still = [], []  # fit costs of the frames so far in which the camera moved / stood still
    tent, streak = None, 0  # best guess for the last frame if it did not fit; how many such frames in a row agree
    # Which way is down is found on the way: it is the direction that the right-hand side of every
    # frame so far is perpendicular to, known once the camera has turned sideways by some 15 degrees.
    # From then on the frames are held to it. Without that, each part of the panorama keeps the small
    # roll error of the frame that first saw it, and the errors add up as the panorama grows.
    down, down_from, rights = None, None, np.zeros((3, 3))
    for t in range(n):
        pyr, bad = frame(t)
        ok = True
        if t > 0:
            model = model_now()
            # What a good fit costs is learned from frames in which the camera moved: a still camera
            # repeats the same picture, which fits several times better than anything will later.
            limit = 2.5 * np.median(recent[-60:]) if len(recent) >= 10 else np.inf
            usual = 1.3 * np.median(recent[-15:] if len(recent) >= 5 else still + recent) if recent or still else np.inf
            # From the last place; if that fits worse than usual, from where the motion was heading. A
            # repeating texture (rows of blocks) has a wrong fit one block over that costs more than the
            # right one, so "worse than usual" is the cue to look further, not only "does not fit".
            C1, c1 = fit(pyr, model, [C] if tent is None else [C, tent[0]])
            how = 0
            if c1 > usual and moving is not None:
                C2, c2 = fit(pyr, model, [C @ moving])
                if c2 < c1:
                    C1, c1 = C2, c2
            if c1 > usual:  # still worse than usual: directions around the last place, then the places seen before
                img, okm = pyr[2]
                cl = cam.level(2)
                for k, places in ((1, [C @ R for R in around]), (2, keys)):
                    near = sorted((_cost_at(img, okm, cl, model.lv[2], K), i) for i, K in enumerate(places))[:4]
                    C2, c2 = fit(pyr, model, [places[i] for c, i in near if np.isfinite(c)] or [C])
                    if c2 < c1:
                        C1, c1, how = C2, c2, k
                    if c1 <= usual:
                        break
            ok = bool(np.isfinite(c1) and c1 <= limit)
            if not ok and np.isfinite(c1):
                # Five frames in a row that fit about equally, each next to the one before: that is the
                # camera, seen in a way that costs more than before (a darker part of the room, say).
                streak = streak + 1 if tent is not None and _angle(tent[0], C1) < np.radians(8) and c1 < 1.3 * tent[1] else 1
                tent = (C1, c1)
                if streak >= 5:
                    ok = True
                    fitted[t - streak + 1:t] = True
            cost[t] = c1
            if ok:
                moved = _angle(C, C1) > np.radians(0.3)
                moving = C.T @ C1 if fitted[t - 1] and moved else None
                (recent if moved else still).append(c1)
                C, tent, streak = C1, None, 0
            if diag is not None:
                diag.append((t, c1, how, ok))
        Cs[t], fitted[t] = (C, True) if ok else (tent[0] if tent else C, False)
        if ok:  # only frames that fit go into the panorama
            u0, v0, u1, v1 = box = footprint(cam, C, pano)
            x, y = pano_to_frame_maps(dirs, box, C, cam)
            val = cv2.remap(pyr[0][0], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            wt = cv2.remap(centre * (1 - bad), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            wt[cv2.remap(bad, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1) > 0.01] = 0
            wt[Wt[v0:v1, u0:u1] >= 40] = 0  # seen often enough: leave it, so that later slips cannot wear it down
            S[v0:v1, u0:u1] += wt * val
            Wt[v0:v1, u0:u1] += wt
            if all(_angle(K, C) > np.radians(10) for K in keys):
                keys.append(C.copy())
            if down is None:
                rights += np.outer(C[:, 0], C[:, 0])
                vals, vecs = np.linalg.eigh(rights)
                if t >= 30 and vals[1] > 0.02 * vals[2]:
                    down = vecs[:, 0] * np.sign(vecs[1, 0] or 1.0)  # the first frame's own down is at most 90 degrees off
                    down_from = t
    lost = int((~fitted).sum())
    if lost:  # second chance against the whole panorama, from the fitted frames on either side
        model = model_now()
        limit = 2.5 * np.nanmedian(cost[fitted])
        idx = np.flatnonzero(~fitted)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            for order, start in ((run, run[0] - 1), (run[::-1], run[-1] + 1)):
                if not 0 <= start < n:
                    continue
                C = Cs[start]
                for t in order:
                    if fitted[t]:
                        C = Cs[t]
                        continue
                    C1, c1 = fit(frame(t)[0], model, [C])
                    if c1 > limit:
                        break
                    C = Cs[t] = C1
                    cost[t], fitted[t] = c1, True
        left = np.flatnonzero(~fitted)
        if len(left) and fitted.sum() >= 2:  # still nothing: bridge between the neighbours
            good = np.flatnonzero(fitted)
            sl = Slerp(good, Rotation.from_matrix(Cs[good]))
            Cs[left] = sl(np.clip(left, good[0], good[-1])).as_matrix()
    yaw, pitch, roll = upright(Cs[fitted] if fitted.sum() >= 2 else Cs, Cs)
    # Minecraft's camera never rolls, so a frame that came out rolled was fitted wrongly: bridge it too
    rolled = fitted & (np.abs(roll) > 1.5 + 3 * np.median(np.abs(roll)))
    if rolled.any() and (fitted & ~rolled).sum() >= 2:
        keep = np.flatnonzero(fitted & ~rolled)
        yaw[rolled], pitch[rolled] = (np.interp(np.flatnonzero(rolled), keep, a[keep]) for a in (yaw, pitch))
    log(f"first pass (growing panorama, fov {fov_guess:g}): yaw {np.degrees(yaw.min()):.0f} to {np.degrees(yaw.max()):.0f}, "
        f"pitch {np.degrees(pitch.min()):.0f} to {np.degrees(pitch.max()):.0f} deg; {lost} of {n} frames did not fit "
        f"at first, {int((~fitted).sum())} at all, {int(rolled.sum())} came out rolled; "
        + ("the camera never turned sideways enough to tell which way is down" if down is None else
           f"down known from frame {down_from} on"))
    if diag is not None:
        diag.append((Cs, cost, fitted, roll))
    return yaw, pitch
