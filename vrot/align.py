"""Direct photometric alignment of two frames under a pure camera rotation.

For a rotating pinhole camera, pixel a maps to pixel b via H = K R K^-1, where R takes
camera-a rays to camera-b rays. We fit R (as a rotation vector, optionally plus focal
length) by minimizing robust intensity differences over a Gaussian pyramid.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

LEVELS = (3, 2, 1)  # pyramid levels, coarse to fine; level 0 = working resolution
TRUNC = 30.0


def _pyr(img: np.ndarray, lv: int) -> np.ndarray:
    for _ in range(lv):
        img = cv2.pyrDown(img)
    return img


class Pyramid:
    def __init__(self, gray: np.ndarray, mask: np.ndarray):
        g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
        m = mask.astype(np.float32)
        self.img = {lv: _pyr(g, lv) for lv in LEVELS}
        self.mask = {lv: _pyr(m, lv) > 0.99 for lv in LEVELS}
        self.maskf = {lv: self.mask[lv].astype(np.float32) for lv in LEVELS}
        self.w0 = gray.shape[1]


def _residual_fn(A: Pyramid, B: Pyramid, lv: int, f0: float, fit_f: bool):
    a, ma = A.img[lv], A.mask[lv]
    b, mbf = B.img[lv], B.maskf[lv]
    h, w = a.shape
    s = w / A.w0

    def res(p):
        f = f0 * s * (np.exp(p[3]) if fit_f else 1.0)
        K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
        Hm = K @ Rotation.from_rotvec(p[:3]).as_matrix() @ np.linalg.inv(K)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        wb = cv2.warpPerspective(b, Hm, (w, h), flags=flags, borderValue=0)
        wm = cv2.warpPerspective(mbf, Hm, (w, h), flags=flags, borderValue=0)
        valid = ma & (wm > 0.99)
        return np.where(valid, wb - a, 0.0).ravel(), valid

    return res, f0 * s


def _score(res, p) -> tuple[float, float]:
    r, valid = res(p)
    nv = valid.sum()
    if nv == 0:
        return np.inf, 0.0
    return float(np.minimum(np.abs(r[valid.ravel()]), TRUNC).mean()), nv / valid.size


def _fit(res, p, fscale, max_nfev):
    r = least_squares(
        lambda q: res(q)[0], p, loss="soft_l1", f_scale=8.0, diff_step=1e-3,
        x_scale=np.r_[np.full(3, 1.0 / fscale), [0.05]][: len(p)], max_nfev=max_nfev,
    )
    return r.x


def align(A: Pyramid, B: Pyramid, f0: float, inits: list[np.ndarray], fit_f: bool = False):
    """Returns (rotvec, log_f_scale, cost, overlap). cost = mean truncated |intensity diff| at the finest level."""
    coarse = LEVELS[0]
    best = None
    for init in inits:
        p = np.r_[init, [0.0]] if fit_f else np.array(init, float)
        res, fs = _residual_fn(A, B, coarse, f0, fit_f)
        p = _fit(res, p, fs, 20)
        c, _ = _score(res, p)
        if best is None or c < best[1]:
            best = (p, c)
    p = best[0]
    for lv in LEVELS[1:]:
        res, fs = _residual_fn(A, B, lv, f0, fit_f)
        p = _fit(res, p, fs, 20)
    cost, overlap = _score(res, p)
    return p[:3], (p[3] if fit_f else 0.0), cost, overlap


def shift_init(A: Pyramid, B: Pyramid, f0: float) -> list[np.ndarray]:
    """Rotation guesses from phase correlation of the coarse images (both sign conventions)."""
    lv = LEVELS[0]
    a = np.where(A.mask[lv], A.img[lv], A.img[lv][A.mask[lv]].mean() if A.mask[lv].any() else 0)
    b = np.where(B.mask[lv], B.img[lv], B.img[lv][B.mask[lv]].mean() if B.mask[lv].any() else 0)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    s = A.img[lv].shape[1] / A.w0
    f = f0 * s
    out = []
    for sg in (1, -1):
        out.append(np.array([-np.arctan(sg * dy / f), np.arctan(sg * dx / f), 0.0]))
    return out
