"""Geometry for a rotating pinhole camera and an equirectangular panorama of the static scene.

Pixel conventions: pixel index i has its centre at i, so the principal point of a w-wide image is
(w - 1) / 2. Pyramid levels are INTER_AREA downscales, which keep that convention exact.
World direction of (yaw, pitch): (cos p sin y, sin p, cos p cos y), y down, as in solve.cam2world.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Cam:
    w: int
    h: int
    fx: float
    fy: float

    def __post_init__(self):
        self.fx, self.fy = float(self.fx), float(self.fy)
        x = ((np.arange(self.w) - (self.w - 1) / 2) / self.fx).astype(np.float32)
        y = ((np.arange(self.h) - (self.h - 1) / 2) / self.fy).astype(np.float32)
        self.X, self.Y = np.meshgrid(x, y)

    def level(self, lv: int) -> "Cam":
        w, h = max(1, round(self.w / 2**lv)), max(1, round(self.h / 2**lv))
        return Cam(w, h, self.fx * w / self.w, self.fy * h / self.h)

    def project(self, c):
        """Camera-frame points (..., 3) -> pixel x, y (no z check)."""
        return (self.fx * c[..., 0] / c[..., 2] + (self.w - 1) / 2,
                self.fy * c[..., 1] / c[..., 2] + (self.h - 1) / 2)

    def flows(self, pitch: float):
        """Pixel motion of the scene content per radian of yaw and of pitch: content seen at x after the
        change was at x + flow * delta before it. Returns (yaw_x, yaw_y, pitch_x, pitch_y)."""
        X, Y = self.X, self.Y
        cp, sp = np.float32(np.cos(pitch)), np.float32(np.sin(pitch))
        fx, fy = np.float32(self.fx), np.float32(self.fy)
        # camera-frame rotation vector of the change: yaw -> (0, cos p, sin p), pitch -> (-1, 0, 0)
        yx = fx * (cp * (1 + X * X) - sp * Y)
        yy = fy * (sp * X + cp * X * Y)
        px = fx * (X * Y)
        py = fy * (1 + Y * Y)
        return yx, yy, px, py


def downscale(img: np.ndarray, lv: int) -> np.ndarray:
    if lv == 0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w / 2**lv)), max(1, round(h / 2**lv))), interpolation=cv2.INTER_AREA)


@dataclass
class Pano:
    yaw0: float  # angle of pixel index 0
    pit0: float
    res: float  # pixels per radian
    w: int
    h: int

    @staticmethod
    def covering(yaw, pitch, cam: Cam, res: float, margin: float = np.radians(2)) -> "Pano":
        """Panorama grid covering every frame of a trajectory (yaw span + field of view must be < 360)."""
        hx, hy = (cam.w / 2) / cam.fx, (cam.h / 2) / cam.fy
        half_diag = np.arctan(np.hypot(hx, hy))
        p0 = max(-np.pi / 2, pitch.min() - half_diag - margin)
        p1 = min(np.pi / 2, pitch.max() + half_diag + margin)
        # widest yaw reach of a frame: its corners at the pitch where the view is closest to a pole
        reach = 0.0
        for p in (pitch.min(), pitch.max()):
            for sy in (-1, 1):
                d = _dir_of(np.array([hx, sy * hy, 1.0]), 0.0, p)
                reach = max(reach, abs(np.arctan2(d[0], d[2])))
            if abs(p) + np.arctan(hy) >= np.pi / 2:
                reach = np.pi
        reach = max(reach, np.arctan(hx))
        y0, y1 = yaw.min() - reach - margin, yaw.max() + reach + margin
        if y1 - y0 >= 2 * np.pi:
            # Very wide views (or looking steeply up or down) reach all the way round. Use the full circle,
            # centred on the trajectory; there is no wrap-around, so the seam is directly behind the
            # camera, where only the far corners of a few frames get cut off.
            y0 = (yaw.min() + yaw.max()) / 2 - np.pi
            return Pano(float(y0), float(p0), res, int(np.floor(2 * np.pi * res)), int(np.ceil((p1 - p0) * res)) + 1)
        return Pano(float(y0), float(p0), res, int(np.ceil((y1 - y0) * res)) + 1, int(np.ceil((p1 - p0) * res)) + 1)

    def level(self, lv: int) -> "Pano":
        s = 2**lv
        off = (s - 1) / (2 * self.res)
        return Pano(self.yaw0 + off, self.pit0 + off, self.res / s, max(1, round(self.w / s)), max(1, round(self.h / s)))

    def dirs(self):
        """Unit world direction per panorama pixel, as three (h, w) float32 arrays."""
        yaw = (self.yaw0 + np.arange(self.w) / self.res).astype(np.float32)
        pit = (self.pit0 + np.arange(self.h) / self.res).astype(np.float32)
        cp, sp = np.cos(pit)[:, None], np.sin(pit)[:, None]
        return cp * np.sin(yaw)[None], np.broadcast_to(sp, (self.h, self.w)).copy(), cp * np.cos(yaw)[None]

    def uv(self, dx, dy, dz):
        u = np.mod(np.arctan2(dx, dz) - self.yaw0, 2 * np.pi) * self.res  # yaw0 is the left edge
        v = (np.arctan2(dy, np.sqrt(dx * dx + dz * dz)) - self.pit0) * self.res
        return u.astype(np.float32), v.astype(np.float32)

    def uv_of(self, yaw, pitch):
        return np.mod(np.asarray(yaw) - self.yaw0, 2 * np.pi) * self.res, (np.asarray(pitch) - self.pit0) * self.res


def _dir_of(q, yaw, pitch):
    from .solve import cam2world

    d = cam2world(np.array(yaw), np.array(pitch)) @ q
    return d / np.linalg.norm(d)


def box_inv_depth(dx, dy, dz, rho):
    """Inverse distance (in units of the camera's pivot offset) from the pivot to the walls of an
    axis-aligned box, along unit directions d. rho = offset / distance to the +x, -x, +y, -y, +z, -z wall."""
    out = np.zeros_like(dx)
    for i, d in enumerate((dx, dy, dz)):
        out = np.maximum(out, np.where(d > 0, np.float32(rho[2 * i]) * d, -np.float32(rho[2 * i + 1]) * d))
    return out


def view_rays(X, Y, C, rho=None, detail=False):
    """World-frame rays (unnormalised, three arrays) along which the panorama is looked up for camera
    pixels with normalised coordinates X, Y.

    rho None: a camera turning about its own centre. Otherwise the centre sits behind the pivot of the
    rotation by a fixed offset (Minecraft before 1.14 renders first person from 0.1 blocks behind the
    eye), and the scene is taken to be an axis-aligned box around the pivot (see box_inv_depth). A pixel
    then sees the point where its ray from the displaced centre meets the box, and the panorama, which
    is centred on the pivot, is read in the direction of that point.
    detail: also return (derivative of the ray w.r.t. the inverse depth, index of the wall hit,
    d inverse depth / d rho of that wall, z of the ray in camera coordinates)."""
    C = np.asarray(C, np.float32)
    d = [C[i, 0] * X + C[i, 1] * Y + C[i, 2] for i in range(3)]
    if rho is None:
        return (d[0], d[1], d[2]) if not detail else ((d[0], d[1], d[2]), None, None, None, np.float32(1))
    qn = np.sqrt(X * X + Y * Y + 1)
    inv = np.zeros_like(X)
    which = np.zeros(X.shape, np.int8)
    dinv = np.zeros_like(X)
    for i in range(3):
        r = d[i] / qn
        for sgn, k in ((1.0, 2 * i), (-1.0, 2 * i + 1)):
            rk = np.float32(rho[k])
            den = 1 + rk * np.float32(sgn * C[i, 2])
            cand = rk * (sgn * r) / den
            better = (sgn * r > 0) & (cand >= inv)
            inv = np.where(better, cand, inv)
            which = np.where(better, np.int8(k), which)
            dinv = np.where(better, (sgn * r) / (den * den), dinv)
    out = tuple(d[i] - inv * qn * C[i, 2] for i in range(3))
    if not detail:
        return out
    return out, tuple(-qn * C[i, 2] for i in range(3)), which, dinv, 1 - inv * qn


def frame_to_pano_maps(cam: Cam, C: np.ndarray, pano: Pano, rho=None):
    """For every frame pixel, where it looks in the panorama (float32 u, v maps for cv2.remap)."""
    return pano.uv(*view_rays(cam.X, cam.Y, C, rho))


def footprint(cam: Cam, C: np.ndarray, pano: Pano, pad: int = 2):
    """Panorama bounding box (u0, v0, u1, v1), end-exclusive, of a frame."""
    xs = np.linspace(0, cam.w - 1, 33)
    ys = np.linspace(0, cam.h - 1, 19)
    bx = np.r_[xs, xs, np.zeros_like(ys), np.full_like(ys, cam.w - 1)]
    by = np.r_[np.zeros_like(xs), np.full_like(xs, cam.h - 1), ys, ys]
    q = np.stack([(bx - (cam.w - 1) / 2) / cam.fx, (by - (cam.h - 1) / 2) / cam.fy, np.ones_like(bx)], 1)
    d = q @ C.T
    u, v = pano.uv(d[:, 0], d[:, 1], d[:, 2])
    u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
    for s in (-1.0, 1.0):  # a pole inside the view: every yaw is visible
        c = C.T @ np.array([0.0, s, 0.0])
        if c[2] > 1e-6:
            x, y = cam.project(c)
            if -1 <= x <= cam.w and -1 <= y <= cam.h:
                u0, u1 = 0, pano.w
                v0, v1 = (min(v0, 0), v1) if s < 0 else (v0, max(v1, pano.h))
    return (max(0, int(np.floor(u0)) - pad), max(0, int(np.floor(v0)) - pad),
            min(pano.w, int(np.ceil(u1)) + pad + 1), min(pano.h, int(np.ceil(v1)) + pad + 1))


def pano_to_frame_maps(dirs, box, C: np.ndarray, cam: Cam, inv_depth=None):
    """For the panorama pixels in box, where they fall in the frame (x, y maps; outside/behind -> -10).
    inv_depth: per panorama pixel, pivot offset / distance of the scene (see view_rays), or None."""
    u0, v0, u1, v1 = box
    C = C.astype(np.float32)
    dx, dy, dz = (d[v0:v1, u0:u1] for d in dirs)
    cx = C[0, 0] * dx + C[1, 0] * dy + C[2, 0] * dz
    cy = C[0, 1] * dx + C[1, 1] * dy + C[2, 1] * dz
    cz = C[0, 2] * dx + C[1, 2] * dy + C[2, 2] * dz
    if inv_depth is not None:  # the camera centre sits behind the pivot: every point is that much further
        cz = cz + inv_depth[v0:v1, u0:u1]
    ok = cz > 1e-3
    cz = np.where(ok, cz, 1)
    x = np.where(ok, cam.fx * cx / cz + (cam.w - 1) / 2, -10).astype(np.float32)
    y = np.where(ok, cam.fy * cy / cz + (cam.h - 1) / 2, -10).astype(np.float32)
    return x, y
