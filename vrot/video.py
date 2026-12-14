"""Decode a video into downscaled grayscale frames plus per-frame validity masks."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frames:
    gray: np.ndarray  # (n, H, W) uint8
    mask: np.ndarray  # (n, H, W) bool, True = usable for alignment
    fps: float
    src_size: tuple[int, int]  # (w, h) of the source video


def decode(path: Path, width: int, work: Path, mask_low_sat: bool, rects: list[tuple[int, int, int, int]]) -> Frames:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    sw, sh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = width
    h = int(round(sh * w / sw / 2)) * 2
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) + 16
    gray = np.lib.format.open_memmap(work / "gray.npy", "w+", np.uint8, (n_est, h, w))
    lowsat = np.lib.format.open_memmap(work / "lowsat.npy", "w+", np.bool_, (n_est, h, w))
    kernel = np.ones((9, 9), np.uint8)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n >= n_est:
            raise SystemExit("frame count larger than container reports; re-mux the video")
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        gray[n] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if mask_low_sat:
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            lowsat[n] = cv2.dilate((hsv[..., 1] < 50).astype(np.uint8), kernel) > 0
        n += 1
    gray, lowsat = gray[:n], lowsat[:n]

    static = static_overlay_mask(gray)
    for x0, y0, x1, y1 in rects:
        sx, sy = w / sw, h / sh
        static[int(y0 * sy) : int(np.ceil(y1 * sy)), int(x0 * sx) : int(np.ceil(x1 * sx))] = True
    cv2.imwrite(str(work / "static_mask.png"), static.astype(np.uint8) * 255)
    mask = np.lib.format.open_memmap(work / "mask.npy", "w+", np.bool_, (n, h, w))
    for i in range(n):
        mask[i] = ~static & ~lowsat[i]
    gray.flush()
    mask.flush()
    return Frames(gray, mask, fps, (sw, sh))


def static_overlay_mask(gray: np.ndarray) -> np.ndarray:
    """Pixels that stay put while the rest of the image moves: HUD, overlays, crosshair.

    Only frame pairs with real scene motion vote; a pixel is static if it is unchanged in
    most of them. Flat scene areas also come out "static", which is harmless because
    they carry no alignment signal anyway.
    """
    n = len(gray)
    idx = np.linspace(0, n - 2, min(n - 1, 400)).astype(int)
    diffs = np.stack([cv2.absdiff(gray[i], gray[i + 1]) for i in idx])
    moving = np.mean(diffs > 6, axis=(1, 2)) > 0.05
    if moving.sum() < 10:
        return np.zeros(gray.shape[1:], bool)
    unchanged = np.mean(diffs[moving] <= 2, axis=0)
    static = (unchanged > 0.85).astype(np.uint8)
    return cv2.dilate(static, np.ones((5, 5), np.uint8)) > 0


def hud_mask(gray: np.ndarray) -> np.ndarray:
    """Screen-fixed overlays only (text, icons, crosshair): static pixels that also have sharp edges in
    the temporal median. Unlike static_overlay_mask, flat scene areas are not included."""
    static = static_overlay_mask(gray)
    idx = np.linspace(0, len(gray) - 1, min(len(gray), 200)).astype(int)
    med = np.median(np.stack([gray[i] for i in idx]), 0).astype(np.uint8)
    edges = cv2.morphologyEx(med, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 15
    return cv2.dilate((static & edges).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
