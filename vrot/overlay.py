"""Verification video: draw a world-fixed yaw/pitch grid over the footage using the solved rotations.

If the rotations are right, the grid sticks to the scene like it was painted on the walls;
drift or a wrong FOV shows up as the grid sliding against the scene.

usage: python -m vrot.overlay VIDEO OUT_DIR [--step DEG]   (or vrot ... --overlay)
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .solve import cam2world


def grid_lines(yaw_deg, step: float = 10.0):
    """World-fixed grid for a trajectory: unit vectors along lines of constant yaw and of constant
    pitch, and the yaw values to label. Returns (list of (n, 3) arrays, label yaws in degrees)."""
    lo_y, hi_y = float(np.min(yaw_deg)) - 60, float(np.max(yaw_deg)) + 60
    lines = []
    s = np.radians(np.linspace(-89, 89, 360))
    yaws = np.arange(np.floor(lo_y / step) * step, hi_y, step)
    for gy in yaws:
        lines.append(np.stack([np.full_like(s, np.radians(gy)), s], 1))
    yy = np.radians(np.linspace(lo_y, hi_y, 720))
    for gp in np.arange(-80, 81, step):
        lines.append(np.stack([yy, np.full_like(yy, np.radians(gp))], 1))
    dirs = [np.stack([np.cos(l[:, 1]) * np.sin(l[:, 0]), np.sin(l[:, 1]), np.cos(l[:, 1]) * np.cos(l[:, 0])], 1)
            for l in lines]
    return dirs, yaws


def draw_grid(img, C, dirs, yaws, f, pivot=0.0, color=(80, 255, 80), font=0.5):
    """Draw the grid of grid_lines into img for the camera-to-world rotation C.
    pivot: camera centre behind the point it turns about (summary.json pivot_inv_depth)."""
    h, w = img.shape[:2]
    for d in dirs:
        r = d @ C  # world -> camera: C^T d
        z = r[:, 2] + pivot
        vis = r[:, 2] > 0.05
        zs = np.where(vis, z, 1)
        px = np.stack([f * r[:, 0] / zs + (w - 1) / 2, f * r[:, 1] / zs + (h - 1) / 2], 1)
        vis &= (np.abs(px[:, 0]) < 4 * w) & (np.abs(px[:, 1]) < 4 * h)
        idx = np.flatnonzero(vis)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) > 1:
                cv2.polylines(img, [np.round(px[run]).astype(np.int32)], False, color, 1, cv2.LINE_AA)
    for gy in yaws:
        d = np.array([np.sin(np.radians(gy)), 0.0, np.cos(np.radians(gy))]) @ C
        if d[2] > 0.1:
            x, y = f * d[0] / (d[2] + pivot) + (w - 1) / 2, f * d[1] / (d[2] + pivot) + (h - 1) / 2
            if 0 <= x < w and 0 <= y < h:
                cv2.putText(img, f"{gy:.0f}", (int(x) + 3, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, font, color, 1,
                            cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path, help="vrot output dir (reads rotations.csv + summary.json)")
    p.add_argument("--step", type=float, default=10.0, help="grid spacing in degrees")
    args = p.parse_args()
    print(render(args.video, args.out, args.step))


def render(video: Path, outdir: Path, step: float = 10.0) -> Path:
    summ = json.loads((outdir / "summary.json").read_text())
    rows = np.genfromtxt(outdir / "rotations.csv", delimiter=",", names=True)
    frame = rows["frame"].astype(int)
    yaw = np.radians(rows["yaw_deg"])
    pitch = np.radians(rows["pitch_deg"])
    by_frame = {f: i for i, f in enumerate(frame)}

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f = h / 2 / np.tan(np.radians(summ["vfov_deg"] / 2))
    pivot = summ.get("pivot_inv_depth") or 0.0
    dirs, yaws = grid_lines(rows["yaw_deg"], step)

    tmp = outdir / "overlay_noaudio.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i in by_frame:
            k = by_frame[i]
            draw_grid(img, cam2world(np.array(yaw[k]), np.array(pitch[k])), dirs, yaws, f, pivot)
            cv2.putText(img, f"yaw {np.degrees(yaw[k]):+7.2f}  pitch {np.degrees(pitch[k]):+6.2f}",
                        (w // 2 - 190, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(img)
        i += 1
    vw.release()
    out = outdir / "overlay.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-crf", "26",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)], check=True)
    tmp.unlink()
    return out


if __name__ == "__main__":
    main()
