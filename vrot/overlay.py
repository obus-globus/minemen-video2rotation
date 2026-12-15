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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path, help="vrot output dir (reads rotations.csv + summary.json)")
    p.add_argument("--step", type=float, default=10.0, help="grid spacing in degrees")
    args = p.parse_args()
    print(render(args.video, outdir, step))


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

    # world grid: lines of constant yaw and constant pitch, sampled densely
    lo_y, hi_y = np.degrees(yaw.min()) - 60, np.degrees(yaw.max()) + 60
    lines = []
    s = np.radians(np.linspace(-89, 89, 360))
    for gy in np.arange(np.floor(lo_y / step) * step, hi_y, step):
        lines.append(np.stack([np.full_like(s, np.radians(gy)), s], 1))
    yy = np.radians(np.linspace(lo_y, hi_y, 720))
    for gp in np.arange(-80, 81, step):
        lines.append(np.stack([yy, np.full_like(yy, np.radians(gp))], 1))
    dirs = [np.stack([np.cos(l[:, 1]) * np.sin(l[:, 0]), np.sin(l[:, 1]), np.cos(l[:, 1]) * np.cos(l[:, 0])], 1)
            for l in lines]

    tmp = outdir / "overlay_noaudio.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i in by_frame:
            k = by_frame[i]
            C = cam2world(np.array(yaw[k]), np.array(pitch[k]))
            for d in dirs:
                r = d @ C  # world -> camera: C^T d
                vis = r[:, 2] > 0.05
                z = np.where(vis, r[:, 2] + pivot, 1)  # pivot: camera centre behind the point it turns about
                px = np.stack([f * r[:, 0] / z + (w - 1) / 2, f * r[:, 1] / z + (h - 1) / 2], 1)
                for a, b, va, vb in zip(px[:-1], px[1:], vis[:-1], vis[1:]):
                    if va and vb and abs(a[0]) < 4 * w and abs(a[1]) < 4 * h:
                        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (80, 255, 80), 1, cv2.LINE_AA)
            for gy in np.arange(np.floor(lo_y / step) * step, hi_y, step):
                d = np.array([np.sin(np.radians(gy)), 0.0, np.cos(np.radians(gy))]) @ C
                if d[2] > 0.1:
                    x, y = f * d[0] / (d[2] + pivot) + (w - 1) / 2, f * d[1] / (d[2] + pivot) + (h - 1) / 2
                    if 0 <= x < w and 0 <= y < h:
                        cv2.putText(img, f"{gy:.0f}", (int(x) + 3, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (80, 255, 80), 1, cv2.LINE_AA)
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
