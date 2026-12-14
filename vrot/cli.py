"""vrot: estimate camera yaw/pitch over time from a first-person video of a rotating (not moving) camera."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # workers are processes; avoid BLAS oversubscription

import argparse
import csv
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import align as al
from . import manhattan as mh
from . import solve
from .video import Frames, decode

_F: Frames | None = None  # per-process view of the decoded frames (memmapped)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def _init_worker(work: str, i0: int, i1: int):
    import cv2

    cv2.setNumThreads(1)
    global _F
    gray = np.load(Path(work) / "gray.npy", mmap_mode="r")[i0:i1]
    mask = np.load(Path(work) / "mask.npy", mmap_mode="r")[i0:i1]
    _F = Frames(gray, mask, 0.0, (0, 0))


def _pyr(i: int) -> al.Pyramid:
    return al.Pyramid(_F.gray[i], _F.mask[i])


def _consecutive_chunk(args):
    """Align (t, t+1) for t in [s, e), carrying the previous rotation forward as an initial guess."""
    s, e, f0, prior = args
    out = []
    prev = np.zeros(3)
    A = _pyr(s)
    for t in range(s, e):
        B = _pyr(t + 1)
        inits = [prev, np.zeros(3), *al.shift_init(A, B, f0)]
        if prior is not None:
            inits.insert(0, prior[t])
        rv, _, cost, ov = al.align(A, B, f0, inits)
        out.append((t, rv, cost, ov))
        prev, A = rv, B
    return out


def _segments(i: int):
    from . import manhattan

    return manhattan.segments(np.asarray(_F.gray[i]), np.asarray(_F.mask[i]))


def run_consecutive(pool, n, f0, prior, chunk=60):
    jobs = [(s, min(s + chunk, n - 1), f0, prior) for s in range(0, n - 1, chunk)]
    rv = np.zeros((n - 1, 3))
    cost = np.zeros(n - 1)
    ov = np.zeros(n - 1)
    for res in pool.imap_unordered(_consecutive_chunk, jobs):
        for t, r, c, o in res:
            rv[t], cost[t], ov[t] = r, c, o
    return rv, cost, ov


def f_of(fov, h):
    return h / 2 / np.tan(np.radians(fov / 2))


def anchored(segs, rv, f, h, w):
    """Chain + room-aligned offset: initial absolute trajectory, or None if the scene has no usable edges."""
    yr, pr = solve.yaw_pitch_from_C(solve.chain(rv))
    oy, op = mh.offset_path(segs, yr, pr, f, w / 2, h / 2)
    y0, p0 = yr + oy, pr + op
    fixes = mh.fixes_along(segs, y0, p0, f, w / 2, h / 2)
    return y0, p0, fixes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--out", type=Path, help="output dir (default: ./<video stem>_rotations)")
    p.add_argument("--fov", default="auto", help="vertical FOV in degrees (Minecraft's FOV setting), or 'auto'")
    p.add_argument("--no-manhattan", action="store_true",
                   help="scene is not axis-aligned (not Minecraft-like): skip edge-based drift correction; "
                        "yaw/pitch are then relative to the first frame and will drift")
    p.add_argument("--start", type=float, default=0.0, help="ignore video before this time (s)")
    p.add_argument("--end", type=float, default=None, help="ignore video after this time (s)")
    p.add_argument("--width", type=int, default=640, help="working resolution width")
    p.add_argument("--mask", action="append", default=[], metavar="x0,y0,x1,y1",
                   help="extra rectangle to ignore, in source pixels (repeatable)")
    p.add_argument("--no-hand-mask", action="store_true",
                   help="don't ignore low-saturation pixels (Minecraft hand/sleeve/grey UI)")
    p.add_argument("--overlay", action="store_true", help="also render overlay.mp4 (world grid drawn on the video)")
    p.add_argument("--keep-work", action="store_true", help="keep the decoded-frame memmaps in OUTDIR/work")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)

    out = args.out or Path(f"{args.video.stem}_rotations")
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    rects = [tuple(int(v) for v in r.split(",")) for r in args.mask]

    global _F
    log(f"decoding {args.video}")
    _F = decode(args.video, args.width, work, not args.no_hand_mask, rects)
    fps = _F.fps
    i0 = int(round(args.start * fps))
    i1 = len(_F.gray) if args.end is None else min(len(_F.gray), int(round(args.end * fps)) + 1)
    _F = Frames(_F.gray[i0:i1], _F.mask[i0:i1], fps, _F.src_size)
    n, h, w = len(_F.gray), _F.gray.shape[1], _F.gray.shape[2]
    log(f"{n} frames @ {fps:g} fps, working size {w}x{h}; static mask -> {work/'static_mask.png'}")

    auto = args.fov == "auto"
    use_mh = not args.no_manhattan
    fov = 70.0 if auto else float(args.fov)
    fov_curve = None
    with get_context("spawn").Pool(args.workers, _init_worker, (str(work), i0, i1)) as pool:
        segs = pool.map(_segments, range(n), chunksize=32) if use_mh else None
        log(f"pass 1: consecutive frames (fov {fov:g})")
        rv, cost, ov = run_consecutive(pool, n, f_of(fov, h), None)
        if auto and use_mh:
            f_pass = f_of(fov, h)
            guess = fov
            for fovs, search in ((np.arange(50, 111, 4.0), 6.0), (None, 3.0)):
                if fovs is None:
                    fovs = np.arange(max(30, round(guess) - 5), min(110, round(guess) + 5) + 1, 1.0)
                f_g = f_of(guess, h)
                y0, p0, _ = anchored(segs, rv * (f_pass / f_g), f_g, h, w)
                slope = mh.fov_slope(segs, rv, f_pass, h, w / 2, h / 2, y0, p0, fovs, search=search)
                ok = ~np.isnan(slope)
                if ok.sum() < 3 or not (slope[ok].max() > 1 > slope[ok].min()):
                    log("FOV estimate failed (no crossing); keeping", guess)
                    break
                order = np.argsort(slope[ok])
                guess = float(np.interp(1.0, slope[ok][order], fovs[ok][order]))
                fov_curve = np.c_[fovs, slope]
                log(f"FOV estimate {guess:.1f} deg")
            if abs(guess - fov) > 0.5:
                prior = rv * (f_pass / f_of(guess, h))
                fov = guess
                log(f"pass 2: consecutive frames (fov {fov:.1f})")
                rv, cost, ov = run_consecutive(pool, n, f_of(fov, h), prior)
        elif auto:
            log("no --fov given and edge-based estimation disabled; assuming Minecraft default 70")

    f = f_of(fov, h)
    a = np.arange(n - 1)
    R = Rotation.from_rotvec(rv).as_matrix()
    W = np.where(ov > 0.15, 1.0, 0.05)
    fixes = None
    if use_mh:
        log("anchoring to scene edges")
        y0, p0, fixes = anchored(segs, rv, f, h, w)
        log(f"{len(fixes)} absolute fixes")
    else:
        y0, p0 = solve.yaw_pitch_from_C(solve.chain(rv, solve.best_pitch0(rv)))
    log("solving")
    yaw, pitch, resid = solve.average(n, a, a + 1, R, W, np.r_[y0, p0], fixes=fixes)
    if use_mh:
        # yaw is only known modulo 90 (which world axis we face is invisible); centre it on 0
        yaw -= np.radians(90) * np.round(np.median(yaw) / np.radians(90))
    resid = np.degrees(resid)

    t = (np.arange(n) + i0) / fps
    yaw_d, pitch_d = np.degrees(yaw), np.degrees(pitch)
    with open(out / "rotations.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "yaw_deg", "pitch_deg", "yaw_speed_dps", "pitch_speed_dps"])
        ys, ps = np.gradient(yaw_d, t), np.gradient(pitch_d, t)
        for i in range(n):
            wr.writerow([i + i0, f"{t[i]:.4f}", f"{yaw_d[i]:.3f}", f"{pitch_d[i]:.3f}", f"{ys[i]:.2f}", f"{ps[i]:.2f}"])
    fix_resid = None
    if fixes is not None and len(fixes):
        ft = fixes[:, 0].astype(int)
        fix_resid = np.degrees(np.abs(np.angle(np.exp(1j * 4 * (yaw[ft] - fixes[:, 1]))) / 4))
    summary = {
        "video": str(args.video), "frames": n, "fps": fps, "start_frame": i0,
        "vfov_deg": round(fov, 2), "fov_estimated": bool(auto and fov_curve is not None),
        "yaw_reference": ("modulo 90: 0 = facing straight along a world axis (Minecraft yaw mod 90)"
                          if use_mh else "relative to the first frame"),
        "pitch_reference": "absolute, Minecraft convention (+ = down)" if use_mh else "relative (unreliable offset)",
        "edge_fixes": 0 if fixes is None else len(fixes),
        "edge_fix_yaw_residual_deg_median": None if fix_resid is None else round(float(np.median(fix_resid)), 3),
        "consecutive_cost_median": round(float(np.median(cost)), 3),
        "pair_residual_deg_median": round(float(np.median(resid)), 4),
        "pair_residual_deg_p95": round(float(np.percentile(resid, 95)), 4),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(work / "solution.npz", t=t, yaw=yaw_d, pitch=pitch_d, cost=cost, ov=ov, rv=rv, resid=resid,
             fixes=np.zeros((0, 4)) if fixes is None else fixes,
             fov_curve=np.zeros((0, 2)) if fov_curve is None else fov_curve)
    log("wrote", out / "rotations.csv")
    from .plot import plot

    plot(out, t, yaw_d, pitch_d, args.title or args.video.name, fov, use_mh)
    log("wrote", out / "rotations.png", out / "aim_path.png")
    if args.overlay:
        from .overlay import render

        render(args.video, out, step=10.0)
        log("wrote", out / "overlay.mp4")
    if not args.keep_work:
        for name in ("gray.npy", "lowsat.npy", "mask.npy"):
            (work / name).unlink(missing_ok=True)
