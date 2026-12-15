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


def _video_size(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def f_of(fov, h):
    return h / 2 / np.tan(np.radians(fov / 2))


def anchored(segs, rv, f, h, w):
    """Chain + room-aligned offset: initial absolute trajectory, or None if the scene has no usable edges."""
    yr, pr = solve.yaw_pitch_from_C(solve.chain(rv))
    oy, op = mh.offset_path(segs, yr, pr, f, (w - 1) / 2, (h - 1) / 2)
    y0, p0 = yr + oy, pr + op
    fixes = mh.fixes_along(segs, y0, p0, f, (w - 1) / 2, (h - 1) / 2)
    return y0, p0, fixes


def write_csv(out, i0, t, yaw_d, pitch_d, sd=None, fit_cost=None):
    with open(out / "rotations.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "yaw_deg", "pitch_deg", "yaw_speed_dps", "pitch_speed_dps"]
                    + ([] if sd is None else ["yaw_sd_deg", "pitch_sd_deg", "fit_cost"]))
        ys, ps = np.gradient(yaw_d, t), np.gradient(pitch_d, t)
        for i in range(len(t)):
            wr.writerow([i + i0, f"{t[i]:.4f}", f"{yaw_d[i]:.4f}", f"{pitch_d[i]:.4f}", f"{ys[i]:.2f}", f"{ps[i]:.2f}"]
                        + ([] if sd is None else [f"{sd[i, 0]:.4f}", f"{sd[i, 1]:.4f}", f"{fit_cost[i]:.2f}"]))


def refined_summary(refined, yaw_d, pitch_d, sd=None):
    """The summary.json entries that describe a refined solution."""
    from . import lattice, refine

    half = np.degrees(refined["half"])
    half = half[np.isfinite(half).all(1)]
    rsd = 1.4826 * np.median(np.abs(half - np.median(half, 0)), 0) / 2 if len(half) else np.full(2, np.nan)
    p95 = np.percentile(np.abs(half), 95, axis=0) / 2 if len(half) else np.full(2, np.nan)
    tilt = refined["tilt_left"]
    cost = refined["cost"]
    out = {
        "targets": len(refined["targets"]),
        "poor_fit_frames": int(np.sum(cost > 3 * np.nanmedian(cost))),
        "poor_fit_note": "frames whose fit_cost is over 3x the median: usually the middle of a very fast "
                         "flick, where the picture is smeared; their angles are less certain",
        "camera_model": ("turning about its own centre" if refined["pivot_inv_depth"] is None else
                         "Minecraft before 1.14: centre 0.1 blocks behind the pivot"),
        "pivot_inv_depth": refined["pivot_inv_depth"],
        "scene_distance_blocks": (None if not refined["pivot_inv_depth"] else
                                  round(refine.PIVOT_OFFSET / refined["pivot_inv_depth"], 2)),
        "precision_note": "noise of one frame's angle, from fitting two halves of its pixels separately; "
                          "does not include errors shared by all frames (focal length, absolute offset)",
        "yaw_noise_deg": round(float(rsd[0]), 4), "pitch_noise_deg": round(float(rsd[1]), 4),
        "yaw_noise_deg_p95": round(float(p95[0]), 4), "pitch_noise_deg_p95": round(float(p95[1]), 4),
        "leftover_tilt_deg": [round(float(np.degrees(tilt[0])), 3), round(float(np.degrees(tilt[2])), 3)],
    }
    out["mouse_step"] = ms = lattice.describe(yaw_d, pitch_d)
    if ms is None and sd is not None:
        out["mouse_step_limit"] = lim = lattice.detection_limit(yaw_d, pitch_d, sd[:, 0], sd[:, 1])
        if lim is not None:
            log(f"no mouse step found; it is probably below {lim['step_below_deg']:.3f} deg per count "
                f"(Minecraft sensitivity below {lim['sensitivity_below_percent']:.0f} %)")
    if ms is not None:
        log(f"mouse step {ms['step_deg']:.4f} +- {ms['step_uncertainty_deg']:.4f} deg per count (lattice strength "
            f"{ms['strength']:.2f}): Minecraft sensitivity {ms['minecraft_sensitivity_percent']:.1f} +- "
            f"{ms['sensitivity_uncertainty_percent']:.1f} %")
    return out


def save_refined(out, work, refined):
    """targets.pkl, panorama.png and work/refine.npz (what --reuse reads) of a refined solution."""
    import cv2

    from . import targets as tg

    tg.save(out / "targets.pkl", refined["targets_pano"] or refined["pano"], refined["targets"])
    pn = refined["pano"]
    np.savez(work / "refine.npz", B=refined["B"], gain=refined["gain"], half=refined["half"], cost=refined["cost"],
             pano=np.array([pn.yaw0, pn.pit0, pn.res, pn.w, pn.h]), f=refined["f"])
    cv2.imwrite(str(out / "panorama.png"), np.nan_to_num(refined["B"]).clip(0, 255).astype(np.uint8))


def finish(args, out, work, keep_dir):
    """Move what is worth keeping out of a scratch directory and delete the big temporary files."""
    if work != keep_dir:
        import shutil

        for name in ("first_pass.csv", "refine.npz", "static_mask.png", "screen_invalid.npy", "solution.npz"):
            if (work / name).exists():
                shutil.copy(work / name, keep_dir / name)
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
            return
    if not args.keep_work:
        for g in work.glob("gain_*.npy"):
            g.unlink()
        for name in ("gray.npy", "lowsat.npy", "mask.npy", "full_gray.npy", "full_bits.npy", "bg_prior.npy",
                     "model.npz", "model_presence.npz", "model_cross0.npz", "model_cross1.npz", "runs.npy", "layers.pkl"):
            (work / name).unlink(missing_ok=True)


def main_tracked(args, out, work, keep_dir, ref):
    """--reuse RUN --reuse-panorama: no first pass; every frame is fitted to RUN's panorama."""
    import cv2

    from . import refine
    from .plot import plot

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0 = int(round(args.start * fps))
    i1 = total if args.end is None else min(total, int(round(args.end * fps)) + 1)
    log(f"decoding {args.video} at full resolution")
    n, h, w = refine.decode_full(args.video, work, i0, i1, tuple(int(v) for v in args.target_hsv.split(",")),
                                 hue_margin=None if args.no_colour_mask else 12)
    if ref["screen"] is None or ref["screen"].shape != (h, w):
        raise SystemExit("the reused run has no screen mask of this video's size (work/screen_invalid.npy)")
    screen = ref["screen"].copy()
    for x0, y0, x1, y1 in [tuple(int(v) for v in r.split(",")) for r in args.mask]:
        screen[y0:y1, x0:x1] = True
    np.save(work / "screen_invalid.npy", screen)
    refined = refine.run_tracked(work, ref, args.workers, log, targets=not args.no_targets)
    t = (np.arange(n) + i0) / fps
    yaw_d, pitch_d = np.degrees(refined["yaw"]), np.degrees(refined["pitch"])
    write_csv(out, i0, t, yaw_d, pitch_d, refine.frame_sd(refined), refined["cost"])
    summary = {
        "video": str(args.video), "frames": n, "fps": fps, "start_frame": i0, "vfov_deg": round(refined["fov"], 2),
        "fov_estimated": False, "reused_from": ref["dir"], "reused": "settings and panorama",
        "fit_cost_vs_reused_run": round(refined["fit_vs_reference"], 2),
        "yaw_reference": "same as the reused run", "pitch_reference": "same as the reused run", "refined": True,
    }
    summary.update(refined_summary(refined, yaw_d, pitch_d, refine.frame_sd(refined)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    save_refined(out, work, refined)
    log("wrote", out / "rotations.csv")
    plot(out, t, yaw_d, pitch_d, args.title or args.video.name, refined["fov"], True)
    if args.overlay:
        from .overlay import render

        render(args.video, out, step=10.0)
    finish(args, out, work, keep_dir)


def main_mosaic(args, out, work, keep_dir, ref):
    """--first-pass mosaic: the first solution comes from a growing panorama instead of chained
    frame-to-frame steps (refine.bootstrap), then the usual refinement."""
    import cv2

    from . import refine
    from .plot import plot
    from .video import hud_mask

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0 = int(round(args.start * fps))
    i1 = total if args.end is None else min(total, int(round(args.end * fps)) + 1)
    log(f"decoding {args.video} at full resolution")
    n, h, w = refine.decode_full(args.video, work, i0, i1, tuple(int(v) for v in args.target_hsv.split(",")),
                                 hue_margin=None if args.no_colour_mask else 12)
    full = np.load(work / "full_gray.npy", mmap_mode="r")
    small = np.stack([cv2.resize(full[i], (640, int(round(h * 640 / w / 2)) * 2), interpolation=cv2.INTER_AREA)
                      for i in range(0, n, max(1, n // 600))])
    screen = refine.screen_mask(hud_mask(small), w, h)
    for x0, y0, x1, y1 in [tuple(int(v) for v in r.split(",")) for r in args.mask]:
        screen[y0:y1, x0:x1] = True
    np.save(work / "screen_invalid.npy", screen)
    auto = args.fov == "auto"
    fov0 = args.fov_guess if auto else float(args.fov)
    use_mh = not args.no_manhattan
    yaw, pitch = refine.bootstrap(work, fov0, log)
    if auto and np.abs(pitch).max() > np.radians(75):
        log("WARNING: the camera looks almost straight up or down, where fitting the FOV is not reliable. "
            "Give it with --fov, or with --reuse from a run of the same player in another mode.")
    np.savetxt(work / "first_pass.csv", np.c_[np.arange(n) + i0, np.degrees(yaw), np.degrees(pitch)], delimiter=",",
               header="frame,yaw_deg,pitch_deg", comments="", fmt=["%d", "%.4f", "%.4f"])
    pivot = (args.scene_distance or "auto") if args.legacy_camera else None
    if ref is not None and ref["pivot_inv_depth"] and not args.scene_distance:
        pivot = refine.PIVOT_OFFSET / ref["pivot_inv_depth"]
    refined = refine.run(work, yaw, pitch, fov0, args.workers, log, targets=not args.no_targets, axes=use_mh,
                         fov_fixed=None if auto else fov0, pivot=pivot, gain0=None if ref is None else ref["gain"],
                         level_first=True)
    tilt = refined["tilt_left"]
    if use_mh:
        refine.shift_yaw(refined, tilt[1] - np.radians(90) * np.round(np.median(refined["yaw"] + tilt[1]) / np.radians(90)))
    t = (np.arange(n) + i0) / fps
    yaw_d, pitch_d = np.degrees(refined["yaw"]), np.degrees(refined["pitch"])
    write_csv(out, i0, t, yaw_d, pitch_d, refine.frame_sd(refined), refined["cost"])
    summary = {
        "video": str(args.video), "frames": n, "fps": fps, "start_frame": i0, "vfov_deg": round(refined["fov"], 2),
        "fov_estimated": auto, "first_pass": {"method": "growing panorama", "vfov_deg": fov0},
        "yaw_reference": ("modulo 90: 0 = facing straight along a world axis (Minecraft yaw mod 90)"
                          if use_mh else "relative to the first frame"),
        "pitch_reference": "absolute, Minecraft convention (+ = down)" if use_mh else "relative to the first frame",
        "refined": True, "fov_scan": [[float(a), round(float(b), 4)] for a, b in refined["fov_scan"]],
        "reused_from": None if ref is None else ref["dir"], "reused": None if ref is None else "settings",
    }
    summary.update(refined_summary(refined, yaw_d, pitch_d, refine.frame_sd(refined)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    save_refined(out, work, refined)
    log("wrote", out / "rotations.csv")
    plot(out, t, yaw_d, pitch_d, args.title or args.video.name, refined["fov"], use_mh)
    if args.overlay:
        from .overlay import render

        render(args.video, out, step=10.0)
    finish(args, out, work, keep_dir)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--out", type=Path, help="output dir (default: ./<video stem>_rotations)")
    p.add_argument("--fov", default="auto",
                   help="effective vertical FOV in degrees (Minecraft's FOV setting times its FOV effects, "
                        "e.g. x1.2 with Speed II), or 'auto' to fit it")
    p.add_argument("--fov-guess", type=float, default=70.0,
                   help="with --fov auto: where the first pass starts looking (default 70). Set it near the real "
                        "value for very wide views such as Quake Pro, where starting from 70 can fail")
    p.add_argument("--first-pass", choices=("chain", "mosaic"), default="chain",
                   help="how the first rough solution is found. chain: frame-to-frame steps pulled straight by the "
                        "wall edges. mosaic: every frame is fitted to a panorama that grows along the video; use it "
                        "when the player looks straight up or down or turns half round (Bounce 180), and on very "
                        "wide views where chain ends in a yaw range of hundreds of degrees. Give --fov with it "
                        "if the camera passes straight up or down")
    p.add_argument("--no-manhattan", action="store_true",
                   help="scene is not axis-aligned (not Minecraft-like): skip edge-based drift correction; "
                        "yaw/pitch are then relative to the first frame and will drift")
    p.add_argument("--start", type=float, default=0.0, help="ignore video before this time (s)")
    p.add_argument("--end", type=float, default=None, help="ignore video after this time (s)")
    p.add_argument("--width", type=int, default=640, help="working resolution width")
    p.add_argument("--mask", action="append", default=[], metavar="x0,y0,x1,y1",
                   help="extra rectangle to ignore, in source pixels (repeatable)")
    p.add_argument("--no-hand-mask", action="store_true",
                   help="first pass: don't ignore low-saturation pixels (Minecraft hand/sleeve/grey UI) and the "
                        "lower right of the screen, where a first-person hand or item is drawn")
    p.add_argument("--no-colour-mask", action="store_true",
                   help="in a room that is all one colour, things of another colour (another player, the arm) are "
                        "left out of the fit; this keeps them in")
    p.add_argument("--no-refine", action="store_true",
                   help="stop after the first solution (frame-to-frame chain + edge fixes); much less accurate")
    p.add_argument("--no-targets", action="store_true", help="refinement: don't look for target-coloured objects")
    p.add_argument("--legacy-camera", action="store_true",
                   help="Minecraft before 1.14 (e.g. 1.8 PvP clients): the camera sits 0.1 blocks behind the point it "
                        "turns about. Needs the distance of the scene: taken from the targets' size (one-block cubes) "
                        "or from --scene-distance")
    p.add_argument("--scene-distance", type=float, default=None, metavar="BLOCKS",
                   help="with --legacy-camera: typical distance from the player to what is on screen, in blocks")
    p.add_argument("--target-hsv", default="12,35,120,80",
                   help="h0,h1,s_min,v_min (OpenCV HSV) of aim-trainer targets, used by the refinement and vrot-stats")
    p.add_argument("--reuse", type=Path, default=None, metavar="RUNDIR",
                   help="take FOV, vignette map and scene distance from a finished run of the same player and "
                        "settings instead of fitting them again")
    p.add_argument("--reuse-panorama", action="store_true",
                   help="with --reuse: also take that run's panorama and skip the first pass. Only right if the "
                        "camera stands in the same place in the same room; a warning tells if it does not fit")
    p.add_argument("--overlay", action="store_true", help="also render overlay.mp4 (world grid drawn on the video)")
    p.add_argument("--keep-work", action="store_true", help="keep the decoded-frame memmaps in OUTDIR/work")
    p.add_argument("--scratch", type=Path, default=None,
                   help="directory for the big temporary frame files (about 2.5 MB per frame at 720p) instead of "
                        "OUTDIR/work, e.g. /dev/shm when the disk is tight; what is worth keeping is copied back")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)

    out = args.out or Path(f"{args.video.stem}_rotations")
    keep_dir = out / "work"
    keep_dir.mkdir(parents=True, exist_ok=True)
    work = keep_dir
    if args.scratch is not None:
        work = args.scratch / f"vrot_{os.getpid()}"
        work.mkdir(parents=True, exist_ok=True)
    rects = [tuple(int(v) for v in r.split(",")) for r in args.mask]
    ref = None
    if args.reuse is not None:
        from . import refine as _refine

        ref = _refine.load_reference(args.reuse)
        if args.reuse_panorama:
            return main_tracked(args, out, work, keep_dir, ref)
        args.fov = str(ref["fov"])  # known: the first pass and the refinement take it as given
    elif args.reuse_panorama:
        raise SystemExit("--reuse-panorama needs --reuse RUNDIR")
    if args.first_pass == "mosaic":
        return main_mosaic(args, out, work, keep_dir, ref)

    global _F
    log(f"decoding {args.video}")
    cap_size = _video_size(args.video)
    hand = [] if args.no_hand_mask else [(int(0.55 * cap_size[0]), int(0.45 * cap_size[1]), cap_size[0], cap_size[1])]
    _F = decode(args.video, args.width, work, not args.no_hand_mask, rects + hand)
    fps = _F.fps
    i0 = int(round(args.start * fps))
    i1 = len(_F.gray) if args.end is None else min(len(_F.gray), int(round(args.end * fps)) + 1)
    _F = Frames(_F.gray[i0:i1], _F.mask[i0:i1], fps, _F.src_size)
    n, h, w = len(_F.gray), _F.gray.shape[1], _F.gray.shape[2]
    log(f"{n} frames @ {fps:g} fps, working size {w}x{h}; static mask -> {work/'static_mask.png'}")

    auto = args.fov == "auto"
    use_mh = not args.no_manhattan
    fov = args.fov_guess if auto else float(args.fov)
    fov_curve = None
    with get_context("spawn").Pool(args.workers, _init_worker, (str(work), i0, i1)) as pool:
        segs = pool.map(_segments, range(n), chunksize=32) if use_mh else None
        log(f"pass 1: consecutive frames (fov {fov:g})")
        rv, cost, ov = run_consecutive(pool, n, f_of(fov, h), None)
        if auto and use_mh:
            f_pass = f_of(fov, h)
            guess = fov
            for fovs, search in ((np.arange(max(30, fov - 20), min(150, fov + 41) + 1, 4.0), 6.0), (None, 3.0)):
                if fovs is None:
                    fovs = np.arange(max(30, round(guess) - 5), min(150, round(guess) + 5) + 1, 1.0)
                f_g = f_of(guess, h)
                y0, p0, _ = anchored(segs, rv * (f_pass / f_g), f_g, h, w)
                slope = mh.fov_slope(segs, rv, f_pass, h, (w - 1) / 2, (h - 1) / 2, y0, p0, fovs, search=search)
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
    first = {"vfov_deg": round(fov, 2), "pair_residual_deg_median": round(float(np.median(np.degrees(resid))), 4)}
    y1 = yaw - (np.radians(90) * np.round(np.median(yaw) / np.radians(90)) if use_mh else 0)
    np.savetxt(work / "first_pass.csv", np.c_[np.arange(n) + i0, np.degrees(y1), np.degrees(pitch)], delimiter=",",
               header="frame,yaw_deg,pitch_deg", comments="", fmt=["%d", "%.4f", "%.4f"])
    refined = None
    sd = None
    if not args.no_refine:
        from . import refine
        from .video import hud_mask

        log("decoding at full resolution")
        hsv = tuple(int(v) for v in args.target_hsv.split(","))
        _, fh_, fw_ = refine.decode_full(args.video, work, i0, i1, hsv, hue_margin=None if args.no_colour_mask else 12)
        screen = refine.screen_mask(hud_mask(_F.gray), fw_, fh_)
        for x0, y0, x1, y1 in rects:
            screen[y0:y1, x0:x1] = True
        np.save(work / "screen_invalid.npy", screen)
        if not args.keep_work:  # the first pass's frames are no longer needed; free the disk space now
            src_size = _F.src_size
            _F = Frames(_F.gray[:1].copy(), _F.mask[:1].copy(), fps, src_size)
            for name in ("gray.npy", "lowsat.npy", "mask.npy"):
                (work / name).unlink(missing_ok=True)
        try:
            pivot = (args.scene_distance or "auto") if args.legacy_camera else None
            if ref is not None and ref["pivot_inv_depth"] and not args.scene_distance:
                pivot = refine.PIVOT_OFFSET / ref["pivot_inv_depth"]  # the reused run's camera model and distance
            refined = refine.run(work, yaw, pitch, fov, args.workers, log, targets=not args.no_targets, axes=use_mh,
                                 fov_fixed=None if auto else float(args.fov), pivot=pivot,
                                 gain0=None if ref is None else ref["gain"])
        except ValueError as e:  # e.g. a full 360-degree sweep
            log(f"refinement skipped: {e}")
    if refined is not None:
        yaw, pitch, fov = refined["yaw"], refined["pitch"], refined["fov"]
        f = f_of(fov, h)
        tilt = refined["tilt_left"]
        if use_mh:  # the last bit of yaw offset is a plain shift; leftover tilt is only reported
            refine.shift_yaw(refined, tilt[1] - np.radians(90) * np.round(np.median(yaw + tilt[1]) / np.radians(90)))
        yaw = refined["yaw"]
        sd = refine.frame_sd(refined)
        save_refined(out, work, refined)
    elif use_mh:
        # yaw is only known modulo 90 (which world axis we face is invisible); centre it on 0
        yaw -= np.radians(90) * np.round(np.median(yaw) / np.radians(90))
    resid = np.degrees(resid)

    t = (np.arange(n) + i0) / fps
    yaw_d, pitch_d = np.degrees(yaw), np.degrees(pitch)
    write_csv(out, i0, t, yaw_d, pitch_d, sd, None if refined is None else refined["cost"])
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
        "refined": refined is not None,
    }
    if refined is not None:
        summary.update({"first_pass": first,
                        "fov_scan": [[float(a), round(float(b), 4)] for a, b in refined["fov_scan"]],
                        "reused_from": None if ref is None else ref["dir"],
                        "reused": None if ref is None else "settings"})
        summary.update(refined_summary(refined, yaw_d, pitch_d, refine.frame_sd(refined)))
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
    finish(args, out, work, keep_dir)
