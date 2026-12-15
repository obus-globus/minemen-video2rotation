"""Annotated video: flick vectors drawn into the footage plus scrolling speed/acceleration graphs.

Needs a finished vrot run; vectors also need shots.csv from vrot-stats.
- previous flick (grey): previous target -> current target's start point
- current flick (yellow): crosshair position at shot start -> current target
- next flick (cyan, thin): current target -> next target
- velocity (white arrow at the crosshair, 0.1 s of motion) and a fading 0.3 s trail
- target outline (green): the real silhouette when the run has targets.pkl, else a circle
Graphs below the frame: angular speed and acceleration (deg/s, deg/s^2) over a sliding window.
Text at the top: time, yaw, pitch and speed; below it the fitted FOV, the Minecraft sensitivity if the
run found the mouse step, and how many mouse counts the camera moved in this frame.
Optional: --overshoot, --target-labels, --grid (a world-fixed yaw/pitch grid), or --all for all three.

usage: vrot-annotate VIDEO OUTDIR [--all] [--overshoot] [--target-labels] [--grid [DEG]]
                     [--no-vectors] [--no-graphs] [--window 3]
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

from .solve import cam2world
from .stats import local_xy

GREY, YELLOW, CYAN, WHITE, GREEN = (170, 170, 170), (60, 210, 255), (255, 220, 80), (255, 255, 255), (90, 230, 90)
RED, SOFTRED = (40, 40, 255), (90, 120, 255)
GRID = (150, 175, 150)  # muted, so the grid stays in the background
BLUE, ORANGE = (214, 120, 42), (52, 104, 235)  # plot colours (BGR) matching the static graphs


def world_dir(yaw_deg, pitch_deg):
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.array([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)])


PIVOT = 0.0  # camera-behind-pivot offset / scene distance (summary.json "pivot_inv_depth"); 0 = none


def project(C, d, f, cx, cy):
    r = C.T @ d
    if r[2] <= 0.05:
        return None
    z = r[2] + PIVOT  # the camera centre sits behind the pivot the directions are measured from
    return np.array([f * r[0] / z + cx, f * r[1] / z + cy])


def clip_line(img, a, b, color, thick, arrow=False):
    if a is None or b is None:
        return
    ok, p, q = cv2.clipLine((0, 0, img.shape[1], img.shape[0]), tuple(int(v) for v in a), tuple(int(v) for v in b))
    if not ok:
        return
    if arrow and np.hypot(*(np.subtract(q, p))) > 12:
        cv2.arrowedLine(img, p, q, color, thick, cv2.LINE_AA, tipLength=min(0.3, 14 / np.hypot(*(np.subtract(q, p)))))
    else:
        cv2.line(img, p, q, color, thick, cv2.LINE_AA)


def offset_dir(d, x_deg, y_deg):
    """World direction at a (right, down) offset in degrees from direction d (inverse of stats.local_xy)."""
    yaw = np.degrees(np.arctan2(d[0], d[2]))
    pit = np.degrees(np.arcsin(np.clip(d[1], -1, 1)))
    return world_dir(yaw + x_deg / np.cos(np.radians(pit)), pit + y_deg)


def overshoot_so_far(xh, start, now, tdir, r_deg):
    """Same definition as vrot-stats: after first reaching the target, how far past its centre the
    crosshair went along the flick direction. Returns (depth_deg, axis_u, point_xy) or None."""
    xy = local_xy(xh[start:now + 1], tdir)
    d0 = np.hypot(*xy[0])
    on = np.hypot(xy[:, 0], xy[:, 1]) <= r_deg
    if d0 < 1e-6 or not on.any():
        return None
    u = xy[0] / d0  # from target towards where the flick started
    reached = int(np.argmax(on))
    proj = xy[reached:] @ u
    m = int(np.argmin(proj))
    if proj[m] >= 0:
        return None
    return -proj[m], u, xy[reached + m]


def draw_overshoot(img, C_now, xh, start, now, tdir, r_deg, f, cx, cy, fade=1.0):
    res = overshoot_so_far(xh, start, now, tdir, r_deg)
    centre = project(C_now, tdir, f, cx, cy)
    if centre is None:
        return
    if res is None:
        return
    depth, u, pt = res
    col = tuple(int(c * fade) for c in (RED if depth > r_deg else SOFTRED))
    axis_end = project(C_now, offset_dir(tdir, *(-u * max(depth, r_deg) * 1.15)), f, cx, cy)
    clip_line(img, centre, axis_end, tuple(int(c * fade * 0.6) for c in WHITE), 1)
    clip_line(img, centre, project(C_now, offset_dir(tdir, *(-u * depth)), f, cx, cy), col, 4)
    p = project(C_now, offset_dir(tdir, *pt), f, cx, cy)
    if p is not None:
        cv2.drawMarker(img, tuple(int(v) for v in p), col, cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
        txt = f"overshoot {depth:.1f} deg" + (" (past edge)" if depth > r_deg else "")
        org = (int(p[0]) + 10, int(p[1]) + 22)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)


def draw_target(img, C_now, outline, centre, radius, f, cx, cy):
    """Target marker: its silhouette outline when known, else a circle of equal area."""
    if outline is not None:
        r = outline @ C_now  # world -> camera
        if (r[:, 2] > 0.05).all():
            z = r[:, 2] + PIVOT
            pts = np.stack([f * r[:, 0] / z + cx, f * r[:, 1] / z + cy], 1)
            cv2.polylines(img, [np.round(pts).astype(np.int32)], True, GREEN, 2, cv2.LINE_AA)
            return
    cv2.circle(img, tuple(int(v) for v in centre), int(f * np.tan(radius)), GREEN, 2, cv2.LINE_AA)


def label(img, text_lines, anchor, col, fade=1.0):
    """Outlined multi-line text to the right of anchor (pixel position of a target)."""
    if anchor is None:
        return
    x, y = int(anchor[0]) + 6, int(anchor[1]) - 8
    c = tuple(int(v * fade) for v in col)
    for j, txt in enumerate(text_lines):
        org = (x, y + 20 * j)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)


def target_text(n, start, now, click, reach_ms, fps):
    """'#n' plus time to reach the target and time to the click; live until they happen."""
    el = (now - start) / fps * 1000
    lines = [f"#{n}"]
    if reach_ms is not None and el >= reach_ms:
        lines.append(f"reach {reach_ms:.0f} ms")
    else:
        lines.append(f"{el:.0f} ms")
    if now >= click:
        lines.append(f"click {(click - start) / fps * 1000:.0f} ms")
    return lines


def kinematics(t, yaw, pitch, fps):
    win = max(5, int(round(fps * 0.1)) | 1)  # ~100 ms Savitzky-Golay window
    dt = 1 / fps
    vy = savgol_filter(yaw, win, 2, deriv=1, delta=dt)
    vp = savgol_filter(pitch, win, 2, deriv=1, delta=dt)
    ay = savgol_filter(yaw, win, 2, deriv=2, delta=dt)
    ap = savgol_filter(pitch, win, 2, deriv=2, delta=dt)
    speed = np.hypot(vy, vp)
    # tangential acceleration: + speeding up, - braking
    acc = (vy * ay + vp * ap) / np.maximum(speed, 1e-6)
    return vy, vp, speed, acc


def draw_graph(panel, x0, y0, w, h, t, series, now, window, color, label, unit, symmetric):
    cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (40, 40, 40), 1)
    sel = (t >= now - window) & (t <= now + 0.0001)
    vals = series[sel]
    tt = t[sel]
    full = series[np.isfinite(series)]
    hi = np.percentile(np.abs(full), 99.5) if symmetric else np.percentile(full, 99.5)
    hi = max(hi, 1e-6)
    lo = -hi if symmetric else 0.0
    if symmetric:
        yz = int(y0 + h * (hi - 0) / (hi - lo))
        cv2.line(panel, (x0, yz), (x0 + w, yz), (60, 60, 60), 1)
    if len(vals) > 1:
        xs = x0 + (tt - (now - window)) / window * w
        ys = y0 + h * (hi - np.clip(vals, lo, hi)) / (hi - lo)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv2.polylines(panel, [pts], False, color, 2, cv2.LINE_AA)
        cur = vals[-1]
        cv2.circle(panel, tuple(pts[-1]), 4, color, -1, cv2.LINE_AA)
    else:
        cur = np.nan
    cv2.putText(panel, f"{label}: {cur:,.0f} {unit}", (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1,
                cv2.LINE_AA)
    cv2.putText(panel, f"{hi:,.0f}", (x0 + w - 70, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--no-vectors", action="store_true")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--window", type=float, default=3.0, help="seconds of history in the graphs")
    p.add_argument("--overshoot", action="store_true",
                   help="draw how far the crosshair went past the target centre (red; brighter once past the edge)")
    p.add_argument("--target-labels", action="store_true",
                   help="label targets with their number and the time to reach / click them")
    p.add_argument("--grid", type=float, nargs="?", const=10.0, default=None, metavar="DEG",
                   help="also draw a world-fixed yaw/pitch grid (spacing in degrees, default 10): it should "
                        "stick to the walls")
    p.add_argument("--all", action="store_true", help="everything: same as --overshoot --target-labels --grid")
    p.add_argument("--name", default="annotated.mp4")
    args = p.parse_args(argv)
    if args.all:
        args.overshoot = args.target_labels = True
        args.grid = args.grid or 10.0

    summ = json.loads((args.out / "summary.json").read_text())
    global PIVOT
    PIVOT = summ.get("pivot_inv_depth") or 0.0
    rows = np.genfromtxt(args.out / "rotations.csv", delimiter=",", names=True)
    fps = summ["fps"]
    t, yaw, pitch = rows["time_s"], rows["yaw_deg"], rows["pitch_deg"]
    n = len(t)
    C = cam2world(np.radians(yaw), np.radians(pitch))
    vy, vp, speed, acc = kinematics(t, yaw, pitch, fps)

    shots = []
    if not args.no_vectors:
        sp = args.out / "shots.csv"
        if not sp.exists():
            raise SystemExit("no shots.csv: run vrot-stats first, or pass --no-vectors")
        shots = list(csv.DictReader(sp.open()))
    s_start = np.array([int(s["start_frame"]) for s in shots])
    s_click = np.array([int(s["click_frame"]) for s in shots])
    s_dir = [world_dir(float(s["target_yaw_deg"]), float(s["target_pitch_deg"])) for s in shots]
    s_rad = [np.radians(float(s["target_radius_deg"])) for s in shots]
    s_reach = [None if s["time_to_target_ms"] in ("", "None") else float(s["time_to_target_ms"]) for s in shots]
    # how far the target reaches along the flick: the disc radius, or the real silhouette's extent
    s_ext = [float(s.get("target_extent_deg") or s["target_radius_deg"]) for s in shots]
    s_outline = [None] * len(shots)
    if shots and (args.out / "targets.pkl").exists():
        from . import targets as tgs

        pano, tlist = tgs.load(args.out / "targets.pkl")
        by_id = {tg.id: tg for tg in tlist}
        s_outline = [by_id[int(s["target"])].outline_dirs(pano) if int(s["target"]) in by_id else None for s in shots]

    cap = cv2.VideoCapture(str(args.video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f = H / 2 / np.tan(np.radians(summ["vfov_deg"] / 2))
    cx, cy = (W - 1) / 2, (H - 1) / 2
    ph = 0 if args.no_graphs else 260
    tmp = args.out / "annotated_tmp.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H + ph))
    trail = int(0.3 * fps)
    hold = int(0.3 * fps)
    legend = []
    if shots:
        legend = [("previous flick", GREY), ("current flick", YELLOW), ("target", GREEN), ("next flick", CYAN),
                  ("velocity x0.1s + 0.3s trail", WHITE)] + ([("overshoot", SOFTRED)] if args.overshoot else [])
    xh = C[:, :, 2]
    # second text line: what the run found out about the setup, and the mouse counts moved in this frame
    ms = summ.get("mouse_step")
    if ms and "sensitivity_uncertainty_percent" not in ms:  # a run from before the uncertainty was stored
        from . import lattice

        ms = lattice.describe(yaw, pitch) or ms
    step = ms["step_deg"] if ms else None
    setup = f"FOV {summ['vfov_deg']:.1f}"
    if step:
        pm = f" +/- {ms['sensitivity_uncertainty_percent']:.1f}" if "sensitivity_uncertainty_percent" in ms else ""
        setup += f"   sensitivity {ms['minecraft_sensitivity_percent']:.1f}{pm} % ({step:.4f} deg/count)"
        dx = np.r_[0, np.round(np.diff(yaw) / step)].astype(int)
        dy = np.r_[0, np.round(np.diff(pitch) / step)].astype(int)
    else:
        lim = summ.get("mouse_step_limit")
        if lim is None and "yaw_sd_deg" in rows.dtype.names:  # a run from before the limit was stored
            from . import lattice

            lim = lattice.detection_limit(yaw, pitch, rows["yaw_sd_deg"], rows["pitch_sd_deg"])
        setup += ("   sensitivity: mouse step not found" if lim is None else
                  f"   sensitivity below {lim['sensitivity_below_percent']:.0f} % (mouse step < {lim['step_below_deg']:.3f} deg)")
    if args.grid:
        from .overlay import draw_grid, grid_lines

        grid_dirs, grid_yaws = grid_lines(yaw, args.grid)
        legend.append((f"{args.grid:g} deg world grid", GRID))
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            break
        if args.grid:  # first, so everything else is drawn over it
            draw_grid(img, C[i], grid_dirs, grid_yaws, f, PIVOT, color=GRID, font=0.45)
        if shots:
            k = int(np.searchsorted(s_click, i))  # current shot: first one whose click is at/after now
            if k < len(shots) and s_start[k] <= i:
                cur_t = project(C[i], s_dir[k], f, cx, cy)
                start = project(C[i], C[s_start[k]][:, 2], f, cx, cy)
                if k > 0:
                    prev_start = project(C[i], C[s_start[k - 1]][:, 2], f, cx, cy)
                    clip_line(img, prev_start, project(C[i], s_dir[k - 1], f, cx, cy), GREY, 2, arrow=True)
                clip_line(img, start, cur_t, YELLOW, 3, arrow=True)
                if k + 1 < len(shots):
                    clip_line(img, cur_t, project(C[i], s_dir[k + 1], f, cx, cy), CYAN, 2, arrow=True)
                if cur_t is not None:
                    draw_target(img, C[i], s_outline[k], cur_t, s_rad[k], f, cx, cy)
                if args.overshoot:
                    draw_overshoot(img, C[i], xh, s_start[k], i, s_dir[k], s_ext[k], f, cx, cy)
                if args.target_labels and cur_t is not None:
                    edge = cur_t + np.array([f * np.tan(s_rad[k]), 0])
                    label(img, target_text(k + 1, s_start[k], i, s_click[k], s_reach[k], fps), edge, YELLOW)
            # previous target: final numbers, fading out after its click
            if args.target_labels and 0 < k <= len(shots) and i - s_click[k - 1] <= 2 * hold:
                pt = project(C[i], s_dir[k - 1], f, cx, cy)
                if pt is not None:
                    edge = pt + np.array([f * np.tan(s_rad[k - 1]), 0])
                    label(img, target_text(k, s_start[k - 1], s_click[k - 1], s_click[k - 1], s_reach[k - 1], fps),
                          edge, WHITE, fade=1 - (i - s_click[k - 1]) / (2 * hold + 1))
            # keep the previous shot's overshoot on screen briefly after its click
            if args.overshoot and 0 < k <= len(shots) and i - s_click[k - 1] <= hold:
                draw_overshoot(img, C[i], xh, s_start[k - 1], s_click[k - 1], s_dir[k - 1],
                               s_ext[k - 1], f, cx, cy, fade=1 - (i - s_click[k - 1]) / (hold + 1))
            # trail of the crosshair, in current view
            pts = [project(C[i], C[j][:, 2], f, cx, cy) for j in range(max(0, i - trail), i + 1)]
            for a, b, j in zip(pts[:-1], pts[1:], range(len(pts))):
                if a is not None and b is not None:
                    alpha = (j + 1) / len(pts)
                    clip_line(img, a, b, tuple(int(c * alpha) for c in WHITE), 2)
        # velocity arrow: where the crosshair moves in the next 0.1 s at the current velocity
        vx_px = f * np.tan(np.radians(vy[i] * np.cos(np.radians(pitch[i])) * 0.1))
        vy_px = f * np.tan(np.radians(vp[i] * 0.1))
        clip_line(img, (cx, cy), (cx + vx_px, cy + vy_px), WHITE, 2, arrow=True)
        if ph:
            panel = np.full((ph, W, 3), 18, np.uint8)
            gw = (W - 30) // 2
            draw_graph(panel, 10, 10, gw, ph - 40, t, speed, t[i], args.window, BLUE, "speed", "deg/s", False)
            draw_graph(panel, 20 + gw, 10, gw, ph - 40, t, acc, t[i], args.window, ORANGE, "accel", "deg/s^2", True)
            x = 10
            for txt, col in legend:
                cv2.line(panel, (x, ph - 14), (x + 22, ph - 14), col, 3, cv2.LINE_AA)
                cv2.putText(panel, txt, (x + 28, ph - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
                x += 40 + 10 * len(txt)
            img = np.vstack([img, panel])
        for txt, y in ((f"t {t[i]:6.2f}s  yaw {yaw[i]:+6.1f}  pitch {pitch[i]:+6.1f}  speed {speed[i]:4.0f} deg/s", 28),
                       (setup + (f"   mouse {dx[i]:+d} / {dy[i]:+d} counts" if step else ""), 54)):
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            x0 = W // 2 - tw // 2
            band = img[y - th - 5:y + 7, x0 - 8:x0 + tw + 8]
            band[:] = (band * 0.45).astype(np.uint8)  # dark backing so the text reads on any scene
            cv2.putText(img, txt, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    out = args.out / args.name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-crf", "27", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    tmp.unlink()
    print(out)


if __name__ == "__main__":
    main()
