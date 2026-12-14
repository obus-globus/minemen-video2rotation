"""Aim statistics from a solved vrot run: targets, hits, clicks and per-shot metrics.

Targets are coloured blobs that are static in the world (Minecraft aim-trainer cubes). Using the solved
camera rotation, each detection becomes a world direction, so detections of the same target link up
even across occlusion, and a target that vanishes while in view under the crosshair counts as hit.

Clicks come from a keystroke-overlay mouse box when there is one (--lmb-box); otherwise the hit
registration time is used as the click time (it lags the real click by the server round trip).

usage: vrot-stats VIDEO OUTDIR [--lmb-box x0,y0,x1,y1] [--target-hsv h0,h1,s0,v0]
"""

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .solve import cam2world
from .video import hud_mask


def _gray_frames(video, width):
    cap = cv2.VideoCapture(str(video))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            return np.array(out)
        h = int(round(fr.shape[0] * width / fr.shape[1]))
        out.append(cv2.cvtColor(cv2.resize(fr, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))


REVIVE = 20  # frames a vanished target can still be re-detected as the same target


@dataclass
class Target:
    id: int
    dirs: list = field(default_factory=list)  # unit world vectors of detections
    radii: list = field(default_factory=list)  # angular radius (rad) per detection
    frames: list = field(default_factory=list)
    unseen_in_view: int = 0
    end: int | None = None  # first frame it is known to be gone
    hit: bool = False

    @property
    def dir(self):
        d = np.median(np.array(self.dirs), 0)
        return d / np.linalg.norm(d)

    @property
    def radius(self):
        return float(np.median(self.radii))


def detect(frame, static, hsv_range, f, cx, cy):
    """Target blobs: (centroid_x, centroid_y, angular_radius) in full-resolution pixels."""
    h0, h1, s0, v0 = hsv_range
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] >= s0) & (hsv[..., 2] >= v0)).astype(np.uint8)
    m[static] = 0
    # close first: the crosshair's thin lines would otherwise split a target into pieces
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 80 or not (0.3 < w / h < 3.5) or a < 0.35 * w * h:
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue  # cut by the frame edge: centroid would be biased
        out.append((cen[i][0], cen[i][1], np.sqrt(a / np.pi) / f))
    return out


def track_targets(video, C, f, static, hsv_range, hand_zone):
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cx, cy = W / 2, H / 2
    targets: list[Target] = []
    t = 0
    while t < len(C):
        ok, fr = cap.read()
        if not ok:
            break
        dets = detect(fr, static, hsv_range, f, cx, cy)
        # recently "gone" targets stay matchable: a missed detection (blur, occlusion) is not a hit
        alive = [tg for tg in targets if tg.end is None or t - tg.end < REVIVE]
        used = set()
        for x, y, r in dets:
            d = C[t] @ np.array([(x - cx) / f, (y - cy) / f, 1.0])
            d /= np.linalg.norm(d)
            best, bd = None, None
            for tg in alive:
                if id(tg) in used:
                    continue
                ang = np.arccos(np.clip(d @ tg.dir, -1, 1))
                if ang < max(np.radians(2.5), tg.radius) and (bd is None or ang < bd):
                    best, bd = tg, ang
            if best is None:
                best = Target(len(targets))
                targets.append(best)
            used.add(id(best))
            best.dirs.append(d); best.radii.append(r); best.frames.append(t)
            best.unseen_in_view = 0
            best.end = None
        # alive targets not detected although their position is clearly visible -> gone
        for tg in alive:
            if id(tg) in used or tg.end is not None:
                continue
            p = C[t].T @ tg.dir
            if p[2] <= 0:
                continue
            u, v = f * p[0] / p[2] + cx, f * p[1] / p[2] + cy
            m = 30
            inside = m < u < W - m and m < v < H - m and not static[int(v), int(u)] and not hand_zone[int(v), int(u)]
            if inside:
                tg.unseen_in_view += 1
                if tg.unseen_in_view >= 4:
                    tg.end = tg.frames[-1] + 1
        t += 1
    for tg in targets:
        if tg.end is None:
            tg.end = tg.frames[-1] + 1
    return [tg for tg in targets if len(tg.frames) >= 3]


def lmb_onsets(video, box, n):
    x0, y0, x1, y1 = box
    cap = cv2.VideoCapture(str(video))
    vals = []
    for _ in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        vals.append(cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean())
    v = np.array(vals)
    lo, hi = np.percentile(v, 5), np.percentile(v, 95)
    thr = lo + 0.6 * (hi - lo)
    # onset = jump to (near) full brightness; the indicator then fades out over several frames
    return np.nonzero((v[1:] >= thr) & (v[1:] - v[:-1] > 0.3 * (hi - lo)))[0] + 1


def local_xy(c, d):
    """Crosshair direction c relative to target direction d, as (right, down) offsets in degrees."""
    yaw_c, pit_c = np.arctan2(c[..., 0], c[..., 2]), np.arcsin(np.clip(c[..., 1], -1, 1))
    yaw_d, pit_d = np.arctan2(d[0], d[2]), np.arcsin(np.clip(d[1], -1, 1))
    dy = np.angle(np.exp(1j * (yaw_c - yaw_d)))
    return np.degrees(np.stack([dy * np.cos(pit_d), pit_c - pit_d], -1))


def shot_metrics(t_start, t_click, tg, xh, fps):
    """xh: (n, 3) crosshair world directions."""
    seg = np.arange(t_start, t_click + 1)
    xy = local_xy(xh[seg], tg.dir)
    dist = np.hypot(xy[:, 0], xy[:, 1])
    r = np.degrees(tg.radius)
    on = dist <= r
    first_on = int(np.argmax(on)) if on.any() else None
    # dwell = length of the on-target run that ends at the click
    dwell = 0
    for k in range(len(on) - 1, -1, -1):
        if not on[k]:
            break
        dwell += 1
    entries = int(np.sum(on[1:] & ~on[:-1]) + on[0])
    start_vec = xy[0]
    d0 = float(np.hypot(*start_vec))
    overshoot = 0.0
    if d0 > 1e-6:
        u = start_vec / d0  # from target towards the start point
        proj = xy @ u  # > 0: still on the start side; < 0: past the centre
        reached = first_on if first_on is not None else len(xy) - 1
        overshoot = float(max(0.0, -proj[reached:].min()))
    steps = np.hypot(*np.diff(xy, axis=0).T)
    path = float(steps.sum())
    speed = steps * fps
    return {
        "flick_distance_deg": round(d0, 2),
        "time_to_target_ms": None if first_on is None else round(first_on / fps * 1000, 1),
        "dwell_before_click_ms": round(dwell / fps * 1000, 1),
        "time_on_target_ms": round(on.sum() / fps * 1000, 1),
        "settle_ms": None if first_on is None else round((len(seg) - 1 - first_on) / fps * 1000, 1),
        "overshoot_past_center_deg": round(overshoot, 2),
        "overshoot_past_edge_deg": round(max(0.0, overshoot - r), 2),
        "target_entries": entries,
        "click_error_deg": round(float(dist[-1]), 2),
        "click_error_rel": round(float(dist[-1] / r), 2),
        "on_target_at_click": bool(on[-1]),
        "path_efficiency": round(d0 / path, 3) if path > 0 else None,
        "peak_speed_dps": round(float(speed.max()), 0) if len(speed) else 0.0,
        "target_radius_deg": round(r, 2),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path, help="vrot output dir of a finished run")
    p.add_argument("--lmb-box", help="x0,y0,x1,y1 of a keystroke-overlay left-mouse indicator (source pixels)")
    p.add_argument("--target-hsv", default="12,35,120,80", help="h0,h1,s_min,v_min (OpenCV HSV) of targets")
    p.add_argument("--latency-ms", type=float, default=0,
                   help="without --lmb-box: click -> visible hit delay to subtract (e.g. your ping); "
                        "can't be estimated from video because the crosshair usually stays on target after clicking")
    p.add_argument("--hit-window-ms", type=float, default=250, help="max click -> hit-registration delay")
    args = p.parse_args(argv)

    summ = json.loads((args.out / "summary.json").read_text())
    rows = np.genfromtxt(args.out / "rotations.csv", delimiter=",", names=True)
    frames = rows["frame"].astype(int)
    if frames[0] != 0:
        raise SystemExit("stats needs a run that starts at frame 0 (no --start)")
    fps = summ["fps"]
    C = cam2world(np.radians(rows["yaw_deg"]), np.radians(rows["pitch_deg"]))
    xh = C[:, :, 2]
    cap = cv2.VideoCapture(str(args.video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f = H / 2 / np.tan(np.radians(summ["vfov_deg"] / 2))
    mask_png = args.out / "work" / "hud_mask.png"
    if not mask_png.exists():
        mask_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(mask_png), hud_mask(_gray_frames(args.video, 640)).astype(np.uint8) * 255)
    static = cv2.resize(cv2.imread(str(mask_png), 0), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    static = cv2.dilate(static.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hand = np.zeros((H, W), bool)
    hand[int(0.45 * H):, int(0.55 * W):] = True  # where the held item / arm lives
    hsv = tuple(int(v) for v in args.target_hsv.split(","))

    targets = track_targets(args.video, C, f, static, hsv, hand)

    # hits: target vanished while the crosshair was on/near it
    hits = []
    for tg in targets:
        t_last = tg.frames[-1]
        dist = np.arccos(np.clip(xh[t_last] @ tg.dir, -1, 1))
        if tg.end < len(C) - 2 and dist < 1.5 * tg.radius:
            tg.hit = True
            hits.append((tg.end, tg))
    hits.sort(key=lambda x: x[0])

    clicks = lmb_onsets(args.video, [int(v) for v in args.lmb_box.split(",")], len(C)) if args.lmb_box else None
    win = int(round(args.hit_window_ms / 1000 * fps))
    lag = int(round(args.latency_ms / 1000 * fps))
    shots = []
    used_clicks = set()
    latencies = []
    for k, (t_hit, tg) in enumerate(hits):
        t_click = max(0, t_hit - lag)
        if clicks is not None:
            t_click = t_hit
            cand = clicks[(clicks <= t_hit) & (clicks >= t_hit - win)]
            cand = [c for c in cand if c not in used_clicks]
            if cand:
                t_click = int(cand[-1])
                used_clicks.add(t_click)
                latencies.append((t_hit - t_click) / fps * 1000)
        if clicks is not None and t_click == t_hit:
            continue  # no click explains this disappearance: not a hit (tracking glitch)
        prev_click = shots[-1]["click_frame"] if shots else None
        t_start = max(prev_click if prev_click is not None else tg.frames[0], tg.frames[0] - int(0.5 * fps))
        if t_click - t_start < 2:
            continue
        m = shot_metrics(t_start, t_click, tg, xh, fps)
        shots.append({"shot": len(shots) + 1, "target": tg.id, "start_frame": t_start, "click_frame": t_click,
                      "hit_frame": t_hit, "time_s": round(t_click / fps, 3),
                      "interval_ms": round((t_click - t_start) / fps * 1000, 1),
                      "target_yaw_deg": round(float(np.degrees(np.arctan2(tg.dir[0], tg.dir[2]))), 3),
                      "target_pitch_deg": round(float(np.degrees(np.arcsin(tg.dir[1]))), 3), **m})

    with open(args.out / "shots.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(shots[0].keys()))
        wr.writeheader()
        wr.writerows(shots)

    def med(key):
        v = [s[key] for s in shots if s[key] is not None]
        return None if not v else round(float(np.median(v)), 2)

    def mean(key):
        v = [s[key] for s in shots if s[key] is not None]
        return None if not v else round(float(np.mean(v)), 2)

    stats = {
        "click_source": "keystroke overlay" if clicks is not None else (
            f"hit registration minus --latency-ms {args.latency_ms:g}" if lag else "hit registration (lags the click by ping)"),
        "hits": len(shots),
        "targets_tracked": len(targets),
        "clicks": None if clicks is None else int(len(clicks)),
        "missed_clicks": None if clicks is None else int(len(clicks) - len(used_clicks)),
        "click_to_hit_latency_ms_median": (round(float(np.median(latencies)), 1) if latencies
                                           else round(lag / fps * 1000, 1)),
        "median": {k: med(k) for k in ("interval_ms", "flick_distance_deg", "time_to_target_ms", "settle_ms",
                                       "dwell_before_click_ms", "time_on_target_ms", "overshoot_past_center_deg",
                                       "overshoot_past_edge_deg", "click_error_deg", "click_error_rel",
                                       "path_efficiency", "peak_speed_dps", "target_radius_deg")},
        "mean": {k: mean(k) for k in ("target_entries", "click_error_deg")},
        "share_on_target_at_click": round(float(np.mean([s["on_target_at_click"] for s in shots])), 3),
        "share_overshot_edge": round(float(np.mean([s["overshoot_past_edge_deg"] > 0 for s in shots])), 3),
    }
    if clicks is not None and len(shots) > 1:
        dur = (shots[-1]["click_frame"] - shots[0]["start_frame"]) / fps
        stats["accuracy"] = round(len(used_clicks) / max(1, len([c for c in clicks if shots[0]["start_frame"] <= c <= shots[-1]["click_frame"]])), 3)
        stats["hits_per_second"] = round(len(shots) / dur, 2)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))
    from .plot import plot_stats

    plot_stats(args.out, shots, stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
