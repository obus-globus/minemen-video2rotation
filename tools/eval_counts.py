"""Compare a vrot run with a real Minecraft recording whose camera was driven by logged mouse counts.

The recording comes from a Minecraft 1.8.9 client where a script moved the mouse by exact relative
counts (tools/mc_drive.py); with sensitivity 50 % one count is 0.15 degrees and the camera starts at
yaw 0 / pitch 0, so the true angles are known for every moment the camera holds still.

usage: uv run python tools/eval_counts.py RUNDIR LOG.json [--fov TRUE_FOV] [--plot out.png]
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("log", type=Path)
    ap.add_argument("--fov", type=float, help="true vertical FOV, for the report")
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--first", action="store_true", help="evaluate the first-pass solution (work/first_pass.csv) instead")
    args = ap.parse_args()
    rows = np.genfromtxt(args.run / ("work/first_pass.csv" if args.first else "rotations.csv"), delimiter=",", names=True)
    summ = json.loads((args.run / "summary.json").read_text())
    z = json.loads(args.log.read_text())
    q = z["step_deg"]
    log = np.array(z["log"])
    holds = np.array(z["holds"])
    fps = summ["fps"]
    n = len(rows)
    yaw, pit = rows["yaw_deg"], rows["pitch_deg"]
    tl = log[:, 0] - log[0, 0]

    def truth(t):  # counts are a step function of time
        i = np.clip(np.searchsorted(tl, t, side="right") - 1, 0, len(tl) - 1)
        return log[i, 1] * q, log[i, 2] * q

    # time offset between the video and the log: best match of the yaw curves
    tf = np.arange(n) / fps
    best = None
    for off in np.arange(-6, 3, 0.004):
        ty, _ = truth(tf + off)
        e = yaw - ty
        c = np.median(np.abs(e - np.median(e)))
        if best is None or c < best[0]:
            best = (c, off)
    off = best[1]
    ty, tp = truth(tf + off)
    k90 = np.round(np.median(yaw - ty) / 90) * 90
    print(f"frames {n}, time offset {off:+.3f} s, yaw modulo-90 shift {k90:+.0f}")
    if args.fov:
        print(f"FOV true {args.fov:.3f}, estimated {summ['vfov_deg']:.3f} (error {summ['vfov_deg'] - args.fov:+.3f})")
    # holds: frames well inside each hold
    H = []
    for t0, t1, cx, cy in holds:
        a, b = (t0 - log[0, 0] - off + 0.10) * fps, (t1 - log[0, 0] - off - 0.05) * fps
        fr = np.arange(int(np.ceil(a)), int(np.floor(b)) + 1)
        fr = fr[(fr >= 0) & (fr < n)]
        if len(fr) >= 5:
            H.append((cx * q, cy * q, np.median(yaw[fr]) - k90, np.median(pit[fr]), yaw[fr].std(), pit[fr].std(), len(fr)))
    H = np.array(H)
    print(f"{len(H)} holds with >= 5 frames")
    ey, ep = H[:, 2] - H[:, 0], H[:, 3] - H[:, 1]
    for name, e in (("yaw", ey), ("pitch", ep)):
        print(f"{name:5s} error at holds: mean {e.mean():+.4f}  sd {e.std():.4f}  median |e| {np.median(np.abs(e)):.4f}  "
              f"max |e| {np.abs(e).max():.4f} deg")
    sy, oy = np.polyfit(H[:, 0], H[:, 2], 1)
    sp, op = np.polyfit(H[:, 1], H[:, 3], 1)
    ry, rp = H[:, 2] - (sy * H[:, 0] + oy), H[:, 3] - (sp * H[:, 1] + op)
    print(f"scale (estimated / true): yaw {sy:.5f}, pitch {sp:.5f}; offsets yaw {oy:+.4f}, pitch {op:+.4f} deg")
    print(f"after removing scale and offset: yaw sd {ry.std():.4f}, pitch sd {rp.std():.4f} deg")
    print(f"within-hold jitter (sd over frames): yaw median {np.median(H[:, 4]):.4f}, pitch median {np.median(H[:, 5]):.4f} deg")
    ang = np.hypot(ey * np.cos(np.radians(H[:, 1])), ep)
    print(f"angular error at holds: median {np.median(ang):.4f}, p95 {np.percentile(ang, 95):.4f}, max {ang.max():.4f} deg")
    cnt_y = np.round(H[:, 2] / q) == np.round(H[:, 0] / q)
    cnt_p = np.round(H[:, 3] / q) == np.round(H[:, 1] / q)
    print(f"holds that round to the exact mouse count ({q} deg): yaw {cnt_y.mean():.2f}, pitch {cnt_p.mean():.2f}")
    out = {"holds": len(H), "yaw_err_sd": float(ey.std()), "pitch_err_sd": float(ep.std()), "yaw_err_mean": float(ey.mean()),
           "pitch_err_mean": float(ep.mean()), "scale_yaw": float(sy), "scale_pitch": float(sp),
           "ang_median": float(np.median(ang)), "ang_p95": float(np.percentile(ang, 95)), "ang_max": float(ang.max()),
           "fov_est": summ["vfov_deg"], "time_offset_s": float(off)}
    (args.run / "eval_counts.json").write_text(json.dumps(out, indent=2))
    np.save(args.run / "eval_holds.npy", H)
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for a, x, e, name in ((ax[0], H[:, 0], ey, "yaw"), (ax[1], H[:, 1], ep, "pitch")):
            a.axhline(0, color="#888", lw=0.8)
            a.scatter(x, e, s=14, color="#2a78d6")
            a.set_xlabel(f"true {name} (deg)")
            a.set_ylabel(f"{name} error (deg)")
            a.grid(alpha=0.25)
            a.spines[["top", "right"]].set_visible(False)
        fig.suptitle("vrot vs. real Minecraft with known mouse counts: error at each hold", x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)


if __name__ == "__main__":
    main()
