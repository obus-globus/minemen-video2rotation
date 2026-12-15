"""Compare a vrot run on a tools/synth.py video with the ground truth.

usage: uv run python tools/evaluate.py SYNTHDIR RUNDIR [--plot out.png]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def stats(name, e):
    a = np.abs(e)
    return (f"{name:<26} median |e| {np.median(a):7.4f}   rms {np.sqrt(np.mean(e**2)):7.4f}   "
            f"p95 {np.percentile(a, 95):7.4f}   max {a.max():7.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("synth", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--first", action="store_true", help="evaluate the first-pass solution (work/first_pass.csv) instead")
    args = ap.parse_args()
    gt = np.load(args.synth / "truth.npz")
    rows = np.genfromtxt(args.run / ("work/first_pass.csv" if args.first else "rotations.csv"), delimiter=",", names=True)
    summ = json.loads((args.run / "summary.json").read_text())
    n = min(len(rows), len(gt["yaw_deg"]))
    yaw, pit = rows["yaw_deg"][:n], rows["pitch_deg"][:n]
    gy, gp = gt["yaw_deg"][:n], gt["pitch_deg"][:n]
    out = {}
    print(f"frames {n}; FOV true {float(gt['fov']):.3f}, estimated {summ['vfov_deg']:.3f} "
          f"(error {summ['vfov_deg'] - float(gt['fov']):+.3f} deg)")
    out["fov_error_deg"] = summ["vfov_deg"] - float(gt["fov"])
    # yaw is only defined modulo 90 degrees; the synthetic room's axes are at yaw 0
    off = np.median(yaw - gy)
    k = np.round(off / 90) * 90
    ey, ep = yaw - gy - k, pit - gp
    print(stats("yaw error (deg)", ey))
    print(stats("pitch error (deg)", ep))
    print(f"  constant offsets: yaw {np.median(ey):+.4f}, pitch {np.median(ep):+.4f}")
    print(stats("yaw error, offset removed", ey - np.median(ey)))
    print(stats("pitch error, offset removed", ep - np.median(ep)))
    ang = np.hypot(ey * np.cos(np.radians(gp)), ep)
    print(stats("angular error (deg)", ang))
    out.update(yaw_rms=float(np.sqrt(np.mean(ey**2))), pitch_rms=float(np.sqrt(np.mean(ep**2))),
               ang_median=float(np.median(ang)), ang_p95=float(np.percentile(ang, 95)), ang_max=float(ang.max()),
               yaw_offset=float(np.median(ey)), pitch_offset=float(np.median(ep)))
    # frame-to-frame motion (what speed graphs are made of)
    dy, dp = np.diff(yaw) - np.diff(gy), np.diff(pit) - np.diff(gp)
    print(stats("per-frame yaw step error", dy))
    print(stats("per-frame pitch step error", dp))
    out.update(step_yaw_rms=float(np.sqrt(np.mean(dy**2))), step_pitch_rms=float(np.sqrt(np.mean(dp**2))))
    # scale error: slope of estimated vs true angle
    sy = np.polyfit(gy, yaw - k, 1)[0]
    sp = np.polyfit(gp, pit, 1)[0]
    print(f"scale (slope est/true): yaw {sy:.5f}, pitch {sp:.5f}")
    out.update(scale_yaw=float(sy), scale_pitch=float(sp))
    # lattice: share of frames that land on the right mouse count after rounding
    q = float(gt["lattice"])
    cy = np.round((yaw - k - np.median(ey)) / q) == np.round(gy / q)
    cp = np.round((pit - np.median(ep)) / q) == np.round(gp / q)
    print(f"lattice {q} deg: frames rounding to the exact count: yaw {cy.mean():.3f}, pitch {cp.mean():.3f}")
    sp_ = args.run / "shots.csv"
    if sp_.exists():
        shots = list(csv.DictReader(sp_.open()))
        st = json.loads((args.run / "stats.json").read_text())
        clicks = gt["clicks"]
        # the synthetic spawner lets cubes touch, which real aim trainers avoid (and which the target
        # finder does not promise to handle): report hits on targets that stood alone separately
        c, s0, e0, hc = gt["target_center"], gt["target_start"], gt["target_end"], gt["target_hit_click"]
        crowded = np.zeros(len(c), bool)
        for i in range(len(c)):
            for j in range(len(c)):
                if i != j and min(e0[i], e0[j]) - max(s0[i], s0[j]) > 0 and np.linalg.norm(c[i] - c[j]) < 1.9:
                    crowded[i] = True
        found = np.array([int(s["click_frame"]) for s in shots])
        for name, sel in (("all targets", hc >= 0), ("targets standing alone", (hc >= 0) & ~crowded)):
            tc = hc[sel]
            ok = np.array([np.abs(found - t).min() <= 4 if len(found) else False for t in tc])
            print(f"hits on {name}: true {len(tc)}, found {int(ok.sum())}")
            out["hits_" + name.split()[0]] = [int(len(tc)), int(ok.sum())]
        true_clicks = clicks[:, 0]
        err = np.array([f - true_clicks[np.abs(true_clicks - f).argmin()] for f in found])
        print(f"found hits: {len(found)}, of which with a true hit click within 4 frames: "
              f"{int(sum(np.abs(found - t).min() <= 4 for t in hc[hc >= 0] if len(found)))}; "
              f"click frame exact in {np.mean(err == 0):.2f}")
        print(f"clicks: true {len(clicks)}, found {st.get('clicks')}; on target at click {st['share_on_target_at_click']}, "
              f"within the tick {st.get('share_on_target_within_tick')}")
        # timing of the vanish as seen in the video vs truth (end = first frame gone)
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = np.arange(n) / 60
        fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
        ax[0].plot(t, ey, lw=0.8, color="#2a78d6", label="yaw")
        ax[0].plot(t, ep, lw=0.8, color="#eb6834", label="pitch")
        ax[0].set_ylabel("error (deg)")
        ax[0].legend(loc="upper right", frameon=False)
        ax[0].set_title("vrot vs. ground truth (synthetic video)", loc="left")
        ax[1].plot(t, gy, lw=0.8, color="#2a78d6")
        ax[1].plot(t, gp, lw=0.8, color="#eb6834")
        ax[1].set_ylabel("true angle (deg)")
        ax[1].set_xlabel("time (s)")
        for a in ax:
            a.grid(alpha=0.25)
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
    (args.run / "evaluation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
