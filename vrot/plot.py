"""Render yaw/pitch/speed over time and the aim path."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e6e5e0"
YAW = "#2a78d6"
PITCH = "#eb6834"
SPEED = "#52514e"


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)


def plot(out: Path, t, yaw, pitch, title: str, fov: float, absolute: bool):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    dt = np.gradient(t)
    speed = np.hypot(np.gradient(yaw) / dt, np.gradient(pitch) / dt)

    fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1, 1, 0.8], "hspace": 0.28})
    panels = [
        (yaw, YAW, "Yaw (deg, + = right; 0 = facing straight along a world axis)" if absolute
         else "Yaw (deg, + = right, relative to first frame)"),
        (pitch, PITCH, "Pitch (deg, + = down; 0 = level)" if absolute else "Pitch (deg, + = down, relative)"),
        (speed, SPEED, "Angular speed (deg/s)"),
    ]
    for ax, (y, c, label) in zip(axes, panels):
        _style(ax)
        ax.plot(t, y, color=c, linewidth=1.4, solid_joinstyle="round", solid_capstyle="round")
        ax.set_title(label, loc="left", fontsize=10.5, color=TEXT, pad=6)
    axes[1].invert_yaxis()  # looking up plots upward
    axes[2].set_ylim(bottom=0)
    axes[2].set_xlabel("Time (s)", fontsize=10)
    fig.suptitle(f"Camera rotation — {title}", x=0.065, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.065, 0.925, f"Estimated from video, vertical FOV {fov:.1f}°", ha="left", fontsize=9.5, color=TEXT2)
    fig.savefig(out / "rotations.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7), facecolor=SURFACE)
    _style(ax)
    pts = np.column_stack([yaw, pitch])
    from matplotlib.collections import LineCollection

    segs = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, cmap="Blues", linewidth=1.3, capstyle="round")
    lc.set_array(t[:-1])
    lc.set_clim(t[0] - 0.25 * (t[-1] - t[0]), t[-1])  # keep the earliest part visible
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()
    ax.set_xlabel("Yaw (deg, + = right)", fontsize=10)
    if absolute:
        ax.axhline(0, color=TEXT2, linewidth=0.8, alpha=0.5)
        ax.axvline(0, color=TEXT2, linewidth=0.8, alpha=0.5)
    ax.set_ylabel("Pitch (deg, + = down)", fontsize=10)
    cb = fig.colorbar(lc, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("Time (s)", color=TEXT2)
    cb.ax.set_ylim(t[0], t[-1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.set_title(f"Aim path (crosshair direction) — {title}", loc="left", fontsize=12, fontweight="bold")
    fig.savefig(out / "aim_path.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_stats(out: Path, shots: list[dict], stats: dict):
    """Small multiples: distribution of each per-shot metric (median marked) + flick distance vs time."""
    panels = [
        ("time_to_target_ms", "Time to target (ms)"),
        ("dwell_before_click_ms", "On target before click (ms)"),
        ("overshoot_past_center_deg", "Overshoot past target centre (deg)"),
        ("click_error_deg", "Click distance from centre (deg)"),
        ("interval_ms", "Time per target (ms)"),
        ("peak_speed_dps", "Peak flick speed (deg/s)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), facecolor=SURFACE,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.3})
    flat = axes.ravel()
    for ax, (key, label) in zip(flat, panels):
        _style(ax)
        v = np.array([s[key] for s in shots if s[key] is not None], float)
        if len(v):
            ax.hist(v, bins=20, color=YAW, edgecolor=SURFACE, linewidth=1.5)
            m = np.median(v)
            ax.axvline(m, color=TEXT, linewidth=1)
            ax.text(m, ax.get_ylim()[1] * 0.97, f" median {m:.0f}" if m >= 10 else f" median {m:.2f}",
                    va="top", ha="left", fontsize=9, color=TEXT)
        ax.set_title(label, loc="left", fontsize=10, color=TEXT)
    ax = flat[6]
    _style(ax)
    d = np.array([s["flick_distance_deg"] for s in shots], float)
    tt = np.array([np.nan if s["time_to_target_ms"] is None else s["time_to_target_ms"] for s in shots], float)
    ax.scatter(d, tt, s=18, color=YAW, edgecolor=SURFACE, linewidth=0.8)
    ax.set_title("Time to target vs flick distance", loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("Flick distance (deg)", fontsize=9)
    ax.set_ylabel("ms", fontsize=9)
    ax = flat[7]
    ax.axis("off")
    lines = [f"Hits: {stats['hits']}"]
    if stats.get("clicks") is not None:
        overlay = stats["click_source"] == "keystroke overlay"
        lines += [f"{'Clicks' if overlay else 'Visible swings'}: {stats['clicks']}"
                  f"  (no hit: {stats['missed_clicks']}{'' if overlay else ', lower bound'})"]
        if "accuracy" in stats:
            lines += [f"Accuracy: {100 * stats['accuracy']:.0f}%", f"Hits/s: {stats.get('hits_per_second', '')}"]
        if not overlay:
            lines += [f"Hits with a visible swing: {stats['hits_with_seen_click']}"]
        lines += [f"Click → hit visible: {stats['click_to_hit_latency_ms_median']} ms"]
    lines += [f"On target at click: {100 * stats['share_on_target_at_click']:.0f}%",
              f"Overshot target edge: {100 * stats['share_overshot_edge']:.0f}% of flicks",
              f"Target radius: {stats['median']['target_radius_deg']}°",
              f"Clicks timed from: {stats['click_source']}"]
    ax.text(0, 1, "\n".join(x for x in lines if x), va="top", fontsize=10.5, color=TEXT, linespacing=1.7)
    fig.suptitle("Aim statistics per target", x=0.06, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(out / "stats.png", dpi=120, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
