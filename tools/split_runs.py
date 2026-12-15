"""Split a long aim-trainer recording into one video per run.

Made for the minemen.club aim trainer. While a run is going, the action bar above the hotbar shows
"Score: 123.45 | 00:17 | Reset" with the score in magenta and the timer in white; between runs it shows
"Hit a target to begin | Reset" in yellow only. The script looks for those colours in that strip a few
times per second, takes every stretch with score and timer as one run, finds its first and last frame,
reads the mode and difficulty from the sidebar with tesseract, and cuts the run out with ffmpeg.

By default the cut is a stream copy, so nothing is re-encoded: each file then starts at the keyframe
before the wanted start and can begin a few seconds early. runs.json has the exact times.

usage: uv run python tools/split_runs.py VIDEO OUTDIR [--before 1.0] [--after 0.5] [--min-length 5]
                                                    [--reencode] [--start S] [--end S]
needs: ffmpeg on the PATH; tesseract for the mode names (without it they are "unknown")
"""

import argparse
import json
import os
import re
import subprocess
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

BAR = (0.34, 0.785, 0.70, 0.835)  # x0, y0, x1, y1 as fractions of the frame: the action bar text
SIDEBAR = (0.82, 0.37, 1.0, 0.59)  # the scoreboard on the right


MODES = ("Static Clicking", "Dynamic Clicking", "Reactive Tracking", "Smooth Tracking", "Close Fast Strafes",
         "Bounce 180")
DIFFICULTIES = ("Easy", "Normal", "Medium", "Hard", "Expert")


def known(text, names):
    """The Minecraft font reads with typos ("Snooth Tracking", "Bounce 186"): snap to a known name if one
    is close, else keep what was read."""
    import difflib

    hit = difflib.get_close_matches(text, names, n=1, cutoff=0.7)
    return hit[0] if hit else text


def crop(img, box):
    h, w = img.shape[:2]
    return img[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]


def tesseract(binary, psm):
    ok, buf = cv2.imencode(".png", binary)
    try:  # one thread per call (the workers already use the cores); it can hang on noise, hence the timeout
        r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", str(psm)], input=buf.tobytes(), capture_output=True,
                           env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=20)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.decode(errors="replace").strip()


def read_sidebar(img):
    g = cv2.resize(crop(img, SIDEBAR).max(2), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return tesseract(cv2.threshold(g, 150, 255, cv2.THRESH_BINARY_INV)[1], 6)


def running(img) -> bool:
    """Is a run going in this frame? The action bar then has a magenta score and a white timer."""
    hsv = cv2.cvtColor(crop(img, BAR), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    area = h.size / 23000  # the pixel counts below are for a 1280x720 frame
    magenta = ((h >= 138) & (h <= 162) & (s > 90) & (v > 190)).sum() / area
    white = ((s < 45) & (v > 180)).sum() / area
    return bool(magenta >= 80 and white >= 50)


def _state_task(args):
    """Read the action bar at the given frames (ascending). Frames close together are reached by
    decoding forward, which is much faster than seeking to each one."""
    path, frames = args
    cap = cv2.VideoCapture(path)
    out = []
    pos = -10**9
    for f in frames:
        f = int(f)
        if not 0 <= f - pos <= 300:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos = f
        while pos < f:
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        out.append((f, running(img) if ok else None))
    return out


def states(pool, path, frames, workers):
    frames = np.asarray(frames)
    parts = np.array_split(frames, min(workers, max(1, len(frames) // 8)))  # contiguous, see _state_task
    res = dict(x for part in pool.map(_state_task, [(path, p) for p in parts if len(p)]) for x in part)
    return [res[int(f)] for f in frames]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--before", type=float, default=1.0, help="seconds to keep before a run starts")
    ap.add_argument("--after", type=float, default=0.5, help="seconds to keep after a run ends")
    ap.add_argument("--min-length", type=float, default=5.0, help="drop runs shorter than this (aborted at once)")
    ap.add_argument("--sample", type=float, default=0.25, help="seconds between looks at the action bar")
    ap.add_argument("--start", type=float, default=0.0, help="only look from this time on (s)")
    ap.add_argument("--end", type=float, default=None, help="only look up to this time (s)")
    ap.add_argument("--reencode", action="store_true",
                    help="cut exactly at --before/--after by re-encoding (x264 crf 14) instead of copying")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(args.start * fps)
    f1 = n if args.end is None else min(n, int(args.end * fps))
    step = max(1, int(round(args.sample * fps)))
    grid = np.arange(f0, f1, step)
    with get_context("spawn").Pool(args.workers) as pool:
        run = np.array([bool(x) for x in states(pool, str(args.video), grid, args.workers)])
        if not run.any():
            raise SystemExit("no run found: is this a minemen aim-trainer video with the action bar visible?")
        # single odd readings inside a stretch don't split it
        for i in range(1, len(run) - 1):
            if run[i - 1] == run[i + 1] != run[i]:
                run[i] = run[i - 1]
        edges = np.flatnonzero(np.diff(np.r_[False, run, False].astype(int)))
        spans = [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]  # indices into grid, inclusive

        def refine(lo, hi, rising):
            """First frame of the new state between grid frames lo (old state) and hi (new state)."""
            fr = np.arange(lo + 1, hi + 1)
            s = states(pool, str(args.video), fr, args.workers)
            hit = [f for f, x in zip(fr, s) if bool(x) == rising]
            return int(hit[0]) if hit else int(hi)

        runs = []
        for a, b in spans:
            start = int(grid[a]) if a == 0 else refine(int(grid[a - 1]), int(grid[a]), True)
            end = int(grid[b]) if b == len(grid) - 1 else refine(int(grid[b]), int(grid[b + 1]), False) - 1
            if (end - start + 1) / fps >= args.min_length:
                runs.append({"start_frame": start, "end_frame": end, "cut_at_video_edge": a == 0 or b == len(grid) - 1})

    manifest = []
    for k, r in enumerate(runs, 1):
        mid = (r["start_frame"] + r["end_frame"]) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, img = cap.read()
        lines = [ln.strip() for ln in read_sidebar(img).splitlines() if ln.strip()] if ok else []
        mode = next((ln for ln in lines[1:] if not re.search(r"difficulty|best|\.club|:", ln, re.I)), "unknown")
        diff = next((re.sub(r".*:\s*", "", ln) for ln in lines if re.search(r"difficulty", ln, re.I)), "")
        mode, diff = known(mode, MODES), known(diff, DIFFICULTIES)
        slug = re.sub(r"[^a-z0-9]+", "-", f"{mode} {diff}".lower()).strip("-")
        length = (r["end_frame"] - r["start_frame"] + 1) / fps
        t0 = max(0.0, r["start_frame"] / fps - args.before)
        t1 = r["end_frame"] / fps + args.after
        name = f"run{k:02d}_{slug}.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.4f}", "-i", str(args.video), "-t", f"{t1 - t0:.4f}", "-an"]
        cmd += (["-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p"] if args.reencode
                else ["-c:v", "copy", "-avoid_negative_ts", "make_zero"])
        subprocess.run(cmd + [str(args.out / name)], check=True)
        c2 = cv2.VideoCapture(str(args.out / name))
        frames = int(c2.get(cv2.CAP_PROP_FRAME_COUNT))
        # a stream copy starts at the keyframe before t0; it ends where asked, so count back from the end
        file_start = t1 - frames / fps if not args.reencode else t0
        manifest.append({
            "run": k, "file": name, "mode": mode, "difficulty": diff, "length_s": round(length, 2),
            "complete": bool(length >= 28.0 and not r["cut_at_video_edge"]),
            "source_start_s": round(r["start_frame"] / fps, 3), "source_end_s": round((r["end_frame"] + 1) / fps, 3),
            "file_frames": frames, "run_start_in_file_s": round(r["start_frame"] / fps - file_start, 3),
            "run_end_in_file_s": round((r["end_frame"] + 1) / fps - file_start, 3)})
        print(f"{name}: {length:5.1f} s  {mode} / {diff}  (source {r['start_frame'] / fps:7.1f}-{(r['end_frame'] + 1) / fps:7.1f} s)")
    (args.out / "runs.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(manifest)} runs -> {args.out}")


if __name__ == "__main__":
    main()
