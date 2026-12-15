"""Make a run directory for a cut of a video from the run of the full video (no re-solving).

usage: uv run python tools/slice_run.py RUNDIR OUTDIR START_FRAME [END_FRAME]
The cut must start exactly at START_FRAME of the original (e.g. ffmpeg trim=start_frame=N).
"""

import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vrot import targets as tg  # noqa: E402

run, out, a = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rows = list(csv.DictReader((run / "rotations.csv").open()))
b = int(sys.argv[4]) if len(sys.argv) > 4 else len(rows)
out.mkdir(parents=True, exist_ok=True)
fps = json.loads((run / "summary.json").read_text())["fps"]
with (out / "rotations.csv").open("w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    for r in rows[a:b]:
        r = dict(r)
        r["frame"] = int(r["frame"]) - a
        r["time_s"] = f"{float(r['time_s']) - a / fps:.4f}"
        wr.writerow(r)
summ = json.loads((run / "summary.json").read_text())
summ.update(frames=b - a, sliced_from={"run": str(run), "start_frame": a, "end_frame": b})
(out / "summary.json").write_text(json.dumps(summ, indent=2))
if (run / "targets.pkl").exists():
    pano, T = tg.load(run / "targets.pkl")
    keep = []
    for t in T:
        if t.end <= a or t.start >= b:
            continue
        if t.start < a:
            t.start_censored = True
        if t.end > b:
            t.end_censored = True
        t.start, t.end = max(0, t.start - a), min(b - a, t.end - a)
        keep.append(t)
    tg.save(out / "targets.pkl", pano, keep)
if (run / "panorama.png").exists():
    shutil.copy(run / "panorama.png", out / "panorama.png")
print(f"{b - a} frames -> {out}")
