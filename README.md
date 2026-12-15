# vrot

Camera yaw and pitch for every frame of a first-person video, measured from the footage alone.

It was built for Minecraft aim-trainer and PvP clips where the player stands still and only turns.
On top of the angles it finds the targets, hits and clicks, computes aim statistics per shot, and can
draw all of it back onto the video.

![Six seconds of annotated output: flick vectors, target outlines, world grid, FOV and sensitivity, speed and acceleration graphs](docs/images/annotated.gif)

The full annotated clip is [`examples/static-clicking-1-annotated.mp4`](examples/static-clicking-1-annotated.mp4).

Checked against ground truth (a rendered scene with exact angles and a real Minecraft 1.8.9 client
driven by known mouse counts): differences between angles are good to about 0.01° plus 0.1–0.25 % of
the angle, the absolute direction to about 0.3°. Details and how to repeat the measurement are in
[docs/accuracy.md](docs/accuracy.md).

## Requirements

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- ffmpeg on the PATH (for the annotated videos)
- The video must show a camera that turns but does not move, in a scene of axis-aligned blocks.
  720p at 60 fps and around 1 Mbit/s is enough.

```
git clone https://github.com/obus-globus/minemen-video2rotation
cd minemen-video2rotation
uv sync
```

## Use

```
uv run vrot clip.mp4 -o out --legacy-camera
uv run vrot-stats clip.mp4 out --lmb-box 55,142,95,163
uv run vrot-annotate clip.mp4 out --overshoot --target-labels
```

A 35 s clip takes about 15–20 minutes with 4–6 workers.

### `vrot`: the angles

Writes to the output directory:

- `rotations.csv`: per frame the time, yaw, pitch, their speeds, a noise estimate and `fit_cost`.
  Frames with a `fit_cost` far above the median are the middle of very fast flicks and less certain.
- `rotations.png`, `aim_path.png`: graphs
- `summary.json`: the fitted FOV, the camera model, the noise level, the mouse step if one was found
- `panorama.png`: the static scene as one image. Sharp edges mean the angles are consistent.
- `targets.pkl`: the targets with their outlines and life spans

Yaw is positive to the right and only known modulo 90° (which wall you face cannot be seen in the
video); 0 means facing straight along a world axis. Pitch is absolute and positive downwards, as in
Minecraft.

Options worth knowing:

- `--legacy-camera`: the footage is from Minecraft before 1.14, for example a 1.8 PvP client. Those
  versions draw first person from 0.1 blocks behind the point the camera turns about. Without the
  flag, angles from such footage come out 0.5–1 % too small. The scene distance this needs is taken
  from the targets' size, assuming one-block cubes, or from `--scene-distance BLOCKS`.
- `--fov N`: use this vertical FOV instead of fitting it. N is the effective FOV: the setting times
  the FOV effects (Speed II ×1.2, Speed I ×1.1, sprinting ×1.15, flying ×1.1).
- `--first-pass mosaic`: another way to get the first solution, needed when the player looks straight
  up or down or turns half round. See [Bounce 180](#bounce-180-looking-straight-up-very-wide-views).
- `--start S`, `--end S`: only process part of the video.
- `--mask x0,y0,x1,y1`: ignore a rectangle of the screen (source pixels, repeatable).
- `--target-hsv h0,h1,s_min,v_min`: colour of the targets in OpenCV HSV. The default fits yellow
  and orange cubes.
- `--scratch DIR`: where the big temporary frame files go (about 2.5 MB per frame at 720p).
  `/dev/shm` keeps them in RAM.
- `--overlay`: also write `overlay.mp4`, the footage with only a world-fixed 10° grid drawn on it.

### `vrot-stats`: hits, clicks and aim statistics

Needs a finished `vrot` run. Writes `shots.csv` (one row per hit), `stats.json` and `stats.png`.

- A hit is a target that vanishes with the crosshair on it.
- Clicks come from a keystroke overlay if the video has one: pass the rectangle of its left-mouse
  indicator with `--lmb-box x0,y0,x1,y1`. Without it they are read from the first-person arm swing.
  That misses clicks within about 150 ms of the previous swing, because Minecraft does not restart a
  swing that is less than half done.
- Per hit: time to target, time on target before the click, overshoot, distance of the click from
  the target centre, path efficiency, peak speed. "On target" means the crosshair is inside the
  target's outline, which is what the game's hit test checks.

### `vrot-annotate`: the video

Needs the `vrot` run and, for the vectors, `shots.csv`. Writes `annotated.mp4` with the previous,
current and next flick drawn into the footage, the target outline, a velocity arrow and scrolling
speed and acceleration graphs. On top of that:

- `--overshoot` marks how far the crosshair went past the target.
- `--target-labels` puts the hit number and the time to reach and click next to each target.
- `--grid [DEG]` draws a world-fixed yaw/pitch grid (10° by default). If the angles are right it
  sticks to the walls.
- `--all` turns on all three.

## Long recordings

The pipeline works on one run at a time (about half a minute). For a long session:

1. Split it into runs:

   ```
   uv run python tools/split_runs.py session.mp4 runs --reencode
   ```

   This is made for the minemen.club aim trainer: a run is the stretch where the action bar shows the
   score and the timer. It writes one video per run and a `runs.json` with mode, difficulty, length and
   exact times. Without `--reencode` the cuts are stream copies that start at the keyframe before the
   run, a few seconds early. Mode names need `tesseract` on the PATH.

2. Solve one run in full, then reuse what it found for the others:

   ```
   uv run vrot runs/run01_static-clicking-hard.mp4 -o out/run01 --legacy-camera
   uv run vrot runs/run02_static-clicking-normal.mp4 -o out/run02 --reuse out/run01 --reuse-panorama
   ```

   - `--reuse RUNDIR` takes the FOV, the vignette map and the scene distance from a finished run of
     the same player and settings instead of fitting them again.
   - `--reuse-panorama` also takes that run's panorama and skips the first pass: each frame is only
     fitted to it. This is several times faster. It is only right if the player stands in the same
     place in the same room; `summary.json` has `fit_cost_vs_reused_run`, and a warning is printed
     when the new video fits the old panorama clearly worse than its own video did.

## Bounce 180, looking straight up, very wide views

The default first pass chains frame-to-frame steps and pulls the chain back with the wall edges. That
fails when the player looks straight up or down or turns half round, as in the trainer's "Bounce
180", and on very wide views such as Quake Pro (the log then shows a yaw range of hundreds of
degrees). For those:

```
uv run vrot bounce.mp4 -o out --first-pass mosaic --fov 87.6 --legacy-camera --scene-distance 8
```

- `--first-pass mosaic` fits every frame to a panorama that grows along the video, as a free
  rotation, and works out on the way which way is down. It covers the whole sphere.
- Give the FOV, with `--fov` or with `--reuse` from a run of the same player in another mode.
  Fitting it (`--fov auto --fov-guess N`) is only reliable while the camera stays away from straight
  up and down.
- `--legacy-camera` cannot take the scene distance from the targets here, because there are no
  cubes: give it with `--scene-distance` or through `--reuse`.

`vrot-annotate bounce.mp4 out --no-vectors --grid` then draws the grid, the graphs and the
sensitivity. There are no hit statistics for modes where the target is another player.

## Examples

`examples/` has three real clips of an aim trainer from three players (Minecraft 1.8, "Static
Clicking", 720p60, 32 to 36 s) and the fully annotated output for the first one,
[`examples/static-clicking-1-annotated.mp4`](examples/static-clicking-1-annotated.mp4).

Clip 1 has a keystroke overlay, so every click is known exactly:

```
uv run vrot examples/static-clicking-1.mp4 -o out1 --legacy-camera
uv run vrot-stats examples/static-clicking-1.mp4 out1 --lmb-box 55,142,95,163
uv run vrot-annotate examples/static-clicking-1.mp4 out1 --all
```

This fits a FOV of 87.6° (a FOV setting of 73 with Speed II), puts the targets 8.0 blocks away, and
finds 159 hits from 164 clicks. For every hit the crosshair is inside the target's outline within one
game tick of the click.

Clip 2 has no keystroke overlay, a different arm and motion blur; clicks are read from the arm swing:

```
uv run vrot examples/static-clicking-2.mp4 -o out2 --legacy-camera
uv run vrot-stats examples/static-clicking-2.mp4 out2
uv run vrot-annotate examples/static-clicking-2.mp4 out2 --all
```

This fits a FOV of 86.4° and finds 190 hits.

Clip 3 is one run out of a [YouTube recording](https://www.youtube.com/watch?v=33bw6PToi2g) of a
long session, cut out with `tools/split_runs.py --reencode`. Its view is very wide, which the
default first pass does not get through, so it takes the other one:

```
uv run vrot examples/static-clicking-3.mp4 -o out3 --legacy-camera --first-pass mosaic --fov-guess 110
uv run vrot-stats examples/static-clicking-3.mp4 out3
uv run vrot-annotate examples/static-clicking-3.mp4 out3 --all
```

This fits a FOV of 109.5°, puts the targets 7.9 blocks away and finds 166 hits. It also finds the
mouse step, 0.0317° per count, which is a Minecraft sensitivity of 32.6 ± 0.1 %.

What comes out for clip 1:

| | |
|---|---|
| ![Yaw, pitch and speed over time](docs/images/rotations.png) | ![Aim statistics](docs/images/stats.png) |

The panorama of the room that every frame is measured against (`panorama.png`, brightened here):

![Panorama of the static scene](docs/images/panorama.jpg)

## Footage it has been run on

Six seconds of the fully annotated output (`vrot-annotate --all`) for each of the three players
whose footage has been processed so far, all in the trainer's "Static Clicking". The second line of
text is the fitted FOV and the mouse sensitivity, or the value the sensitivity must be below when no
mouse step can be found.

Clip 1 (`examples/static-clicking-1.mp4`): FOV 87.6°, 159 hits, sensitivity below 58 %.

![Annotated output for clip 1](docs/images/annotated.gif)

Clip 2 (`examples/static-clicking-2.mp4`): FOV 86.4°, 190 hits, sensitivity below 84 %. No keystroke
overlay and motion blur.

![Annotated output for clip 2](docs/images/annotated-clip2.gif)

Clip 3 (`examples/static-clicking-3.mp4`), a run out of a
[YouTube recording](https://www.youtube.com/watch?v=33bw6PToi2g): 166 hits, sensitivity 32.6 ± 0.1 %.

![Annotated output for clip 3](docs/images/annotated-youtube.gif)

## How it works

1. A rough first pass aligns each frame to the next, chains the small rotations, and anchors the
   chain with the vanishing points of the block edges.
2. All frames are then merged into one panorama of the static scene, and every frame is fitted to
   that panorama at full resolution with only its own yaw and pitch free. The panorama is rebuilt
   from the better angles and the fit repeated. Every frame is measured against the same scene, so
   nothing drifts and nothing is smoothed over time.
3. Along the way it estimates what all frames share: a screen-fixed brightness map (Minecraft's
   vignette and translucent HUD panels), the focal length, the tilt of the world axes and, with
   `--legacy-camera`, the pivot offset.
4. Frames that still fit badly are refitted starting from their neighbours.
5. Targets are found in panorama space, where a static target covers the same pixels for its whole
   life, and are added to the scene model for a last round of fitting.

In a room that is all one colour, as the trainer's rooms are, everything of a clearly different colour
is left out of all of this: the first-person arm, another player. `--no-colour-mask` keeps it in.

[docs/development.md](docs/development.md) has the module layout, the camera model and the traps;
[docs/accuracy.md](docs/accuracy.md) has the measurements and the approaches that were tried and dropped.

## Limits

- The camera must not move. Walking, strafing, crouching or a FOV change during the clip (starting
  to sprint) break the model.
- Scenes without axis-aligned edges need `--no-manhattan`, which skips the levelling; yaw and pitch
  are then relative to the first frame.
- The camera must not turn a full circle. The panorama can cover the whole sphere, but it has a seam
  opposite the middle of the yaw range, and frames that look across the seam lose that part.
- Something big that moves in front of the scene (another player close up) is only left out if the
  room is all one colour and the thing is not. Otherwise it disturbs the frames it is in.
- The target finder expects targets that keep apart from each other. Targets that touch can be
  merged.
- `--legacy-camera` treats the scene as being at one distance. In a room where walls and targets
  are at different distances this leaves a scale error of 0.1–0.25 %.

## Testing accuracy

- `tools/synth.py` renders a Minecraft-like aim room with exact angles; `tools/evaluate.py`
  compares a run with it.
- `tools/mc_drive.py` drives a real Minecraft client with exact mouse counts while the screen is
  recorded; `tools/eval_counts.py` compares a run at every moment the camera holds still.
