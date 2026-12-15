# vrot accuracy: what was measured and how

Two kinds of ground truth, both at 1280x720, 60 fps, H.264 at 1.2 Mbit/s (like the clips this was
built for).

## 1. Rendered room with exact angles

`tools/synth.py` ray-casts a Minecraft-like aim room (pink blocks with soft corner shading, pillars,
vignette, HUD with target-coloured text, a swinging arm, cubes that flash white and vanish when hit)
from a camera that turns about its own centre and follows simulated flicks on a 0.0432 deg mouse
lattice. True FOV 83.4.

```
uv run python tools/synth.py /tmp/synth --seconds 30        # about 50 min with 4 workers
uv run vrot /tmp/synth/synth.mp4 -o /tmp/synth/run
uv run vrot-stats /tmp/synth/synth.mp4 /tmp/synth/run --lmb-box 55,142,95,163
uv run python tools/evaluate.py /tmp/synth /tmp/synth/run [--first]
```

Result (1800 frames), `--first` is the first pass alone, which is what vrot was before the refinement:

```
                                  refined      first pass
FOV error                         -0.010 deg   -3.5 deg
angular error, median              0.024 deg    0.52 deg
angular error, 95th percentile     0.035 deg    1.38 deg
angular error, max                 0.054 deg    2.76 deg
frame-to-frame step error, rms     0.010 deg    0.19 deg   (yaw; pitch about half)
scale (estimated / true angle)     1.00000      0.982      (yaw)
frames that round to the exact
mouse count (0.0432 deg lattice)   98 %         4 %        (yaw; pitch 99.9 % / 7 %)
```

Most of the angular error is a constant offset (yaw +0.014, pitch -0.019 deg); without it the medians
are 0.005 deg in yaw and 0.003 deg in pitch.

Hits: 92 of 93 found, every found hit with the exact click frame; 96 of 97 clicks. The synthetic
spawner lets cubes touch, which the real trainer does not (simultaneous targets in the real clips are
at least 15 deg apart); all 54 hits on targets that stood alone were found.

## 2. Real Minecraft 1.8.9 with known mouse counts

On a separate Linux machine with a GPU: vanilla 1.8.9 (offline, through portablemc) on Xorg,
1280x720 window, a hollow pink stained-clay room (`/fill ... stained_hardened_clay 6 hollow`), yellow
clay cubes, night vision, sensitivity 50 % (0.15 deg per mouse count), FOV setting 73.
`tools/mc_drive.py` moves the mouse by exact relative counts through xdotool while ffmpeg x11grab
records; the F3 screen confirmed 0.15 deg per count and that the camera returned to 0.0 / 0.0 after
thousands of moves. The truth is known wherever the camera holds still (86 holds in the first clip).

```
# on the machine running the game, with DISPLAY set, game running and focused
# (-i :0+X,Y is the top-left corner of the game window's content):
ffmpeg -f x11grab -framerate 60 -video_size 1280x720 -i :0+321,200 -t 64 -c:v libx264 -preset ultrafast -crf 8 rec.mkv &
python3 mc_drive.py 1 traj.json 90 18
# here:
uv run vrot rec_1200k.mp4 -o RUN --legacy-camera
uv run python tools/eval_counts.py RUN traj.json --fov 87.6
```

Clip 1: FOV 73 with Speed II, so the true effective FOV is 73 x 1.2 = 87.6.

```
                                  --legacy-camera   pure rotation   first pass
FOV estimate (true 87.6)          87.53             88.05           88.8
scale, yaw / pitch                1.0001 / 0.9989   0.9942 / 0.9918 0.880 / 0.991
angular error at holds, median    0.30 deg          0.15 deg        0.66 deg
angular error at holds, max       0.31 deg          0.34 deg        34 deg
after removing scale and offset   0.008 / 0.009 deg 0.009 / 0.009   4.2 / 0.38 deg  (yaw / pitch, sd)
```

The first column is the current code; the other two were measured on an earlier version and not
repeated. The scene distance comes out as 7.04 blocks (the cubes stand 7 blocks away).

Clip 2 (measured on an earlier version, not repeated): same room, no Speed effect, so the true FOV
is 73 (60 holds). With `--legacy-camera`:
FOV 73.24, scale 0.9993 / 0.9994, after removing scale and offset 0.010 / 0.006 deg, angular error at
holds median 0.25 deg (constant offsets: yaw +0.16, pitch -0.20 deg). Its cubes never vanish, so they
come out as many partial "targets" and the scene distance is read as 10.6 instead of 7 blocks; the
scale is still right because the walls are 8.5 to 12 blocks away.

What is left with `--legacy-camera` is almost all a constant offset: 0.29 deg in yaw and 0.07 deg in
pitch on clip 1. Yaw 0 and the horizon are tied to the room's walls through edge detection, which is
only that good: over three solves of clip 1 with small changes to the code the yaw offset was 0.13,
0.19 and 0.29 deg, and it moved together with the leftover tilt that the last levelling step reports
(0.11, 0.21, 0.36 deg), which this clip's narrow yaw range cannot tell apart from a yaw offset.
Differences between angles, which is what aim statistics use, are good to about 0.01 deg plus
0.1-0.25 % of the angle.

The mouse step found from the footage alone (`summary.json` `mouse_step`) was 0.1500 deg on clip 1
and 0.1499 deg on clip 2 (true 0.15), and 0.04321 deg on the rendered clip (true 0.0432).

Both recordings and the rendered clip are kept in `runs/ground-truth/` (gitignored) with their logs.

## 3. The mosaic first pass, and footage that looks straight up

`--first-pass mosaic` (`refine.bootstrap`) alone, given the true FOV, against the same two clips.
The refinement that follows is the same for both first passes; this only shows how far the start is
from the truth.

```
                                  mosaic       chain (default)
rendered room, angular error
  median                          0.34 deg     0.52 deg
  95th percentile                 0.41 deg     1.38 deg
  maximum                         0.46 deg     2.76 deg
real Minecraft clip 1, at holds
  median                          0.50 deg     0.66 deg
  maximum                         0.72 deg     34 deg
```

The mosaic error on the rendered room is almost all one constant pitch offset of 0.33 deg (which way
is down comes from the first second of turning); without it the medians are 0.022 deg in yaw and
0.029 deg in pitch, the maxima 0.24 and 0.12 deg. On the real clip the mosaic angles are 0.8 % (yaw)
and 1.6 % (pitch) too small: it knows nothing of the pivot offset yet.

There is no ground truth for a camera that passes straight up (the trainer's "Bounce 180"). What two
such runs from a YouTube recording show instead (720p60, effective FOV 109.4, about 31 s each):

- Fit cost (median grey-level difference to the panorama) 0.84 and 0.80, per-frame noise 0.002 deg
  in yaw and 0.005 deg in pitch. The first of the two has 34 frames within 5 deg of straight up.
- The panorama is sharp over the whole sphere, and the world grid drawn back onto the video stays on
  the room's edges, also in the frames that look straight up.
- The mouse step comes out at 0.0316 and 0.0315 deg per count (sensitivity 32.5 and 32.4 %); the
  Static Clicking run of the same recording gave 0.0317 (32.6 %). 70 % of the frame-to-frame yaw
  changes are within a quarter count of a whole number of counts (50 % would be chance).
- Solved twice, with two different versions of the first pass, the directions of a run agree to
  0.01 deg in the median and 0.04 deg at most.

That is consistency, not accuracy: an error shared by all frames, such as a wrong FOV, would not show.
The FOV was not fitted on these runs but taken from a run of the same recording in another mode.
Fitting it on this footage does not work: started 9 deg off it settles 6 deg off with three times the
fit cost, because the scan rescales yaw and pitch about their means, which has no meaning for a
trajectory that goes over the top.

## What the numbers mean for a run without ground truth

- `summary.json` `yaw_noise_deg` / `pitch_noise_deg`: each frame is fitted twice, on two
  complementary halves of its pixels; half the spread of the difference. It measures noise only.
  Errors shared by all frames (focal length, scale, offset) do not show up in it.
- `mouse_step`: if the frame-to-frame changes sit on a lattice, the noise is well below the step.
  It also gives the player's sensitivity.
- `panorama.png` must look sharp.

## Why the old numbers looked fine but were not

The first pass reported an "edge-fix residual" under 1 deg, yet was off by several degrees in places
and had the FOV 7 deg too low on the first clip. Its frame-to-frame alignment compares brightness, and
Minecraft's vignette is a brightness pattern that does not move with the scene, so every step was
underestimated; the edge fixes then pulled the chain back at a FOV that made the two agree.

## Things that were tried and did not work

- Focal length from frames split into left- and right-looking halves, each aligned to the panorama
  built from the other half: converges to a different, wrong value (86.2 vs 88.0 on the first clip).
- Giving the panorama stretch no gradient of its own in `global_update` (in theory a mean has none):
  the focal step becomes 20x too long and the fit runs away.
- Fitting the six wall distances of the legacy-camera box from the footage: they are not identifiable
  together with the focal length; the walls drift to zero. With the focal length given, one common
  distance is identifiable but needs dozens of rounds. Taking the distance from the targets' known
  size (one block) needs no fit.
- A target-wobble metric and the first pass's own residuals as evidence of accuracy: neither could
  tell a solution that was degrees off from a good one.
- The scene distance as the plain median over the targets: on clip 1, whose four cubes never vanish,
  four glimpses of part of a cube at the edge of the view counted as much as the cubes and put the
  distance at 12.7 blocks instead of 7 (angles 0.3 % too small). It is now the median over the frames
  the targets were seen in.
- For target finding: letting a censored start or end match anything when joining pixels (edge pixels
  are censored all the time and glue neighbouring targets together), and splitting a pixel's run at
  every short "can't tell" gap (the hit flash then cuts every target in two).
