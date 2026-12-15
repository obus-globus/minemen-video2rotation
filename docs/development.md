# Development notes

## Layout

- `vrot/cli.py`: the `vrot` command. First pass, then `refine.run`, then the outputs.
- `vrot/video.py`, `align.py`, `manhattan.py`, `solve.py`: the default first pass (frame-to-frame
  alignment at 640 px, chaining, vanishing-point fixes, least-squares yaw/pitch).
- `refine.bootstrap` with `align_free` and `upright`: the other first pass (`--first-pass mosaic`),
  see below.
- `vrot/pano.py`: camera and panorama geometry, including the pivot-offset camera (`view_rays`).
- `vrot/refine.py`: the refinement. `run()` has the order of the steps, `Solver` the steps.
- `vrot/targets.py`: targets from per-pixel on/off runs in panorama space.
- `vrot/lattice.py`: mouse-count step detection.
- `vrot/stats.py`, `annotate.py`, `overlay.py`, `plot.py`: `vrot-stats`, `vrot-annotate`, outputs.
- `tools/`: ground-truth generation and evaluation, see [accuracy.md](accuracy.md).

## Camera model

- FOV is vertical: f = (H/2)/tan(fov/2). No roll. yaw + = turn right, pitch + = look down.
- Minecraft 1.14 and later: the camera turns about its own centre (pure rotation).
- Minecraft before 1.14: the camera is drawn from 0.1 blocks behind the eye
  (`EntityRenderer.orientCamera`: `translate(0, 0, -0.1)` before the rotations), so the centre swings
  on a small sphere and near things shift against far ones. Treated as a pure rotation this makes all
  angles too small by about 0.75 x 0.1 / distance (0.9 % for a wall 8 blocks away) and the fitted FOV
  about 0.4 deg too large. `--legacy-camera` models it with the scene as a box at one distance.
- The effective FOV is the setting times the FOV effects. Standing still with Speed II it is x1.2.
- Fancy graphics draw a vignette: the screen gets darker towards the corners (down to about 55 %).
  Any alignment that compares brightness without correcting for it underestimates motion.
- Things that still break the model: walking or strafing, FOV changes during the clip (starting to
  sprint), hurt tilt, view bobbing, crouching (moves the eye 0.35 blocks).

Seen in EU Practice "Static Clicking": when a hit registers, all cubes turn white for about one tick
and the hit one disappears. `targets.py` treats those frames as "can't tell", not as the target
vanishing.

## The mosaic first pass

`refine.bootstrap` goes through the video once and fits each frame to a quarter-resolution panorama
built from the frames before it. What it needs to get right, each learned from a clip where it failed:

- The frames are free rotations in the first frame's coordinates (`align_free`). Yaw and pitch need
  to know which way is down, and about a vertical axis that is a degree off they cannot follow a
  camera that passes straight up.
- Down is found on the way, as the direction every frame's right-hand side is perpendicular to, and
  from then on the fits are held to zero roll. Left free, every new part of the panorama keeps the
  roll error of the frame that first saw it, and a flick into new territory rolled the rest of the
  map by 3 degrees on the rendered test clip.
- No gain map exists yet, so `align_free` fits a smooth brightness factor per frame, frames enter the
  panorama weighted towards their centre, and a part that has been seen 40 times is frozen. Without
  the weighting the outline of every vignetted frame stays in the panorama as an edge.
- Comparing local contrast instead of brightness was tried and dropped: it removes the vignette but
  also the large-scale shading, and rows of identical blocks then fit one block over just as well.
- A fit that is worse than usual, not only one that fails, triggers a search (predicted motion, a
  grid around the last direction, places seen before). On repeating blocks the wrong fit one block
  over is a proper minimum with a cost only 1.5 to 2 times the right one.
- Its vertical axis can still be off by a degree, so `run(level_first=True)` levels on the room's
  edges right after the coarse rounds.

`decode_full` sets a third class bit, `BIT_OTHER`, for coloured pixels far from the hue of a
one-coloured room (`scene_hue`). They are invalid everywhere, like the HUD. This is what keeps a
player model that fills a tenth of the frame out of the fit.

## Traps

- Workers use `spawn` (forking after OpenCV started its threads deadlocks the pool). Spawned workers
  import the code when their pool starts, so editing `vrot/` while a run is still in its first pass
  gives the refinement workers different code than their parent.
- Scripts that start a pool need an `if __name__ == "__main__":` guard, or every worker reruns them.
- Stopping a run: kill the whole process group, not only the parent. Pool workers whose parent was
  killed keep going on their own (they showed up as dozens of stray processes eating every core).
- Focal length and angular scale nearly cancel each other. Things that were tried and made it worse
  are listed in [accuracy.md](accuracy.md); read that before simplifying `Solver.fit_globals`.
- After changing `refine.py`, `pano.py` or `targets.py`, rerun both ground-truth checks and compare
  with accuracy.md.
