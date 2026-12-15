"""Targets: world-static coloured objects that appear and vanish (aim-trainer cubes).

Found in panorama space, where a static target covers the same pixels for its whole life. Every
panorama pixel gets a time line of "target colour here" / "background here" / "can't tell" (out of
view, behind the hand or HUD). Pixels that switch on and off together and touch each other form one
target, so two cubes that touch on screen are still told apart as long as they did not appear and
vanish in the same frames.
"""

import pickle
from dataclasses import dataclass

import cv2
import numpy as np

from .pano import Pano

UNKNOWN = 255


class RunTracker:
    """Streams per-frame panorama state maps (1 target, 0 background, 255 unknown) into per-pixel runs.

    A run starts at the first frame showing the target colour and ends after the last one. A pixel can
    be unknown for a few frames around those (a hit flash of one game tick plus compression smear, a
    blurry first frame). If it was unknown for more than max_gap frames just before (hidden or out of
    view), the start or end is marked censored: the true time lies somewhere in the gap. A run that is
    interrupted by more than split_gap unknown frames is split into two censored runs, because a
    different target may have taken the place in between. Both gaps must stay longer than a flash:
    pieces that all begin and end at the same flashes look alike and get merged across touching targets."""

    def __init__(self, shape, max_gap: int = 7, split_gap: int = 7):
        self.max_gap, self.split_gap = max_gap, split_gap
        self.on = np.zeros(shape, bool)
        self.start = np.zeros(shape, np.int32)
        self.censored = np.zeros(shape, bool)
        self.last_on = np.full(shape, -10**6, np.int32)
        self.last_off = np.full(shape, -10**6, np.int32)
        self.runs = []  # (pixel index, start, end, start censored, end censored)

    def _emit(self, where, censored):
        idx = np.flatnonzero(where)
        lo = self.last_on.ravel()[idx]
        cens = np.broadcast_to(censored, where.shape).ravel()[idx]
        self.runs.append(np.stack([idx, self.start.ravel()[idx], lo + 1, self.censored.ravel()[idx], cens], 1))

    def push(self, t: int, state: np.ndarray):
        is_on, is_off = state == 1, state == 0
        gap = t - self.last_on - 1
        fall = is_off & self.on
        if fall.any():
            self._emit(fall, gap > self.max_gap)
            self.on[fall] = False
        again = is_on & self.on & (gap > self.split_gap)
        if again.any():
            self._emit(again, True)
            self.start[again] = t
            self.censored[again] = True
        rise = is_on & ~self.on
        if rise.any():
            self.start[rise] = t
            self.censored[rise] = t - self.last_off[rise] - 1 > self.max_gap
            self.on[rise] = True
        self.last_on[is_on] = t
        self.last_off[is_off] = t

    def finish(self, n: int) -> np.ndarray:
        if self.on.any():
            self._emit(self.on, True)
            last = self.runs[-1]
            last[n - last[:, 2] <= self.max_gap, 2] = n  # seen right up to the end of the video
        return np.concatenate(self.runs).astype(np.int64) if self.runs else np.zeros((0, 5), np.int64)


def _merge_flicker(runs: np.ndarray, gap: int = 2, min_len: int = 3) -> np.ndarray:
    """Join runs of the same pixel separated by a short gap; drop very short ones."""
    if not len(runs):
        return runs
    runs = runs[np.lexsort((runs[:, 1], runs[:, 0]))]
    out = [runs[0].copy()]
    for r in runs[1:]:
        last = out[-1]
        if r[0] == last[0] and r[1] - last[2] <= gap and not (last[4] or r[3]):
            last[2], last[4] = r[2], r[4]
        else:
            out.append(r.copy())
    out = np.array(out)
    return out[out[:, 2] - out[:, 1] >= min_len]


@dataclass
class Target:
    id: int
    start: int  # first frame seen
    end: int  # first frame known gone (== number of frames if still there at the end)
    start_censored: bool  # it may have existed before `start` (out of view or before the video)
    end_censored: bool  # it was not seen vanishing (out of view, occluded, or video ended)
    box: tuple  # (u0, v0, u1, v1) in the full-resolution panorama
    alpha: np.ndarray = None  # bool silhouette inside box
    soft: np.ndarray = None  # float32 coverage (anti-aliased silhouette) inside box
    img: np.ndarray = None  # float32 appearance of the target itself inside box (NaN where never target-coloured)
    dir: np.ndarray = None  # unit world vector of the silhouette centroid
    radius: float = 0.0  # radius (rad) of the circle with the silhouette's solid angle

    def contains(self, pano: Pano, yaw, pitch):
        """Is the direction (yaw, pitch) inside the silhouette? Vectorised."""
        u, v = pano.uv_of(yaw, pitch)
        iu, iv = np.round(u).astype(int) - self.box[0], np.round(v).astype(int) - self.box[1]
        h, w = self.alpha.shape
        ok = (iu >= 0) & (iv >= 0) & (iu < w) & (iv < h)
        out = np.zeros(np.shape(iu), bool)
        out[ok] = self.alpha[iv[ok], iu[ok]]
        return out

    def outline_dirs(self, pano: Pano, max_pts: int = 96) -> np.ndarray:
        """Unit world vectors along the silhouette's outline, in order."""
        cs, _ = cv2.findContours(self.alpha.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)[:, 0, :].astype(float)
        c = c[:: max(1, len(c) // max_pts)]
        yaw = pano.yaw0 + (c[:, 0] + self.box[0]) / pano.res
        pit = pano.pit0 + (c[:, 1] + self.box[1]) / pano.res
        return np.stack([np.cos(pit) * np.sin(yaw), np.sin(pit), np.cos(pit) * np.cos(yaw)], 1)

    def edge_distance(self, pano: Pano, yaw, pitch):
        """Signed angular distance (rad) to the silhouette edge: > 0 inside, < 0 outside. Vectorised.
        Uses the panorama's pixel metric, so it is slightly anisotropic away from pitch 0."""
        if not hasattr(self, "_sdf"):
            pad = 40
            a = np.pad(self.alpha, pad).astype(np.uint8)
            inside = cv2.distanceTransform(a, cv2.DIST_L2, 5)
            outside = cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)
            self._sdf = (inside - outside + np.where(a > 0, -0.5, 0.5)).astype(np.float32)
            self._pad = pad
        u, v = pano.uv_of(yaw, pitch)
        x = (np.asarray(u, np.float32) - self.box[0] + self._pad).reshape(-1, 1)
        y = (np.asarray(v, np.float32) - self.box[1] + self._pad).reshape(-1, 1)
        d = cv2.remap(self._sdf, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        return (d / pano.res).reshape(np.shape(u))


def segment(runs: np.ndarray, shape, n_frames: int, tol: int = 3, min_area: int = 12, min_frames: int = 4,
            bridge: int = 90, handover: int = 12):
    """Group per-pixel runs into targets. Returns [(mask bool (h, w), start, end, start_cens, end_cens)].

    1. Runs seen from start to end, touching, with the same start and end form the cores.
    2. Runs with a censored side join a touching core they fit into (the seen side matches, the censored
       side lies inside the core's life). They never join two cores to each other: pixels on a target's
       edge are censored all the time, and letting them match anything glues neighbours together.
    3. What is left (targets nobody saw appear or vanish) is grouped leniently among itself."""
    runs = _merge_flicker(runs)
    if not len(runs):
        return []
    h, w = shape
    runs = runs[np.argsort(runs[:, 0], kind="stable")]
    pix = runs[:, 0]
    first = np.searchsorted(pix, np.arange(h * w))
    last = np.searchsorted(pix, np.arange(h * w), side="right")
    n = len(runs)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def neighbours(i, both=False):
        p = pix[i]
        y, x = divmod(p, w)
        cand = [(p + 1) if x + 1 < w else -1, (p + w) if y + 1 < h else -1]
        if both:
            cand += [(p - 1) if x > 0 else -1, (p - w) if y > 0 else -1]
        for q in cand:
            if q >= 0:
                yield from range(first[q], last[q])

    seen = (runs[:, 3] == 0) & (runs[:, 4] == 0)
    for i in np.flatnonzero(seen):
        a = runs[i]
        for j in neighbours(i):
            b = runs[j]
            if seen[j] and abs(a[1] - b[1]) <= tol and abs(a[2] - b[2]) <= tol:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    label = np.full(n, -1)
    for i in np.flatnonzero(seen):
        label[i] = find(i)
    cores = {}
    for r in np.unique(label[label >= 0]):
        m = runs[label == r]
        cores[r] = (int(np.median(m[:, 1])), int(np.median(m[:, 2])), len(m))
    # drop specks: a core needs a few pixels, or edge noise would start claiming runs
    for r, (_, _, size) in list(cores.items()):
        if size < 4:
            label[label == r] = -1
            del cores[r]

    def fits(a, core):
        S, E, _ = core
        s_ok = a[1] >= S - tol and (a[3] or a[1] <= S + tol)
        e_ok = a[2] <= E + tol and (a[4] or a[2] >= E - tol)
        return s_ok and e_ok

    todo = [i for i in range(n) if label[i] < 0]
    while todo:
        rest, grew = [], False
        for i in todo:
            best = None
            for j in neighbours(i, both=True):
                r = label[j]
                if r >= 0 and r in cores and fits(runs[i], cores[r]):
                    ov = min(runs[i][2], cores[r][1]) - max(runs[i][1], cores[r][0])
                    if best is None or ov > best[0]:
                        best = (ov, r)
            if best is None:
                rest.append(i)
            else:
                label[i] = best[1]
                grew = True
        todo = rest
        if not grew:
            break

    def lenient(a, b):
        s_ok = abs(a[1] - b[1]) <= tol or a[3] or b[3]
        e_ok = abs(a[2] - b[2]) <= tol or a[4] or b[4]
        return s_ok and e_ok and min(a[2], b[2]) - max(a[1], b[1]) >= 0.5 * min(a[2] - a[1], b[2] - b[1])

    left = set(todo)
    for i in todo:
        for j in neighbours(i):
            if j in left and lenient(runs[i], runs[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    for i in todo:
        label[i] = n + find(i)  # separate id space from the cores
    comps = []
    for r in np.unique(label):
        m = runs[label == r]
        if len(m) < min_area:
            continue
        mask = np.zeros(h * w, bool)
        mask[m[:, 0]] = True
        if r in cores:
            comps.append([mask.reshape(h, w), cores[r][0], cores[r][1], False, False])
            continue
        s_unc, e_unc = m[m[:, 3] == 0, 1], m[m[:, 4] == 0, 2]
        few = max(3, 0.2 * len(m))
        start = int(np.median(s_unc)) if len(s_unc) >= few else int(m[:, 1].min())
        end = int(np.median(e_unc)) if len(e_unc) >= few else int(m[:, 2].max())
        comps.append([mask.reshape(h, w), start, end, len(s_unc) < few, len(e_unc) < few])
    comps.sort(key=lambda c: (c[1], c[2]))
    # A target does not appear or vanish in one frame everywhere (compression smears it over a few), so
    # one target can come out as touching cores whose times differ by a little more than tol.
    k3 = np.ones((3, 3), np.uint8)
    loose = int(2.5 * tol)
    merged = True
    while merged:
        merged = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i], comps[j]
                if a is None or b is None or a[3] or a[4] or b[3] or b[4]:
                    continue
                if abs(a[1] - b[1]) <= loose and abs(a[2] - b[2]) <= loose and (
                        cv2.dilate(a[0].astype(np.uint8), k3).astype(bool) & b[0]).any():
                    big = a if a[0].sum() >= b[0].sum() else b
                    comps[i] = [a[0] | b[0], big[1], big[2], False, False]
                    comps[j] = None
                    merged = True
    comps = [c for c in comps if c is not None]
    # A target that is hit is often replaced by one that partly covers the same place. The pixels both
    # cover never see a gap (only the hit flash), so they form a third component that lives from the
    # first one's start to the second one's end. Give those pixels to both and drop the component.
    grown = [cv2.dilate(c[0].astype(np.uint8), k3) > 0 for c in comps]
    drop = set()
    for o, O in enumerate(comps):
        firsts = [i for i, X in enumerate(comps) if i != o and abs(X[1] - O[1]) <= tol and X[2] < O[2] - tol
                  and (grown[i] & O[0]).any()]
        seconds = [j for j, Y in enumerate(comps) if j != o and abs(Y[2] - O[2]) <= tol and Y[1] > O[1] + tol
                   and (grown[j] & O[0]).any()]
        pair = [(i, j) for i in firsts for j in seconds if -tol <= comps[j][1] - comps[i][2] <= handover]
        if pair:
            i, j = pair[0]
            comps[i][0] = comps[i][0] | O[0]
            comps[j][0] = comps[j][0] | O[0]
            drop.add(o)
    comps = [c for o, c in enumerate(comps) if o not in drop]
    comps.sort(key=lambda c: (c[1], c[2]))
    # A target hidden for a while (arm swing, out of view) comes back as a second component in the same
    # place: nobody saw the first one vanish or the second one appear. Join those.
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(comps):
            if a is None or not a[4]:
                continue
            for j in range(i + 1, len(comps)):
                b = comps[j]
                if b is None or not b[3] or b[1] < a[2] or b[1] - a[2] > bridge:
                    continue
                inter = np.count_nonzero(a[0] & b[0])
                if inter >= 0.7 * min(np.count_nonzero(a[0]), np.count_nonzero(b[0])):
                    comps[i] = a = [a[0] | b[0], a[1], b[2], a[3], b[4]]
                    comps[j] = None
                    merged = True
                    if not a[4]:
                        break
    out = [(c[0], c[1], c[2], c[3], c[4] or c[2] >= n_frames) for c in comps
           if c is not None and c[2] - c[1] >= min_frames]
    out.sort(key=lambda t: (t[1], t[2]))
    return out


def finish_target(tg: Target, pano: Pano, P: np.ndarray, N: np.ndarray, S: np.ndarray, coarse: np.ndarray):
    """Set silhouette, appearance, centre and radius from full-resolution sums inside tg.box.

    P: summed target-colour presence, N: frames observed, S: summed presence * intensity,
    coarse: low-resolution mask of the target from segmentation, resampled to the box."""
    frac = np.where(N >= 2, P / np.maximum(N, 1), 0)
    # the target is not in its normal colour in every frame of its life (flashes, compression smear):
    # scale by how often its core was
    core = frac[coarse & (N >= 2)]
    q = max(float(np.percentile(core, 90)) if core.size else 1.0, 0.1)
    soft = np.clip(frac / q, 0, 1).astype(np.float32)
    alpha = soft > 0.5
    # keep the main blob only (stray pixels of neighbours don't belong)
    n, lab, st, _ = cv2.connectedComponentsWithStats(alpha.astype(np.uint8))
    if n > 2:
        alpha = lab == (1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))
    alpha = cv2.morphologyEx(alpha.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    near = cv2.dilate(alpha.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    tg.alpha = alpha
    tg.soft = np.where(near, soft, 0).astype(np.float32)
    tg.img = np.where(P > 0.5, S / np.maximum(P, 1e-6), np.nan).astype(np.float32)
    u0, v0, u1, v1 = tg.box
    vv, uu = np.nonzero(alpha)
    if len(vv) == 0:
        tg.dir, tg.radius = None, 0.0
        return
    yaw = pano.yaw0 + (uu + u0) / pano.res
    pit = pano.pit0 + (vv + v0) / pano.res
    wgt = np.cos(pit)  # solid angle of an equirectangular pixel
    d = np.stack([np.cos(pit) * np.sin(yaw), np.sin(pit), np.cos(pit) * np.cos(yaw)], 1)
    c = (d * wgt[:, None]).sum(0)
    tg.dir = c / np.linalg.norm(c)
    tg.radius = float(np.sqrt(wgt.sum() / pano.res**2 / np.pi))


FIELDS = ("id", "start", "end", "start_censored", "end_censored", "box", "alpha", "soft", "img", "dir", "radius")


def save(path, pano: Pano, targets: list[Target]):
    with open(path, "wb") as fh:
        pickle.dump({"pano": (pano.yaw0, pano.pit0, pano.res, pano.w, pano.h),
                     "targets": [{k: getattr(t, k) for k in FIELDS} for t in targets]}, fh)


def load(path) -> tuple[Pano, list[Target]]:
    with open(path, "rb") as fh:
        z = pickle.load(fh)
    return Pano(*z["pano"]), [Target(**t) for t in z["targets"]]
