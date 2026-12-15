"""Synthetic aim-trainer video with exact ground truth, for measuring vrot's accuracy.

Ray-casts a Minecraft-like room (flat-shaded pink blocks with soft corner shading, pillars, a ledge)
from a camera that only rotates, with orange target cubes that vanish when "hit", a vignette, a HUD
(including target-coloured text and a click indicator) and a swinging arm. The camera follows simulated
flicks on a mouse-count lattice. Frames are rendered at 1080p, scaled to 720p and encoded with x264
at a low bitrate, like a re-uploaded screen recording.

usage: uv run python tools/synth.py OUTDIR [--seconds 30] [--fov 83.4] [--bitrate 1200k] [--seed 1]
writes OUTDIR/synth.mp4, OUTDIR/master.mkv (lossless) and OUTDIR/truth.npz (yaw_deg, pitch_deg, fov, clicks, targets, lmb_box, ...)
"""

import argparse
import subprocess
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

RW, RH = 1920, 1080  # render size
OW, OH = 1280, 720  # output size
FPS = 60
TICK = 3  # frames per game tick

ROOM_LO = np.array([-9.0, -6.0, -9.0])
ROOM_HI = np.array([9.0, 1.62, 9.0])
PILLARS = [  # static boxes (lo, hi): corner pillars and a ledge under the ceiling
    ((-9, -6, 8), (-8, 1.62, 9)), ((8, -6, 8), (9, 1.62, 9)), ((-9, -6, -9), (-8, 1.62, -8)), ((8, -6, -9), (9, 1.62, -8)),
    ((-9, -6, 8), (9, -5, 9)), ((-9, -6, -9), (-8, -5, 9)), ((8, -6, -9), (9, -5, 9)), ((-9, -6, -9), (9, -5, -8)),
    ((-9, 0.62, 8), (9, 1.62, 9)), ((-9, 0.62, -9), (-8, 1.62, 9)), ((8, 0.62, -9), (9, 1.62, 9)),
]
DARK_BLOCKS = {(-6, -4, 9), (-5, -3, 9), (5, -4, 9), (-10, -3, 2), (9, -3, -3)}  # blocks with darker texture
WALL = np.array([105, 75, 150], np.float32)  # BGR
ORANGE = np.array([20, 165, 240], np.float32)
WHITE = np.array([215, 215, 215], np.float32)
CUBE = 1.0
PANELS = ((0, 548, 664, 640), (1030, 244, 1280, 402), (8, 8, 200, 200))  # in output pixels


def cam2world(yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])  # Rx(-pitch)
    return ry @ rx


def simulate(seconds, seed, q):
    """Flick simulation -> per-frame yaw/pitch (deg, multiples of q), clicks, targets, flash frames.

    Each click is handled on the next game tick; if the view ray is inside a cube then, the cube turns
    white `lag` frames later for one frame and is gone after that, all cubes flash white for a tick, and
    a replacement spawns."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    yaw, pit = np.zeros(n), np.zeros(n)
    targets, pending, clicks, flashes = [], [], [], []
    lag = 4
    half = np.degrees(np.arctan(CUBE / 2 / 7.0))

    def spawn(t):
        live = [g["c"] for g in targets if g["end"] > t]
        for _ in range(500):
            c = np.array([rng.uniform(-4.5, 4.5), rng.uniform(-3.6, 0.4), 7.0])
            if all(np.abs(c[:2] - e[:2]).max() > CUBE * 1.02 for e in live):
                break
        targets.append({"c": c, "start": t, "end": n, "hit": -1})

    def inside(c, y, p):  # does the view ray hit the cube?
        d = cam2world(np.radians(y), np.radians(p))[:, 2]
        with np.errstate(divide="ignore"):
            t0, t1 = (c - CUBE / 2) / d, (c + CUBE / 2) / d
        return np.minimum(t0, t1).max() <= np.maximum(t0, t1).min() and np.maximum(t0, t1).min() > 0

    for _ in range(3):
        spawn(0)
    state = {"f": 0, "cur": np.zeros(2)}

    def put(pos):
        state["f"] += 1
        f = state["f"]
        if f < n:
            yaw[f], pit[f] = np.round(pos[0] / q) * q, np.round(pos[1] / q) * q

    def resolve():
        for item in sorted(pending, key=lambda it: it[1]):
            click, attack, _ = item
            if attack > min(state["f"], n - 1):
                continue
            pending.remove(item)
            hit = next((g for g in targets if g["start"] <= attack < g["end"] and inside(g["c"], yaw[attack], pit[attack])), None)
            clicks.append((click, attack, hit is not None))
            if hit is not None:
                h = min(n - 1, attack + lag + int(rng.integers(0, 2)))
                hit["end"], hit["hit"] = h + 1, click
                flashes.append(h)
                spawn(h + 1)

    for _ in range(30):
        put(state["cur"])
    while state["f"] < n - 40:
        resolve()
        f, cur = state["f"], state["cur"]
        busy = {id(it[2]) for it in pending}
        cands = [g for g in targets if g["start"] <= f and g["end"] == n and id(g) not in busy]
        if not cands:
            put(cur)
            continue
        tg = cands[rng.integers(len(cands))]
        c = tg["c"]
        centre = np.array([np.degrees(np.arctan2(c[0], c[2])), np.degrees(np.arctan2(c[1], np.hypot(c[0], c[2])))])
        aim = centre + rng.normal(0, half * (1.4 if rng.random() < 0.08 else 0.38), 2)
        dist = np.hypot(*(aim - cur))
        dur = int(np.clip(round((0.085 + 0.0042 * dist + rng.normal(0, 0.012)) * FPS), 4, 20))
        mid = cur + (aim - cur) * (1 + rng.normal(0, 0.05))  # over- or undershoot, then a short correction
        for k in range(1, dur + 1):
            tau = k / dur
            put(cur + (mid - cur) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5))
        corr = int(rng.integers(2, 5))
        for k in range(1, corr + 1):
            put(mid + (aim - mid) * (k / corr))
        cur = aim
        for _ in range(int(rng.integers(0, 4))):
            cur = cur + rng.normal(0, 0.02, 2)
            put(cur)
        state["cur"] = cur
        click = state["f"]
        pending.append((click, -(-click // TICK) * TICK, tg))
        put(cur)
    while state["f"] < n - 1:
        put(state["cur"])
    resolve()
    return yaw, pit, sorted(clicks), targets, flashes


def vignette(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((x - (w - 1) / 2) / (w / 2), (y - (h - 1) / 2) / (h / 2)) / np.sqrt(2)
    return (1.08 - 0.5 * r**2.2).astype(np.float32)


def hash01(a, b, c):
    h = (a.astype(np.int64) * 73856093) ^ (b.astype(np.int64) * 19349663) ^ (c.astype(np.int64) * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def render_scene(C, f, cubes):
    """cubes: [(center, colour)]. Returns float32 BGR (RH, RW, 3) before vignette/HUD."""
    x = (np.arange(RW, dtype=np.float32) - (RW - 1) / 2) / f
    y = (np.arange(RH, dtype=np.float32) - (RH - 1) / 2) / f
    X, Y = np.meshgrid(x, y)
    C = C.astype(np.float32)
    d = np.stack([C[i, 0] * X + C[i, 1] * Y + C[i, 2] for i in range(3)], -1)  # (H, W, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
    # room: exit distance
    tb = np.where(d > 0, ROOM_HI.astype(np.float32) * inv, ROOM_LO.astype(np.float32) * inv)
    axis = tb.argmin(-1)
    t = tb.min(-1)
    obj = np.zeros((RH, RW), np.int16)  # 0 wall, 1 static box, 2+ cube index
    boxes = [(np.array(lo, np.float32), np.array(hi, np.float32), 1) for lo, hi in PILLARS]
    boxes += [(c.astype(np.float32) - CUBE / 2, c.astype(np.float32) + CUBE / 2, 2 + i) for i, (c, _) in enumerate(cubes)]
    for lo, hi, oid in boxes:
        corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        cc = corners @ C  # world -> camera (C is orthonormal)
        if (cc[:, 2] <= 0.05).all():
            continue
        if (cc[:, 2] > 0.05).all():
            px = f * cc[:, 0] / cc[:, 2] + (RW - 1) / 2
            py = f * cc[:, 1] / cc[:, 2] + (RH - 1) / 2
            x0, x1 = int(max(0, np.floor(px.min()) - 1)), int(min(RW, np.ceil(px.max()) + 2))
            y0, y1 = int(max(0, np.floor(py.min()) - 1)), int(min(RH, np.ceil(py.max()) + 2))
        else:
            x0, y0, x1, y1 = 0, 0, RW, RH
        if x0 >= x1 or y0 >= y1:
            continue
        iv = inv[y0:y1, x0:x1]
        ta, tb2 = lo * iv, hi * iv
        tn, tf = np.minimum(ta, tb2), np.maximum(ta, tb2)
        tmin, ax = tn.max(-1), tn.argmax(-1)
        hit = (tf.min(-1) >= tmin) & (tmin > 1e-4) & (tmin < t[y0:y1, x0:x1])
        t[y0:y1, x0:x1][hit] = tmin[hit]
        axis[y0:y1, x0:x1][hit] = ax[hit]
        obj[y0:y1, x0:x1][hit] = oid
    p = d * t[..., None]
    onaxis = np.arange(3) == axis[..., None]
    # Minecraft's fixed face shading: top 1.0, bottom 0.5, z faces 0.8, x faces 0.6. A ray travelling
    # down (+y) sees a top face (floor, top of a box), one travelling up a bottom face.
    light = np.where(axis == 0, 0.6, np.where(axis == 2, 0.8, np.where(d[..., 1] > 0, 1.0, 0.5))).astype(np.float32)
    # soft corner shading: distance to the nearest other surface
    dist = np.full((RH, RW), 9.0, np.float32)
    for j in range(3):
        dj = np.minimum(np.abs(p[..., j] - ROOM_LO[j]), np.abs(ROOM_HI[j] - p[..., j]))
        dist = np.minimum(dist, np.where(axis == j, 9.0, dj))
    wall = obj == 0
    for lo, hi, _ in boxes[: len(PILLARS)]:
        qd = np.maximum(np.maximum(lo - p, p - hi), 0)
        db = np.sqrt((qd * qd).sum(-1))
        dist = np.where(wall & (db > 1e-3), np.minimum(dist, db), dist)
    ao = np.where(obj >= 2, 1.0, 1 - 0.32 * np.exp(-dist / 0.42))
    # texture: 16 texels per block, a few percent of brightness noise; a few darker blocks
    blk = np.floor(p + 1e-3 * np.sign(d) * onaxis).astype(np.int32)  # the block behind the face
    tex = np.where(onaxis, blk * 16, np.floor(p * 16).astype(np.int32))
    noise = 1 + 0.05 * (hash01(tex[..., 0], tex[..., 1], tex[..., 2]) - 0.5)
    dark = np.zeros((RH, RW), bool)
    for bx, by, bz in DARK_BLOCKS:
        dark |= (blk[..., 0] == bx) & (blk[..., 1] == by) & (blk[..., 2] == bz)
    shade = light * ao * noise * np.where(dark & wall, 0.86, 1.0)
    img = WALL[None, None] * shade[..., None]
    for i, (c, col) in enumerate(cubes):
        m = obj == 2 + i
        if m.any():
            img[m] = col[None] * (light[m] * noise[m])[:, None]
    return img


def draw_hud(img, frame, score, click_age, n):
    """Screen-fixed overlays at render size, drawn into the uint8 image."""
    s = RW / 1280
    P = lambda v: int(round(v * s))
    font = cv2.FONT_HERSHEY_SIMPLEX
    # keystroke overlay: boxes + letters; LMB box lights up on click and fades
    for ch, x, y in (("W", 100, 50), ("A", 62, 90), ("S", 100, 90), ("D", 138, 90)):
        cv2.putText(img, ch, (P(x), P(y)), font, 0.6 * s, (240, 240, 240), max(1, P(2)), cv2.LINE_AA)
    lit = max(0.0, 1 - click_age / 8.0) if click_age is not None else 0.0
    cv2.rectangle(img, (P(55), P(142)), (P(95), P(163)), tuple([60 + 180 * lit] * 3), -1)
    cv2.rectangle(img, (P(105), P(142)), (P(145), P(163)), (60, 60, 60), -1)
    # scoreboard and chat text
    cv2.putText(img, "EU Practice", (P(1085), P(262)), font, 0.62 * s, (255, 90, 235), max(1, P(2)), cv2.LINE_AA)
    cv2.putText(img, "Static Clicking", (P(1036), P(296)), font, 0.6 * s, (245, 245, 245), max(1, P(2)), cv2.LINE_AA)
    cv2.putText(img, "Difficulty: Normal", (P(1050), P(320)), font, 0.5 * s, (245, 245, 245), max(1, P(1)), cv2.LINE_AA)
    cv2.putText(img, "Best: 1234.56", (P(1050), P(344)), font, 0.5 * s, (255, 110, 240), max(1, P(1)), cv2.LINE_AA)
    for i, line in enumerate(("Steve: ggs", "Alex: that was close, one more round", "Villager: hmm", "Steve: gg")):
        cv2.putText(img, line, (P(8), P(566 + 18 * i)), font, 0.5 * s, (235, 235, 235), max(1, P(1)), cv2.LINE_AA)
    # score line: yellow (target-coloured!) label, changing digits, timer
    cv2.putText(img, "Score:", (P(472), P(590)), font, 0.55 * s, (40, 200, 235), max(1, P(2)), cv2.LINE_AA)
    cv2.putText(img, f"{score:7.2f}", (P(542), P(590)), font, 0.55 * s, (235, 90, 200), max(1, P(2)), cv2.LINE_AA)
    cv2.putText(img, f"| 00:{max(0, (n - frame) // FPS):02d} | Reset", (P(632), P(590)), font, 0.55 * s, (40, 200, 235),
                max(1, P(2)), cv2.LINE_AA)
    # hotbar, hearts
    cv2.rectangle(img, (P(458), P(676)), (P(822), P(718)), (70, 70, 70), -1)
    for i in range(9):
        cv2.rectangle(img, (P(462 + 40 * i), P(680)), (P(498 + 40 * i), P(714)), (120, 120, 120), max(1, P(2)))
    for i in range(10):
        cv2.circle(img, (P(466 + 16 * i), P(652)), P(6), (40, 40, 235), -1, cv2.LINE_AA)
    # crosshair
    cx, cy = RW // 2, RH // 2
    cv2.line(img, (cx - P(8), cy), (cx + P(8), cy), (225, 225, 225), max(1, P(2)))
    cv2.line(img, (cx, cy - P(8)), (cx, cy + P(8)), (225, 225, 225), max(1, P(2)))


def draw_arm(img, swing):
    """A light-grey arm from the bottom-right corner; swing in [0, 1) moves it towards the centre."""
    s = RW / 1280
    a = np.sin(np.pi * swing) if swing is not None else 0.0
    tip = np.array([980 - 330 * a, 600 - 190 * a]) * s
    base = np.array([1330, 800]) * s
    dirv = (base - tip) / np.linalg.norm(base - tip)
    nrm = np.array([-dirv[1], dirv[0]]) * 62 * s
    quad = np.array([tip - nrm, tip + nrm, base + nrm, base - nrm]).astype(np.int32)
    cv2.fillConvexPoly(img, quad, (228, 228, 228), cv2.LINE_AA)
    cv2.fillConvexPoly(img, np.array([tip + nrm * 0.2, tip + nrm, base + nrm, base + nrm * 0.2]).astype(np.int32),
                       (196, 196, 196), cv2.LINE_AA)


_S = {}


def _render_chunk(args):
    frames, f, yaw, pit, tinfo, flashes, clicks, vig, n = args
    out = []
    flash = set()
    for h in flashes:
        flash.update(range(h, h + TICK))
    cl = np.array([c[0] for c in clicks])
    hits = np.array([c[0] for c in clicks if c[2]])
    for t in frames:
        C = cam2world(np.radians(yaw[t]), np.radians(pit[t]))
        cubes = [(np.array(c), WHITE if t in flash else ORANGE) for c, s, e in tinfo if s <= t < e]
        img = render_scene(C, f, cubes) * vig[..., None]
        for (x0, y0, x1, y1) in PANELS:  # translucent HUD backgrounds
            img[y0 * RH // OH:y1 * RH // OH, x0 * RW // OW:x1 * RW // OW] *= 0.62
        img = np.clip(img, 0, 255).astype(np.uint8)
        past = cl[cl <= t]
        age = (t - past[-1]) if len(past) else None
        attack = (-(-past[-1] // TICK) * TICK) if len(past) else None
        swing = None
        if attack is not None and 0 <= t - attack < 6 * TICK:
            swing = (t - attack) / (6 * TICK)
        draw_arm(img, swing)
        draw_hud(img, t, 9.31 * int((hits <= t).sum()) + 0.01 * (t % 97), age, n)
        small = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_AREA)
        out.append(small)
    return frames[0], np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fov", type=float, default=83.4, help="vertical FOV in degrees")
    ap.add_argument("--lattice", type=float, default=0.0432, help="degrees per mouse count")
    ap.add_argument("--bitrate", default="1200k")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    yaw, pit, clicks, targets, flashes = simulate(args.seconds, args.seed, args.lattice)
    n = len(yaw)
    f = (RH / 2) / np.tan(np.radians(args.fov / 2))
    vig = vignette(RW, RH)
    tinfo = [(tuple(t["c"]), t["start"], t["end"]) for t in targets]
    chunks = [list(range(s, min(n, s + 12))) for s in range(0, n, 12)]
    jobs = [(c, f, yaw, pit, tinfo, flashes, clicks, vig, n) for c in chunks]
    # lossless master first, so other bitrates can be made without rendering again
    master = args.out / "master.mkv"
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264rgb", "-preset", "ultrafast", "-qp", "0", str(master)], stdin=subprocess.PIPE)
    with get_context("spawn").Pool(args.workers) as pool:
        for _, frames in pool.imap(_render_chunk, jobs):
            enc.stdin.write(frames.tobytes())
    enc.stdin.close()
    enc.wait()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(master), "-c:v", "libx264", "-preset", "medium", "-b:v", args.bitrate,
         "-maxrate", args.bitrate, "-bufsize", "2400k", "-pix_fmt", "yuv420p", str(args.out / "synth.mp4")], check=True)
    dirs = np.array([t["c"] / np.linalg.norm(t["c"]) for t in targets])
    np.savez(args.out / "truth.npz", yaw_deg=yaw, pitch_deg=pit, fov=args.fov, lattice=args.lattice,
             clicks=np.array([(c[0], c[1], int(c[2])) for c in clicks]),
             target_center=np.array([t["c"] for t in targets]), target_dir=dirs,
             target_start=np.array([t["start"] for t in targets]), target_end=np.array([t["end"] for t in targets]),
             target_hit_click=np.array([t["hit"] for t in targets]), flashes=np.array(flashes),
             lmb_box=np.array([55, 142, 95, 163]), cube=CUBE)
    print(f"{n} frames, {len(targets)} targets, {len(clicks)} clicks, {sum(c[2] for c in clicks)} hits")


if __name__ == "__main__":
    main()
