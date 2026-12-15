#!/usr/bin/env python3
"""Drive the Minecraft camera with exact relative mouse counts; log (time, cum_x, cum_y) after each move."""
import json, random, subprocess, sys, time, math
seed, out = int(sys.argv[1]), sys.argv[2]
rng = random.Random(seed)
x = subprocess.Popen(["xdotool", "-"], stdin=subprocess.PIPE, text=True)
log = []
cx = cy = 0
def move(dx, dy):
    global cx, cy
    if dx or dy:
        x.stdin.write(f"mousemove_relative -- {dx} {dy}\n"); x.stdin.flush()
        cx += dx; cy += dy
    log.append((time.time(), cx, cy))
def goto(tx, ty, steps, dt):
    sx, sy = cx, cy
    for k in range(1, steps + 1):
        tau = k / steps
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        t_next = time.time() + dt
        move(round(sx + (tx - sx) * s) - cx, round(sy + (ty - sy) * s) - cy)
        time.sleep(max(0, t_next - time.time()))
log.append((time.time(), 0, 0))
time.sleep(1.0)
holds = []
# phase A: stop and go
for i in range(int(sys.argv[3])):
    tx, ty = rng.randint(-200, 200), rng.randint(-120, 100)
    goto(tx, ty, rng.randint(5, 10), 0.012)
    t0 = time.time(); time.sleep(0.35)
    holds.append((t0, time.time(), cx, cy))
# phase B: continuous smooth motion for ~15 s
goto(0, 0, 10, 0.012); time.sleep(0.5)
tb = time.time()
while time.time() - tb < float(sys.argv[4]):
    t = time.time() - tb
    tx = round(150 * math.sin(2 * math.pi * 0.31 * t) + 60 * math.sin(2 * math.pi * 1.3 * t + 1))
    ty = round(70 * math.sin(2 * math.pi * 0.23 * t + 2) + 30 * math.sin(2 * math.pi * 1.7 * t))
    move(tx - cx, ty - cy)
    time.sleep(0.004)
goto(0, 0, 10, 0.012)
time.sleep(1.0)
log.append((time.time(), cx, cy))
x.stdin.close(); x.wait()
json.dump({"log": log, "holds": holds, "step_deg": 0.15}, open(out, "w"))
print("moves", len(log), "final", cx, cy)
