"""Find the mouse-count step in a yaw/pitch trajectory.

Minecraft turns the camera by a whole number of mouse counts times a fixed angle, so the true angles
lie on a lattice: step = 0.15 * 8 * (0.6 * sensitivity + 0.2)^3 degrees, sensitivity 0..1 (0.5 is the
slider's "100 %"). If the estimated angles are precise enough, their frame-to-frame changes cluster on
multiples of that step. Finding it is a check on the precision that needs no ground truth, and the
step tells the player's sensitivity.
"""

import numpy as np


def strength(d: np.ndarray, q) -> np.ndarray:
    """How well the values d sit on multiples of q (0 = not at all, 1 = exactly), for each q."""
    q = np.atleast_1d(q)
    out = np.empty(len(q))
    for i in range(0, len(q), 2000):
        out[i:i + 2000] = np.abs(np.exp(2j * np.pi * d[None, :] / q[i:i + 2000, None]).mean(1))
    return out


def find_step(yaw_deg, pitch_deg, lo=0.01, hi=0.6, min_move=0.02, max_move=3.0):
    """Returns (step_deg, strength, noise_level) or None if no step stands out.

    Uses frame-to-frame changes (slow systematic errors cancel in them) of moderate size: tiny ones sit
    on any lattice, large ones (fast flicks) are blurred and less precise."""
    d = np.concatenate([np.diff(yaw_deg), np.diff(pitch_deg)])
    d = d[(np.abs(d) > min_move) & (np.abs(d) < max_move)]
    if len(d) < 200:
        return None
    q = np.exp(np.arange(np.log(lo), np.log(hi), 2e-4))
    s = strength(d, q)
    noise = 1 / np.sqrt(len(d))
    if s.max() < max(8 * noise, 0.25):
        return None
    # the true step also lights up its fractions (q/2, q/3, ...): take the largest step that is nearly
    # as strong, and there the top of its peak (not the edge of the region above the threshold)
    ok = np.flatnonzero(s >= 0.85 * s.max())
    group = ok[ok >= ok[np.flatnonzero(np.diff(ok) > 1)[-1] + 1]] if (np.diff(ok) > 1).any() else ok
    best = q[group[s[group].argmax()]]
    fine = best * (1 + np.arange(-3e-3, 3e-3, 2e-6))
    sf = strength(d, fine)
    return float(fine[sf.argmax()]), float(sf.max()), float(noise)


SCALE_UNCERTAINTY = 0.0025  # how well the angular scale of a solution is known (docs/accuracy.md)


def describe(yaw_deg, pitch_deg):
    """Mouse step and Minecraft sensitivity with their uncertainties, as a dict for summary.json, or None.

    The step's own (statistical) error comes from how far the frame-to-frame changes are off whole
    multiples of it. On top of that every angle of a solution can be off by a common scale factor,
    which moves the step by the same factor; that part usually dominates."""
    found = find_step(yaw_deg, pitch_deg)
    if found is None:
        return None
    q, st, chance = found
    d = np.concatenate([np.diff(yaw_deg), np.diff(pitch_deg)])
    d = d[(np.abs(d) > 0.02) & (np.abs(d) < 3.0)]
    k = np.round(d / q)
    res = d - k * q
    res = res[np.abs(res) < 3 * 1.4826 * np.median(np.abs(res)) + 1e-9]  # changes that sit on the lattice
    se_stat = float(res.std() / np.sqrt(np.sum(k**2))) if np.sum(k**2) > 0 else 0.0
    se = float(np.hypot(se_stat, SCALE_UNCERTAINTY * q))
    slope = 200 / 0.6 / 3 / 1.2 * (q / 1.2) ** (-2 / 3)  # d sensitivity% / d step
    return {"step_deg": round(q, 5), "step_uncertainty_deg": round(se, 6), "strength": round(st, 3),
            "chance_level": round(chance, 3), "minecraft_sensitivity_percent": round(sensitivity_percent(q), 1),
            "sensitivity_uncertainty_percent": round(slope * se, 2),
            "note": "angle per mouse count, found as a lattice in the frame-to-frame changes; the uncertainty "
                    "includes 0.25 % for the angular scale of the solution"}


def sensitivity_percent(step_deg: float) -> float:
    """Minecraft sensitivity (as shown on the slider, 0-200 %) for a mouse step in degrees."""
    return float(((step_deg / 1.2) ** (1 / 3) - 0.2) / 0.6 * 200)


def detection_limit(yaw_deg, pitch_deg, yaw_sd, pitch_sd, k=2.0):
    """When no step was found: the step from which on one would have been found, as a dict, or None.

    With noise sd on a frame-to-frame change, a lattice of step q shows up with strength
    exp(-2 pi^2 sd^2 / q^2). The per-frame noise estimates are optimistic for frames in motion: on
    footage with a known step they predicted a stronger lattice than was seen, by a factor of 1.2 to
    2.5 in sd. k = 2 keeps the limit on the cautious side. So: a step above the limit would very likely
    have been found; the true step (and the sensitivity) is probably below it."""
    v, n = [], 0
    for a, sd in ((np.asarray(yaw_deg), np.asarray(yaw_sd)), (np.asarray(pitch_deg), np.asarray(pitch_sd))):
        d = np.diff(a)
        m = (np.abs(d) > 0.02) & (np.abs(d) < 3.0)
        v.append((sd[1:] ** 2 + sd[:-1] ** 2)[m])
    v = np.concatenate(v)
    v = v[np.isfinite(v)]
    if len(v) < 200:
        return None
    need = max(8 / np.sqrt(len(v)), 0.25)  # what find_step asks for
    q = np.exp(np.arange(np.log(0.005), np.log(1.0), 0.01))
    seen = np.array([np.exp(-2 * np.pi**2 * k * k * v / x**2).mean() for x in q])
    if not (seen >= need).any():
        return None
    lim = float(q[np.argmax(seen >= need)])
    return {"step_below_deg": round(lim, 4), "sensitivity_below_percent": round(max(0.0, sensitivity_percent(lim)), 0),
            "note": "no mouse step was found; one this large or larger would very likely have been"}
