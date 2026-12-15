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


def sensitivity_percent(step_deg: float) -> float:
    """Minecraft sensitivity (as shown on the slider, 0-200 %) for a mouse step in degrees."""
    return float(((step_deg / 1.2) ** (1 / 3) - 0.2) / 0.6 * 200)
