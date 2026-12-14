"""Turn pairwise relative rotations into per-frame yaw/pitch (no-roll camera, like Minecraft's).

Camera axes: x right, y down, z forward. World axes match camera at yaw=pitch=0.
yaw > 0 turns right, pitch > 0 looks down (Minecraft's sign convention).
camera-to-world C(yaw, pitch) = Ry(yaw) @ Rx(-pitch); a pair measurement R_ab = C_b^T C_a.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def cam2world(yaw, pitch):
    return Rotation.from_euler("YX", np.stack([yaw, -pitch], -1)).as_matrix()


def chain(rotvecs: np.ndarray, pitch0: float = 0.0) -> np.ndarray:
    """Compose consecutive-frame rotations into full camera-to-world matrices (roll allowed)."""
    C = [cam2world(np.array(0.0), np.array(pitch0))]
    for rv in rotvecs:
        C.append(C[-1] @ Rotation.from_rotvec(rv).as_matrix().T)
    return np.array(C)


def yaw_pitch_from_C(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fwd = C[:, :, 2]
    yaw = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))
    pitch = np.arcsin(np.clip(fwd[:, 1], -1, 1))
    return yaw, pitch


def best_pitch0(rotvecs: np.ndarray) -> float:
    """Initial pitch that keeps the chained camera's roll closest to zero."""
    best = None
    for p0 in np.radians(np.arange(-80, 81, 2.5)):
        C = chain(rotvecs, p0)
        right = C[:, :, 0]
        roll = np.arcsin(np.clip(right[:, 1], -1, 1))  # right vector tilting down = roll
        score = np.mean(roll**2)
        if best is None or score < best[0]:
            best = (score, p0)
    return best[1]


def average(n: int, a: np.ndarray, b: np.ndarray, Rab: np.ndarray, weights: np.ndarray,
            x0: np.ndarray, smooth: float = 0.02, fixes: np.ndarray | None = None,
            fix_weight: float = 0.3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares yaw/pitch for all frames from relative rotations, optionally anchored by absolute
    fixes (rows t, yaw, pitch, score). Returns yaw, pitch, residual (rad) per pair."""
    K = len(a)
    if fixes is None or len(fixes) == 0:
        fixes = np.zeros((0, 4))
    ft = fixes[:, 0].astype(int)
    fw = fix_weight * fixes[:, 3]
    nf = len(fixes)
    RabT = np.transpose(Rab, (0, 2, 1))

    def res(x):
        yaw, pit = x[:n], x[n:]
        E = np.einsum("nji,njk->nik", cam2world(yaw[b], pit[b]), cam2world(yaw[a], pit[a])) @ RabT
        rv = Rotation.from_matrix(E).as_rotvec() * weights[:, None]
        sy = smooth * (yaw[:-2] - 2 * yaw[1:-1] + yaw[2:])
        sp = smooth * (pit[:-2] - 2 * pit[1:-1] + pit[2:])
        fy = fw * np.angle(np.exp(1j * (yaw[ft] - fixes[:, 1])))
        fp = fw * (pit[ft] - fixes[:, 2])
        anchor = [10 * yaw[0]] if nf == 0 else []
        return np.concatenate([rv.ravel(), sy, sp, fy, fp, anchor])

    S = lil_matrix((3 * K + 2 * (n - 2) + 2 * nf + (nf == 0), 2 * n), dtype=np.int8)
    for j in range(3):
        r = 3 * np.arange(K) + j
        for c in (a, b, n + a, n + b):
            S[r, c] = 1
    t = np.arange(n - 2)
    for k in range(3):
        S[3 * K + t, t + k] = 1
        S[3 * K + n - 2 + t, n + t + k] = 1
    base = 3 * K + 2 * (n - 2)
    S[base + np.arange(nf), ft] = 1
    S[base + nf + np.arange(nf), n + ft] = 1
    if nf == 0:
        S[base, 0] = 1
    r = least_squares(res, x0, jac_sparsity=S.tocsr(), loss="soft_l1", f_scale=np.radians(0.3), max_nfev=300)
    E = np.einsum("nji,njk->nik", cam2world(r.x[b], r.x[n + b]), cam2world(r.x[a], r.x[n + a])) @ RabT
    return r.x[:n], r.x[n:], Rotation.from_matrix(E).magnitude()
