#!/usr/bin/env python3
"""
trajectory_tools.py -- bridge between flight data, the motion cueing and the video.

World frame: x forward (initial heading), y left, z up (right-handed), z=0 ground.
Body frame : x nose, y left wing, z up.   Euler = ZYX (roll, pitch, yaw), R_wb = Rz Ry Rx.
Positive pitch = nose DOWN (right-hand rule), as in the platform code.

INPUTS CSV  (what flight_player / the cueing eat):  t,fx,fy,fz,p,q,r
    f* specific force [m/s^2] (accelerometer convention, fz ~ +9.81 at rest),
    p,q,r body rates [rad/s].
POSE CSV    (typical simulator / flight-log output):  t,x,y,z,roll,pitch,yaw
    metres, radians (use --deg for degrees).

    python3 trajectory_tools.py pose2inputs flight_pose.csv flight_inputs.csv [--deg] [--smooth 0.5]
        -> converts position+attitude over time into the inputs CSV (finite differences
           after smoothing: noisy positions give noisy accelerations, raise --smooth)
"""
import argparse
import csv
import numpy as np

G = 9.80665


# ── rotations ─────────────────────────────────────────────────────────────────
def euler_to_R(a):
    rx, ry, rz = a
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return np.array([[cy*cz, -cx*sz + sx*sy*cz,  sx*sz + cx*sy*cz],
                     [cy*sz,  cx*cz + sx*sy*sz, -sx*cz + cx*sy*sz],
                     [-sy,    sx*cy,             cx*cy]])


def R_to_euler(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)),
                     np.arctan2(R[1, 0], R[0, 0])])


def rot_exp(phi):
    th = np.linalg.norm(phi)
    if th < 1e-12:
        return np.eye(3)
    k = phi / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rot_log(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return 0.5 * v if th < 1e-6 else v * th / (2 * np.sin(th))


def _smooth(x, n, odd=False):
    """Moving average.  odd=True pads by point-reflection so a ramp stays a ramp
    (use for positions; constant padding would fake a sudden stop at the ends)."""
    if n <= 1:
        return x
    k = np.ones(n) / n
    kw = dict(mode="reflect", reflect_type="odd") if odd else dict(mode="edge")
    pad = np.pad(x, ((n // 2, n - 1 - n // 2), (0, 0)), **kw)
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], axis=1)


# ── inputs CSV  ->  trajectory ────────────────────────────────────────────────
def integrate_inputs(t, f, w, rate=100.0, ground=True):
    """Rebuild attitude/position/velocity from specific force + body rates.
    Starts level, heading 0, at the origin on the ground.  Dead reckoning:
    fine for a minute or two of synthetic data, it drifts on long real logs
    (then give the video a POSE CSV instead)."""
    t = np.asarray(t, float)
    grid = np.arange(t[0], t[-1], 1.0 / rate)
    F = np.stack([np.interp(grid, t, f[:, k]) for k in range(3)], 1)
    W = np.stack([np.interp(grid, t, w[:, k]) for k in range(3)], 1)
    n, dt = len(grid), 1.0 / rate
    R = np.eye(3); v = np.zeros(3); p = np.zeros(3)
    Rs, ps, vs = np.zeros((n, 3, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    g_vec = np.array([0.0, 0.0, -G])
    for k in range(n):
        Rs[k], ps[k], vs[k] = R, p, v
        a = R @ F[k] + g_vec
        if ground and p[2] <= 0.0 and a[2] <= 0.0:       # wheels on the runway
            a[2] = 0.0; v[2] = 0.0
        R = R @ rot_exp(W[k] * dt)
        v = v + a * dt
        p = p + v * dt
        if ground and p[2] < 0.0:
            p[2] = 0.0
    return dict(t=grid - grid[0], pos=ps, vel=vs, R=Rs)


# ── pose CSV  ->  trajectory / inputs ────────────────────────────────────────
def trajectory_from_pose(t, pos, euler, rate=100.0):
    t = np.asarray(t, float)
    grid = np.arange(t[0], t[-1], 1.0 / rate)
    P = np.stack([np.interp(grid, t, pos[:, k]) for k in range(3)], 1)
    E = np.stack([np.interp(grid, t, np.unwrap(euler[:, k])) for k in range(3)], 1)
    Rs = np.array([euler_to_R(e) for e in E])
    return dict(t=grid - grid[0], pos=P, vel=np.gradient(P, 1.0 / rate, axis=0), R=Rs)


def pose_to_inputs(t, pos, euler, smooth_s=0.5):
    """Position(t) + Euler angles(t)  ->  body specific force and body rates."""
    t = np.asarray(t, float); dt = float(np.median(np.diff(t)))
    n = max(1, int(round(smooth_s / dt)) | 1)
    P = _smooth(np.asarray(pos, float), n, odd=True)
    a = np.gradient(np.gradient(P, t, axis=0), t, axis=0)
    Rs = np.array([euler_to_R(e) for e in euler])
    f = np.array([Rs[k].T @ (a[k] + np.array([0, 0, G])) for k in range(len(t))])
    w = np.zeros_like(f)
    for k in range(1, len(t) - 1):
        w[k] = 0.5 * (rot_log(Rs[k - 1].T @ Rs[k]) / (t[k] - t[k - 1]) +
                      rot_log(Rs[k].T @ Rs[k + 1]) / (t[k + 1] - t[k]))
    w[0], w[-1] = w[1], w[-2]
    return f, _smooth(w, max(1, n // 2) | 1)


# ── CSV helpers ───────────────────────────────────────────────────────────────
def read_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows, list(rows[0].keys())


def load_trajectory_any(path, deg=False):
    """Returns dict(t,pos,vel,R) from an INPUTS csv or a POSE csv."""
    rows, cols = read_csv(path)
    col = lambda names: np.array([[float(r[c]) for c in names] for r in rows])
    t = col(["t"])[:, 0]
    if {"x", "y", "z", "roll", "pitch", "yaw"} <= set(cols):
        pos = col(["x", "y", "z"]); eul = col(["roll", "pitch", "yaw"])
        return trajectory_from_pose(t, pos, np.radians(eul) if deg else eul)
    if {"fx", "fy", "fz", "p", "q", "r"} <= set(cols):
        return integrate_inputs(t, col(["fx", "fy", "fz"]), col(["p", "q", "r"]))
    raise ValueError(f"{path}: need t,fx,fy,fz,p,q,r  or  t,x,y,z,roll,pitch,yaw")


# ── consistent demo flight (pose first, inputs derived) ──────────────────────
def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def demo_pose(duration=85.0, rate=20.0):
    """Takeoff roll -> rotation -> climb -> level-off -> 25 deg coordinated right turn.
    Returns t, pos (N,3), euler (N,3 : roll,pitch,yaw) [rad]."""
    t = np.arange(0.0, duration, 1.0 / rate); dt = 1.0 / rate
    # speed: 2.5 m/s^2 from t=5, easing to cruise 70 m/s
    acc = np.where(t < 5, 0.0, np.where(t < 22, 2.5, 2.5 * (1 - _smoothstep((t - 22) / 25.0))))
    v = np.cumsum(acc) * dt
    theta_up = np.radians(12.0) * (_smoothstep((t - 22) / 5.0) - _smoothstep((t - 45) / 7.0))
    bank = np.radians(25.0) * (_smoothstep((t - 58) / 5.0) - _smoothstep((t - 75) / 5.0))
    gamma = np.zeros_like(t); psi = np.zeros_like(t)
    pos = np.zeros((len(t), 3))
    for k in range(1, len(t)):
        airborne = t[k] > 26.0
        gamma[k] = gamma[k - 1] + (theta_up[k] - gamma[k - 1]) * dt / 1.5 if airborne else 0.0
        psi[k] = psi[k - 1] - G * np.tan(bank[k]) / max(v[k], 20.0) * dt if v[k] > 1 else 0.0
        pos[k, 0] = pos[k - 1, 0] + v[k] * np.cos(gamma[k]) * np.cos(psi[k]) * dt
        pos[k, 1] = pos[k - 1, 1] + v[k] * np.cos(gamma[k]) * np.sin(psi[k]) * dt
        pos[k, 2] = max(0.0, pos[k - 1, 2] + (v[k] * np.sin(gamma[k]) * dt if airborne else 0.0))
    eul = np.stack([bank, -theta_up, psi], axis=1)
    return t, pos, eul


def write_csv(path, header, t, *cols):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(header)
        data = np.hstack([t[:, None]] + [c for c in cols])
        for row in data:
            wr.writerow([f"{row[0]:.3f}"] + [f"{v:.6f}" for v in row[1:]])


def _main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pose2inputs"); p.add_argument("src"); p.add_argument("dst")
    p.add_argument("--deg", action="store_true"); p.add_argument("--smooth", type=float, default=0.5)
    d = sub.add_parser("demo", help="write a consistent demo flight: <prefix>.csv (inputs) + <prefix>_pose.csv")
    d.add_argument("prefix", nargs="?", default="demo_flight")
    a = ap.parse_args()
    if a.cmd == "demo":
        t, pos, eul = demo_pose()
        write_csv(a.prefix + "_pose.csv", ["t", "x", "y", "z", "roll", "pitch", "yaw"], t, pos, eul)
        f, w = pose_to_inputs(t, pos, eul, smooth_s=0.6)
        write_csv(a.prefix + ".csv", ["t", "fx", "fy", "fz", "p", "q", "r"], t, f, w)
        print(f"wrote {a.prefix}.csv and {a.prefix}_pose.csv ({t[-1]:.0f} s)")
        return
    rows, cols = read_csv(a.src)
    col = lambda names: np.array([[float(r[c]) for c in names] for r in rows])
    t = col(["t"])[:, 0]; eul = col(["roll", "pitch", "yaw"])
    f, w = pose_to_inputs(t, col(["x", "y", "z"]), np.radians(eul) if a.deg else eul, a.smooth)
    with open(a.dst, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["t", "fx", "fy", "fz", "p", "q", "r"])
        for k in range(len(t)):
            wr.writerow([f"{t[k]:.3f}", *[f"{v:.5f}" for v in f[k]], *[f"{v:.6f}" for v in w[k]]])
    print("wrote", a.dst)


if __name__ == "__main__":
    _main()
