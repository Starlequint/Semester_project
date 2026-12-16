#!/usr/bin/env python3
"""
attitude_fusion.py -- platform attitude from (a) gyro only, (b) wires only,
(c) Kalman filter fusing both.  Plus the calibration code for the IMU.
Pure numpy: runs offline on a recorded log and could later run online.

Conventions (same as geometry.py / FK):
  angles = (roll, pitch, yaw) = (rx, ry, rz) [rad], R = Rz(rz) Ry(ry) Rx(rx)
  platform frame  = frame of geometry.py;  IMU frame = LSM9DS1 chip axes
  v_platform = R_pi @ v_imu          (R_pi found by calibration)

Log file (.npz) written by attitude_record.py / attitude_simulate.py:
  imu_t [N]            s   perf_counter timestamps
  gyro_dps [N,3]       raw gyro, IMU frame, deg/s        (NO offsets removed)
  acc_ms2 [N,3]        raw accel, IMU frame, m/s^2       (gravity included)
  wire_t [M]           s   time the FK pose was seen by the recorder
  wire_ang [M,3]       rad (roll,pitch,yaw) from stewart_forward_kinematics
  tgt_t [K], tgt [K,6] commanded pose (x,y,z,roll,pitch,yaw) m/rad
  phase_t [P], phase_name [P]   phase markers (see default_sequence)
  truth_t, truth_ang   (simulation only)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field

import numpy as np

DEG = np.pi / 180.0
DPS = DEG
G0 = 9.80665


# ═════════════════════════════════════════════════════════════════════════════
# Maths helpers
# ═════════════════════════════════════════════════════════════════════════════
def euler_to_R(a) -> np.ndarray:
    rx, ry, rz = a
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return np.array([[cy*cz, -cx*sz + sx*sy*cz,  sx*sz + cx*sy*cz],
                     [cy*sz,  cx*cz + sx*sy*sz, -sx*cz + cx*sy*sz],
                     [-sy,    sx*cy,             cx*cy]])


def euler_rate_matrix(phi: float, theta: float) -> np.ndarray:
    """euler_dot = E @ omega_body   (ZYX / roll-pitch-yaw)."""
    sp, cp, ct, tt = np.sin(phi), np.cos(phi), np.cos(theta), np.tan(theta)
    return np.array([[1.0, sp * tt, cp * tt],
                     [0.0, cp,      -sp],
                     [0.0, sp / ct, cp / ct]])


def gravity_in_body(a, g=G0) -> np.ndarray:
    """Specific force an ideal accelerometer reads at rest at attitude a."""
    return g * euler_to_R(a).T @ np.array([0.0, 0.0, 1.0])


def tilt_from_accel(f, ) -> tuple:
    """roll, pitch from a static specific-force vector in the platform frame."""
    roll = np.arctan2(f[1], f[2])
    pitch = np.arctan2(-f[0], np.hypot(f[1], f[2]))
    return roll, pitch


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotation R (det=+1) minimising sum |R a_i - b_i|^2.  A,B: (n,3)."""
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    V = Vt.T
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(V @ U.T))])
    return V @ D @ U.T


def zoh(t_grid, ts, vals):
    idx = np.clip(np.searchsorted(ts, t_grid, side="right") - 1, 0, len(ts) - 1)
    return vals[idx]


# ═════════════════════════════════════════════════════════════════════════════
# Test sequence (shared by recorder and simulator)
# ═════════════════════════════════════════════════════════════════════════════
HOME_Z = 0.185        # auto_sequence.HOME


def default_sequence(amp_deg: float = 6.0):
    """List of phases.  kind: hold | sine | circle.  Angles in deg.
    Names matter: cal_* are used for calibration, step_*/home_*/end_home for
    static evaluation, sine_*/circle for dynamic evaluation."""
    A = amp_deg
    Ay = min(8.0, 1.33 * A)
    seq = [dict(name="cal_home", kind="hold", pose=(0, 0, 0), dur=10.0)]
    k = 0

    def home(dur=6.0):
        nonlocal k
        k += 1
        seq.append(dict(name=f"home_{k}", kind="hold", pose=(0, 0, 0), dur=dur))

    for ax, sgn in [(0, +1), (0, -1), (1, +1), (1, -1)]:
        p = [0, 0, 0]; p[ax] = sgn * A
        seq.append(dict(name=f"cal_{'roll' if ax == 0 else 'pitch'}{'+' if sgn > 0 else '-'}",
                        kind="hold", pose=tuple(p), dur=8.0))
        home()
    for ax, sgn in [(0, +1), (0, -1), (1, +1), (1, -1), (2, +1), (2, -1)]:
        p = [0, 0, 0]; p[ax] = sgn * (Ay if ax == 2 else A)
        seq.append(dict(name=f"step_{['roll', 'pitch', 'yaw'][ax]}{'+' if sgn > 0 else '-'}",
                        kind="hold", pose=tuple(p), dur=8.0))
        home()
    for nm, ax, f, a, cyc in [("sine_roll", 0, 0.25, 4.0, 4), ("sine_pitch", 1, 0.25, 4.0, 4),
                              ("sine_yaw", 2, 0.25, 5.0, 4), ("sine_roll_fast", 0, 0.6, 3.0, 6),
                              ("sine_pitch_fast", 1, 0.6, 3.0, 6)]:
        seq.append(dict(name=nm, kind="sine", axis=ax, freq=f, amp=a, dur=cyc / f))
        home()
    seq.append(dict(name="circle", kind="circle", freq=0.3, amp=4.0, dur=4 / 0.3))
    home()
    seq.append(dict(name="end_home", kind="hold", pose=(0, 0, 0), dur=20.0))
    return seq


def target_at(seq, t: float):
    """Commanded (roll,pitch,yaw) [rad] at time t since sequence start."""
    t0 = 0.0
    for ph in seq:
        if t < t0 + ph["dur"] or ph is seq[-1]:
            tau = t - t0
            if ph["kind"] == "hold":
                return np.array(ph["pose"]) * DEG
            if ph["kind"] == "sine":
                a = np.zeros(3); a[ph["axis"]] = ph["amp"] * DEG * np.sin(2 * np.pi * ph["freq"] * tau)
                return a
            if ph["kind"] == "circle":
                w = 2 * np.pi * ph["freq"] * tau
                return np.array([np.sin(w), 1 - np.cos(w), 0.0]) * ph["amp"] * DEG * np.array([1, 1, 0])
        t0 += ph["dur"]
    return np.zeros(3)


# ═════════════════════════════════════════════════════════════════════════════
# Log container
# ═════════════════════════════════════════════════════════════════════════════
class Run:
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=True)
        for k in d.files:
            setattr(self, k, d[k])
        self.has_truth = "truth_ang" in d.files
        self.t0 = float(self.imu_t[0])

    def phases(self):
        names = [str(n) for n in self.phase_name]
        ends = list(self.phase_t[1:]) + [float(self.imu_t[-1])]
        return [(n, float(a), float(b)) for n, a, b in zip(names, self.phase_t, ends)]

    def windows(self, prefix: str, settle: float = 3.5):
        return [(n, a + settle, b) for n, a, b in self.phases()
                if n.startswith(prefix) and b - a > settle + 1.0]

    def imu_mask(self, a, b):
        return (self.imu_t >= a) & (self.imu_t <= b)

    def wire_mask(self, a, b):
        return (self.wire_t >= a) & (self.wire_t <= b)


# ═════════════════════════════════════════════════════════════════════════════
# Calibration
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class ImuCalibration:
    gyro_bias_dps: list = field(default_factory=lambda: [0.0] * 3)     # IMU frame
    gyro_sigma_rads: float = 0.0       # per-sample std (rad/s), mean of axes
    imu_dt: float = 0.004              # median sample period
    accel_bias: list = field(default_factory=lambda: [0.0] * 3)        # IMU frame, m/s^2
    R_pi: list = field(default_factory=lambda: np.eye(3).tolist())     # IMU -> platform
    wire_sigma_rad: list = field(default_factory=lambda: [0.0005] * 3)
    wire_home_offset_rad: list = field(default_factory=lambda: [0.0] * 3)
    mount_fit_rms_deg: float = float("nan")
    gravity: float = G0

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    @staticmethod
    def load(path):
        with open(path) as fh:
            return ImuCalibration(**json.load(fh))


def calibrate(run: Run, verbose: bool = True) -> ImuCalibration:
    """Static calibration from the cal_* phases of a recorded run.
       1. cal_home      : gyro bias + noise, wire noise, accel mean at HOME
       2. cal_roll/pitch: gravity direction at known tilts (angles from the
                          wires) -> mounting rotation R_pi (Kabsch).  Using
                          DIFFERENCES to HOME cancels the unknown accel bias."""
    cal = ImuCalibration()
    wins = run.windows("cal_home", settle=3.5)
    if not wins:
        raise RuntimeError("no cal_home window in log")
    _, a, b = wins[0]
    m, mw = run.imu_mask(a, b), run.wire_mask(a, b)
    g = run.gyro_dps[m]
    cal.gyro_bias_dps = g.mean(0).tolist()
    cal.gyro_sigma_rads = float(np.mean(g.std(0)) * DPS)
    cal.imu_dt = float(np.median(np.diff(run.imu_t)))
    f_home = run.acc_ms2[m].mean(0)
    cal.gravity = float(np.linalg.norm(f_home))
    if mw.sum() > 5:
        cal.wire_sigma_rad = run.wire_ang[mw].std(0).tolist()
        cal.wire_home_offset_rad = run.wire_ang[mw].mean(0).tolist()
    a_home = np.array(cal.wire_home_offset_rad)

    dA, dB = [], []
    for name, a, b in run.windows("cal_roll", 3.5) + run.windows("cal_pitch", 3.5):
        m, mw = run.imu_mask(a, b), run.wire_mask(a, b)
        if m.sum() < 20 or mw.sum() < 5:
            continue
        ang = run.wire_ang[mw].mean(0)
        dA.append(run.acc_ms2[m].mean(0) - f_home)
        dB.append(gravity_in_body(ang, cal.gravity) - gravity_in_body(a_home, cal.gravity))
    if len(dA) < 2:
        raise RuntimeError("need >= 2 tilt windows (cal_roll*, cal_pitch*) for mounting fit")
    dA, dB = np.array(dA), np.array(dB)
    R = kabsch(dA, dB)
    res = dB - dA @ R.T
    cal.mount_fit_rms_deg = float(np.degrees(np.sqrt(np.mean(np.sum(res**2, 1))) / cal.gravity))
    cal.R_pi = R.tolist()
    cal.accel_bias = (f_home - R.T @ gravity_in_body(a_home, cal.gravity)).tolist()

    if verbose:
        print("── IMU calibration ──────────────────────────────────")
        print(f"  gyro bias [dps]      : {np.round(cal.gyro_bias_dps, 3)}")
        print(f"  gyro noise           : {np.degrees(cal.gyro_sigma_rads):.3f} dps/sample "
              f"(fs ≈ {1/cal.imu_dt:.0f} Hz)")
        print(f"  accel |g| at HOME    : {cal.gravity:.3f} m/s²   bias {np.round(cal.accel_bias, 3)}")
        print(f"  wire noise [deg]     : {np.round(np.degrees(cal.wire_sigma_rad), 4)}")
        print(f"  wire offset @HOME    : {np.round(np.degrees(cal.wire_home_offset_rad), 3)} deg")
        print("  R_pi (IMU→platform)  :")
        for r in R:
            print("      " + "  ".join(f"{v:+.3f}" for v in r))
        print(f"  mounting fit residual: {cal.mount_fit_rms_deg:.3f} deg "
              f"({len(dA)} tilt poses)")
        if cal.mount_fit_rms_deg > 1.0:
            print("  ⚠ residual > 1°: tilt windows not static, or FK angles unreliable")
    return cal


# ═════════════════════════════════════════════════════════════════════════════
# Estimators
# ═════════════════════════════════════════════════════════════════════════════
class GyroIntegrator:
    """(a) gyro only: integrate Euler rates from a given initial attitude."""

    def __init__(self, a0):
        self.a = np.array(a0, float)

    def step(self, w_platform, dt):
        self.a = self.a + euler_rate_matrix(self.a[0], self.a[1]) @ w_platform * dt
        return self.a


@dataclass
class KFParams:
    gyro_noise_scale: float = 3.0       # inflate calibrated gyro noise (unmodelled)
    bias_rw: float = 3e-5               # rad/s per sqrt(s), residual gyro-bias random walk
    wire_sigma_scale: float = 3.0       # inflate calibrated wire noise
    wire_sigma_floor_deg: float = 0.05  # wire noise never below this (hysteresis, quantisation)
    delay_s: float = 0.06               # wire measurement is this old when we receive it
    gate_deg: float = 15.0              # reject FK glitches
    p0_angle_deg: float = 0.5
    p0_bias_dps: float = 0.1
    history_s: float = 1.5


class AttitudeKF:
    """(c) Kalman filter.  State x = [roll, pitch, yaw, bias_x, bias_y, bias_z]
    (bias = residual gyro bias in the platform frame).
      predict : every gyro sample, angles += E(angles) (w - bias) dt
      update  : every wire/FK sample (13 Hz), z = FK angles.  The wire pose is
                `delay_s` old when seen: the filter rolls back to that time,
                applies the update, and replays the gyro samples (delayed-
                measurement Kalman filter)."""

    def __init__(self, a0, cal: ImuCalibration, p: KFParams = KFParams()):
        self.p = p
        self.x = np.zeros(6); self.x[:3] = a0
        self.P = np.diag([(p.p0_angle_deg * DEG) ** 2] * 3 + [(p.p0_bias_dps * DPS) ** 2] * 3)
        self.qa_sigma = cal.gyro_sigma_rads * p.gyro_noise_scale
        floor = p.wire_sigma_floor_deg * DEG
        self.R = np.diag(np.maximum(np.array(cal.wire_sigma_rad) * p.wire_sigma_scale, floor) ** 2)
        self.hist = []          # entries [t, x, P, w, dt]
        self.t_last = None

    # -- model ---------------------------------------------------------------
    def _predict(self, x, P, w, dt):
        E = euler_rate_matrix(x[0], x[1])
        x = x.copy()
        x[:3] += E @ (w - x[3:]) * dt
        F = np.eye(6); F[:3, 3:] = -E * dt
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * (self.qa_sigma * dt) ** 2
        Q[3:, 3:] = np.eye(3) * self.p.bias_rw ** 2 * dt
        return x, F @ P @ F.T + Q

    @staticmethod
    def _correct(x, P, z, R):
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z - x[:3])
        I_KH = np.eye(6) - K @ H
        return x, I_KH @ P @ I_KH.T + K @ R @ K.T

    # -- API -----------------------------------------------------------------
    def step(self, t, w_platform):
        """Gyro sample (already bias-corrected by calibration, platform frame)."""
        if self.t_last is None:
            self.t_last = t
            self.hist.append([t, self.x.copy(), self.P.copy(), np.array(w_platform), 0.0])
            return self.x[:3]
        dt = min(t - self.t_last, 0.1)
        self.t_last = t
        self.x, self.P = self._predict(self.x, self.P, w_platform, dt)
        self.hist.append([t, self.x.copy(), self.P.copy(), np.array(w_platform), dt])
        while len(self.hist) > 2 and self.hist[0][0] < t - self.p.history_s:
            self.hist.pop(0)
        return self.x[:3]

    def update(self, t_seen, z):
        """Wire/FK angles seen at time t_seen (physical time = t_seen - delay)."""
        z = np.asarray(z, float)
        if not self.hist or np.any(np.abs(z - self.x[:3]) > self.p.gate_deg * DEG):
            return False
        t_meas = t_seen - self.p.delay_s
        j = 0
        for i in range(len(self.hist) - 1, -1, -1):
            if self.hist[i][0] <= t_meas:
                j = i
                break
        x, P = self._correct(self.hist[j][1], self.hist[j][2], z, self.R)
        self.hist[j][1], self.hist[j][2] = x, P
        for i in range(j + 1, len(self.hist)):          # replay
            x, P = self._predict(x, P, self.hist[i][3], self.hist[i][4])
            self.hist[i][1], self.hist[i][2] = x, P
        self.x, self.P = x, P
        return True


# ═════════════════════════════════════════════════════════════════════════════
# Run all three on a recorded log
# ═════════════════════════════════════════════════════════════════════════════
def platform_rates(run: Run, cal: ImuCalibration) -> np.ndarray:
    w_imu = (run.gyro_dps - np.array(cal.gyro_bias_dps)) * DPS
    return w_imu @ np.array(cal.R_pi).T


def initial_attitude(run: Run, cal: ImuCalibration) -> np.ndarray:
    return np.array(cal.wire_home_offset_rad)


def run_gyro_only(run, cal):
    w = platform_rates(run, cal)
    est = GyroIntegrator(initial_attitude(run, cal))
    out = np.zeros((len(w), 3))
    out[0] = est.a
    for k in range(1, len(w)):
        out[k] = est.step(w[k], run.imu_t[k] - run.imu_t[k - 1])
    return out


def run_kf(run, cal, params: KFParams = KFParams()):
    w = platform_rates(run, cal)
    kf = AttitudeKF(initial_attitude(run, cal), cal, params)
    ang = np.zeros((len(w), 3)); bias = np.zeros((len(w), 3))
    j = 0
    for k in range(len(w)):
        kf.step(run.imu_t[k], w[k])
        while j < len(run.wire_t) and run.wire_t[j] <= run.imu_t[k]:
            kf.update(run.wire_t[j], run.wire_ang[j]); j += 1
        ang[k], bias[k] = kf.x[:3], kf.x[3:]
    return ang, bias


def estimate_lag(t, ref, delayed, max_lag=0.5, fs=100.0):
    """Lag [s] of `delayed` w.r.t. `ref` (positive = delayed comes later)."""
    tg = np.arange(t[0], t[-1], 1 / fs)
    a = np.interp(tg, t, ref); b = np.interp(tg, t, delayed)
    tr = np.arange(len(tg))
    a = a - np.polyval(np.polyfit(tr, a, 1), tr); b = b - np.polyval(np.polyfit(tr, b, 1), tr)
    n = int(max_lag * fs)
    lags = np.arange(-n, n + 1)
    c = np.array([np.dot(a[max(0, -l):len(a) - max(0, l)], b[max(0, l):len(b) - max(0, -l)]) for l in lags])
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:                                  # parabolic refinement
        d = c[i - 1] - 2 * c[i] + c[i + 1]
        frac = 0.5 * (c[i - 1] - c[i + 1]) / d if d != 0 else 0.0
    else:
        frac = 0.0
    return (lags[i] + frac) / fs