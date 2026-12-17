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


def _wire_rate_at_imu_times(run: Run, a: float, b: float) -> np.ndarray:
    """Approximate FK angular speed [rad/s] at each IMU timestamp."""
    m = run.wire_mask(a, b)
    tw = np.asarray(run.wire_t[m], float)
    aw = np.asarray(run.wire_ang[m], float)
    if len(tw) < 3:
        return np.full(np.count_nonzero(run.imu_mask(a, b)), np.inf)
    # Unwrap each Euler component before differentiating.
    aw = np.unwrap(aw, axis=0)
    rates = np.gradient(aw, tw, axis=0)
    mi = run.imu_mask(a, b)
    ti = run.imu_t[mi]
    return np.column_stack([np.interp(ti, tw, rates[:, k]) for k in range(3)])


def _static_imu_mask(run: Run, a: float, b: float, gyro_bias_dps,
                     gyro_limit_dps: float = 1.5,
                     wire_limit_dps: float = 0.8,
                     accel_norm_limit: float = 0.30) -> np.ndarray:
    """Select genuinely quiet samples inside a nominal hold phase.

    A commanded HOLD is not assumed to mean the pneumatic platform has settled.
    Samples are retained only when gyro rate, FK angular rate and acceleration
    magnitude are all sufficiently steady.
    """
    m = run.imu_mask(a, b)
    if not np.any(m):
        return m
    gyro = np.asarray(run.gyro_dps[m], float) - np.asarray(gyro_bias_dps, float)
    gyro_ok = np.linalg.norm(gyro, axis=1) <= gyro_limit_dps

    wire_rate = _wire_rate_at_imu_times(run, a, b)
    wire_ok = np.linalg.norm(wire_rate, axis=1) <= wire_limit_dps * DPS

    acc = np.asarray(run.acc_ms2[m], float)
    acc_norm = np.linalg.norm(acc, axis=1)
    med_norm = np.median(acc_norm)
    # Check both magnitude and vector stability: constant-magnitude linear
    # acceleration can otherwise masquerade as gravity during a moving phase.
    med_acc = np.median(acc, axis=0)
    accel_ok = ((np.abs(acc_norm - med_norm) <= accel_norm_limit) &
                (np.linalg.norm(acc - med_acc, axis=1) <= accel_norm_limit))
    return gyro_ok & wire_ok & accel_ok


def calibrate(run: Run, verbose: bool = True) -> ImuCalibration:
    """Calibrate from quiet portions of the nominal calibration holds.

    The platform is pneumatic, so phase labels/commanded holds do not guarantee
    that it is physically stationary. We therefore reject samples with notable
    gyro rate, FK angular rate, or changing acceleration magnitude. If there
    are not enough quiet samples, fail loudly instead of fitting a misleading
    IMU mounting rotation from dynamic data.
    """
    cal = ImuCalibration()
    wins = run.windows("cal_home", settle=2.0)
    if not wins:
        raise RuntimeError("no usable cal_home window in log")
    _, a, b = wins[0]
    m_all = run.imu_mask(a, b)
    if np.count_nonzero(m_all) < 50:
        raise RuntimeError("too few IMU samples in cal_home")

    # Initial robust gyro bias estimate; stationary samples are then selected
    # relative to this median rather than assuming the entire phase is static.
    gyro_all = np.asarray(run.gyro_dps[m_all], float)
    bias0 = np.median(gyro_all, axis=0)
    quiet = _static_imu_mask(run, a, b, bias0,
                             gyro_limit_dps=1.5, wire_limit_dps=0.8,
                             accel_norm_limit=0.30)
    if np.count_nonzero(quiet) < 50:
        raise RuntimeError(
            f"cal_home has only {np.count_nonzero(quiet)} stationary IMU samples; "
            "platform may still be moving. Keep it at HOME and record again."
        )
    idx = np.flatnonzero(m_all)[quiet]
    g = np.asarray(run.gyro_dps[idx], float)
    cal.gyro_bias_dps = np.median(g, axis=0).tolist()
    cal.gyro_sigma_rads = float(np.mean(np.std(g, axis=0)) * DPS)
    cal.imu_dt = float(np.median(np.diff(run.imu_t)))

    f_home = np.mean(np.asarray(run.acc_ms2[idx], float), axis=0)
    cal.gravity = float(np.linalg.norm(f_home))
    mw = run.wire_mask(a, b)
    if np.count_nonzero(mw) > 5:
        # Estimate wire noise/offset only from the same quiet time interval.
        tw = run.wire_t[mw]
        wire_quiet = np.interp(tw, run.imu_t[idx], np.ones(len(idx)), left=0, right=0) > 0.5
        # The interpolation above identifies the time span covered by quiet
        # samples; apply an explicit angular-rate test to avoid transition data.
        wa = np.asarray(run.wire_ang[mw], float)
        wr = np.linalg.norm(np.gradient(np.unwrap(wa, axis=0), tw, axis=0), axis=1)
        wire_quiet &= wr <= 0.8 * DPS
        if np.count_nonzero(wire_quiet) > 5:
            cal.wire_sigma_rad = wa[wire_quiet].std(0).tolist()
            cal.wire_home_offset_rad = np.median(wa[wire_quiet], axis=0).tolist()
        else:
            raise RuntimeError("cal_home has no sufficiently stationary wire samples")
    else:
        raise RuntimeError("too few wire samples in cal_home to establish HOME attitude")
    a_home = np.asarray(cal.wire_home_offset_rad)

    dA, dB, used = [], [], []
    tilt_windows = run.windows("cal_roll", 2.0) + run.windows("cal_pitch", 2.0)
    for name, ta, tb in tilt_windows:
        mi = run.imu_mask(ta, tb)
        mw = run.wire_mask(ta, tb)
        if np.count_nonzero(mi) < 50 or np.count_nonzero(mw) < 5:
            continue
        quiet = _static_imu_mask(run, ta, tb, cal.gyro_bias_dps,
                                 gyro_limit_dps=1.8, wire_limit_dps=0.8,
                                 accel_norm_limit=0.35)
        if np.count_nonzero(quiet) < 50:
            continue
        ii = np.flatnonzero(mi)[quiet]
        # Restrict wire samples to the time span of the selected quiet IMU data.
        tlo, thi = run.imu_t[ii[0]], run.imu_t[ii[-1]]
        widx = np.flatnonzero(mw)
        widx = widx[(run.wire_t[widx] >= tlo) & (run.wire_t[widx] <= thi)]
        if len(widx) < 5:
            continue
        wa = np.asarray(run.wire_ang[widx], float)
        tw = np.asarray(run.wire_t[widx], float)
        wr = np.linalg.norm(np.gradient(np.unwrap(wa, axis=0), tw, axis=0), axis=1)
        wquiet = wr <= 0.8 * DPS
        if np.count_nonzero(wquiet) < 5:
            continue
        ang = np.median(wa[wquiet], axis=0)
        f = np.mean(np.asarray(run.acc_ms2[ii], float), axis=0)
        dA.append(f - f_home)
        dB.append(gravity_in_body(ang, cal.gravity) -
                   gravity_in_body(a_home, cal.gravity))
        used.append(name)

    if len(dA) < 2:
        raise RuntimeError(
            f"only {len(dA)} stationary tilt poses available for mounting fit; "
            "need at least two. Check that the platform settles during cal_roll/cal_pitch."
        )
    dA, dB = np.asarray(dA), np.asarray(dB)
    R = kabsch(dA, dB)
    res = dB - dA @ R.T
    cal.mount_fit_rms_deg = float(np.degrees(
        np.sqrt(np.mean(np.sum(res**2, axis=1))) / max(cal.gravity, 1e-9)))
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
              f"({len(dA)} stationary tilt poses: {', '.join(used)})")
        if cal.mount_fit_rms_deg > 3.0:
            print("  ⚠ residual > 3°: do not trust R_pi yet; inspect axis conventions, "
                  "wire FK and whether the platform was truly stationary.")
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
        """Apply a delayed wire/FK observation and replay subsequent gyro data."""
        z = np.asarray(z, float)
        if not self.hist:
            return False
        t_meas = float(t_seen) - self.p.delay_s
        # A measurement older than retained history cannot be aligned safely.
        if t_meas < self.hist[0][0] or t_meas > self.hist[-1][0]:
            return False

        # Find the latest stored state at or before the physical measurement time.
        j = int(np.searchsorted([h[0] for h in self.hist], t_meas, side="right") - 1)
        j = max(0, min(j, len(self.hist) - 1))
        x_prior, P_prior = self.hist[j][1], self.hist[j][2]
        # Euler angles are periodic; gate the wrapped innovation at the delayed
        # state, not against the newer current estimate.
        innovation = (z - x_prior[:3] + np.pi) % (2.0 * np.pi) - np.pi
        if np.any(np.abs(innovation) > self.p.gate_deg * DEG):
            return False
        z_unwrapped = x_prior[:3] + innovation
        x, P = self._correct(x_prior, P_prior, z_unwrapped, self.R)
        self.hist[j][1], self.hist[j][2] = x, P
        for i in range(j + 1, len(self.hist)):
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