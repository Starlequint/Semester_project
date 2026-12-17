#!/usr/bin/env python3
"""
flight_player.py -- offline motion-cue planner + real-time player for the
Aeropoly Stewart platform.

OFFLINE (no hardware needed):
    python3 flight_player.py --demo                   # synthetic flight
    python3 flight_player.py flight.csv               # your trajectory
  -> runs the washout, maps axes, compensates the rotation centre, clamps to
     the real workspace (workspace.py), writes <name>_setpoints.csv + a plot
     and prints a report (peak pose, how often the workspace clamp engaged).

ONLINE (inside robot_control_gui.py, see README_integration.md):
    plan   = plan_flight(*load_trajectory("flight.csv"))
    player = FlightPlayer(state, plan, clock=video_position_seconds)
    player.start()          # ... player.stop() / state.request_estop()

Trajectory CSV (body frame, SI, header required):
    t, fx, fy, fz, p, q, r
    t [s]; f* = specific force [m/s^2] (accelerometer convention, fz ~ +9.81
    at rest); p,q,r = body angular rates about x,y,z [rad/s].
"""
from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

import constants as C
from motion_cueing import MotionCueing6DOF
from geometry import stewart_inverse_kinematics, _euler_rotation_matrix
from workspace import clamp_pose_to_workspace, is_pose_in_workspace


# ═════════════════════════════════════════════════════════════════════════════
# Planning (offline)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class FlightPlan:
    t: np.ndarray            # (N,) s, starts at 0, uniform step dt
    poses: np.ndarray        # (N,6) absolute [x y z roll pitch yaw] m/rad, platform frame
    clamp_scale: np.ndarray  # (N,) 1.0 = workspace clamp inactive
    dt: float

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    def pose_at(self, t_s: float) -> np.ndarray:
        t_s = min(max(t_s, 0.0), self.duration)
        return np.array([np.interp(t_s, self.t, self.poses[:, k]) for k in range(6)])


def load_trajectory(path: str):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    need = ["t", "fx", "fy", "fz", "p", "q", "r"]
    if not rows or any(k not in rows[0] for k in need):
        raise ValueError(f"{path}: header must contain {need}")
    a = np.array([[float(r[k]) for k in need] for r in rows])
    return a[:, 0], a[:, 1:4], a[:, 4:7]


def _resample_with_tail(t, f, w, dt):
    """Uniform grid + a tail that eases the inputs to 'at rest' so the
    platform washes out back to HOME after the flight."""
    t = t - t[0]
    n_flight = int(np.floor(t[-1] / dt)) + 1
    grid = np.arange(n_flight) * dt
    F = np.column_stack([np.interp(grid, t, f[:, k]) for k in range(3)])
    W = np.column_stack([np.interp(grid, t, w[:, k]) for k in range(3)])

    rest_f = np.array([0.0, 0.0, C.G])
    n_blend = int(C.POST_FLIGHT_REST_BLEND_S / dt)
    n_settle = int(C.POST_FLIGHT_SETTLE_S / dt)
    a = np.linspace(0.0, 1.0, n_blend)[:, None]
    F_tail = np.vstack([(1 - a) * F[-1] + a * rest_f, np.tile(rest_f, (n_settle, 1))])
    W_tail = np.vstack([(1 - a) * W[-1], np.zeros((n_settle, 3))])
    F = np.vstack([F, F_tail]); W = np.vstack([W, W_tail])
    return np.arange(len(F)) * dt, F, W


def plan_flight(t, f, w, dt: float = 1.0 / C.CONTROL_RATE_HZ) -> FlightPlan:
    t = np.asarray(t, float); f = np.asarray(f, float); w = np.asarray(w, float)
    M0 = np.asarray(C.BODY_TO_PLATFORM, float)
    assert abs(np.linalg.det(M0) - 1.0) < 1e-9, "BODY_TO_PLATFORM must have det=+1"
    # Rotate the complete cue frame about vertical. This changes the heading
    # of surge/sway and the corresponding roll/pitch cue axes together.
    heading = np.deg2rad(float(C.CUE_HEADING_OFFSET_DEG))
    ch, sh = np.cos(heading), np.sin(heading)
    R_heading = np.array([[ch, -sh, 0.0],
                          [sh,  ch, 0.0],
                          [0.0, 0.0, 1.0]])
    M = R_heading @ M0

    grid, F, W = _resample_with_tail(t, f, w, dt)
    mc = MotionCueing6DOF(dt)
    home_t = C.HOME_POSE[:3]
    c = np.asarray(C.SEAT_REFERENCE_POINT, float)

    poses = np.zeros((len(grid), 6)); scale = np.ones(len(grid))
    for k in range(len(grid)):
        tr_b, rot_b = mc.update(F[k], W[k])
        tr, rot = M @ tr_b, M @ rot_b                      # -> platform axes
        # IK rotates about the platform origin; keep the passenger's reference
        # point c moving as the cue intended:  t = t_cue + c - R c
        R = _euler_rotation_matrix(rot)
        tr = tr + (c - R @ c)
        t_abs, r_abs = home_t + tr, C.HOME_POSE[3:] + rot

        if not is_pose_in_workspace(t_abs, r_abs, C.WORKSPACE_L_MIN, C.WORKSPACE_L_MAX):
            t_abs, r_abs, info = clamp_pose_to_workspace(
                t_abs, r_abs, C.WORKSPACE_L_MIN, C.WORKSPACE_L_MAX,
                reference_translation_m=home_t,          # NOT the (0,0,0) default!
                reference_rotation_rad=(0.0, 0.0, 0.0))
            scale[k] = info["scale"]
        poses[k] = np.concatenate([t_abs, r_abs])
    return FlightPlan(grid, poses, scale, dt)


def report(plan: FlightPlan) -> str:
    rel = plan.poses - C.HOME_POSE
    eng = plan.clamp_scale < 1.0
    lines = [
        f"duration (incl. {C.POST_FLIGHT_SETTLE_S:.0f}s washout tail): {plan.duration:.1f} s, "
        f"{len(plan.t)} setpoints @ {1/plan.dt:.1f} Hz",
        "peak |translation| [mm] x y z : " + " ".join(f"{v*1e3:6.1f}" for v in np.abs(rel[:, :3]).max(0)),
        "peak |rotation|    [deg] r p y : " + " ".join(f"{v/C.DEG:6.2f}" for v in np.abs(rel[:, 3:]).max(0)),
        f"workspace clamp engaged: {100*eng.mean():.1f} % of samples, min scale {plan.clamp_scale.min():.2f}",
    ]
    if eng.mean() > 0.02:
        lines.append("  -> clamp often active: lower MAX_TRANSLATION/MAX_ANGLE/gains in constants.py")
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# Real-time player
# ═════════════════════════════════════════════════════════════════════════════
class FlightPlayer(threading.Thread):
    """Streams the planned poses into RobotState.target_* (the same fields the
    GUI 'Calculer IK' button and the auto-sequence write).  FF (and optionally
    PID) in ControlLoop then does the rest.

    clock : callable -> seconds since flight start (e.g. the video position).
            Default: wall clock starting when the flight starts.
    """

    def __init__(self, state, plan: FlightPlan, clock=None,
                 lead_s: float = C.MOTION_LEAD_S, on_status=print,
                 start_delay_s: float = 0.0):
        super().__init__(name="FlightPlayer", daemon=True)
        self.state, self.plan, self.lead_s = state, plan, lead_s
        self._clock = clock
        self.start_delay_s = float(start_delay_s)
        self._stop_evt = threading.Event()
        self._status = on_status
        self.finished = False

    def stop(self):
        self._stop_evt.set()

    # -- helpers -----------------------------------------------------------
    def _write_target(self, pose6):
        t, r = pose6[:3], pose6[3:]
        L = stewart_inverse_kinematics(t, r)       # geometric lengths, like the GUI
        with self.state.lock:
            self.state.target_translation_m = tuple(float(x) for x in t)
            self.state.target_rotation_rad = tuple(float(x) for x in r)
            self.state.target_lengths_m = L.tolist()

    def _go_home(self):
        self._write_target(C.HOME_POSE)

    def _aborted(self) -> bool:
        with self.state.lock:
            return self.state.estop_requested or self._stop_evt.is_set()

    def _preflight(self):
        with self.state.lock:
            if self.state.estop_requested:
                raise RuntimeError("E-stop active")
            if not self.state.calibration_done:
                raise RuntimeError("Calibrate first (wire-pots + FK need offsets)")
            if not self.state.config.ff_enabled:
                raise RuntimeError("Enable Feedforward first (PID optional)")

    # -- thread body -------------------------------------------------------
    def run(self):
        period = 1.0 / C.PLAYER_RATE_HZ
        try:
            self._preflight()
            self._status("[FLIGHT] going to HOME…")
            self._go_home()
            # countdown: time to walk to the platform / start the video
            t_go = time.perf_counter() + self.start_delay_s
            last_shown = None
            while time.perf_counter() < t_go:
                if self._aborted():
                    return
                left = int(t_go - time.perf_counter()) + 1
                if left != last_shown and (left <= 10 or left % 5 == 0):
                    self._status(f"[FLIGHT] départ dans {left} s")
                    last_shown = left
                time.sleep(0.05)
            end = time.perf_counter() + C.PRE_FLIGHT_HOME_S
            while time.perf_counter() < end:
                if self._aborted():
                    return
                time.sleep(0.05)

            t_ref = time.perf_counter()
            clock = self._clock or (lambda: time.perf_counter() - t_ref)
            self._status("[FLIGHT] start")
            next_tick = time.perf_counter()
            while not self._aborted():
                t_flight = clock() + self.lead_s
                if t_flight >= self.plan.duration:
                    break
                pose = self.plan.pose_at(t_flight)
                # last line of defence (plan is already clamped offline)
                if not is_pose_in_workspace(pose[:3], pose[3:], C.WORKSPACE_L_MIN - 0.02, C.WORKSPACE_L_MAX):
                    pose = C.HOME_POSE
                self._write_target(pose)
                next_tick += period
                time.sleep(max(0.0, next_tick - time.perf_counter()))
            if self._aborted():
                self._status("[FLIGHT] aborted")
            else:
                self.finished = True
                self._status("[FLIGHT] finished")
        except Exception as e:                      # never leave the platform mid-pose
            self._status(f"[FLIGHT] ERROR: {e}")
        finally:
            try:
                self._go_home()
            except Exception:
                pass


# ═════════════════════════════════════════════════════════════════════════════
# CLI: offline validation
# ═════════════════════════════════════════════════════════════════════════════
def _main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv", nargs="?", help="trajectory CSV (t,fx,fy,fz,p,q,r)")
    ap.add_argument("--demo", action="store_true", help="use the synthetic flight")
    ap.add_argument("--export-demo", metavar="CSV", help="write the synthetic flight as a trajectory CSV and exit")
    a = ap.parse_args()

    if a.export_demo:
        from motion_cueing import _synthetic_flight
        t, f, w = _synthetic_flight(0.1)
        with open(a.export_demo, "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["t", "fx", "fy", "fz", "p", "q", "r"])
            for k in range(len(t)):
                wr.writerow([f"{t[k]:.3f}", *[f"{v:.5f}" for v in f[k]], *[f"{v:.6f}" for v in w[k]]])
        print("wrote", a.export_demo, f"({t[-1]:.0f} s)"); return
    if a.demo:
        from motion_cueing import _synthetic_flight
        t, f, w = _synthetic_flight(1.0 / C.CONTROL_RATE_HZ); name = "demo"
    elif a.csv:
        t, f, w = load_trajectory(a.csv); name = a.csv.rsplit(".", 1)[0]
    else:
        ap.error("give a CSV or --demo")

    plan = plan_flight(t, f, w)
    print(report(plan))

    out = f"{name}_setpoints.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad", "clamp_scale"])
        for k in range(len(plan.t)):
            wr.writerow([f"{plan.t[k]:.4f}", *[f"{v:.6f}" for v in plan.poses[k]], f"{plan.clamp_scale[k]:.4f}"])
    print("wrote", out)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        rel = plan.poses - C.HOME_POSE
        fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        ax[0].plot(plan.t, rel[:, :3] * 1e3); ax[0].set_ylabel("translation [mm]"); ax[0].legend("xyz")
        ax[1].plot(plan.t, rel[:, 3:] / C.DEG); ax[1].set_ylabel("rotation [deg]"); ax[1].legend(["roll", "pitch", "yaw"])
        ax[2].plot(plan.t, plan.clamp_scale); ax[2].set_ylabel("workspace clamp scale"); ax[2].set_xlabel("t [s]")
        plt.tight_layout(); plt.savefig(f"{name}_plan.png", dpi=110); print("wrote", f"{name}_plan.png")
    except ImportError:
        pass


if __name__ == "__main__":
    _main()