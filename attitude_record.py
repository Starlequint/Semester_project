#!/usr/bin/env python3
"""
attitude_record.py -- run on the Raspberry Pi, next to the controller files.
Drives the platform through a scripted sequence (HOME, ±tilts, steps, sines,
circle) and records RAW data for attitude_analyze.py:
    * IMU (gyro dps + accel m/s²) at ~250 Hz, on its own I²C handle (bus 2)
    * the wire-based pose (FK) every time the control loop publishes a new one
    * the commanded pose and phase markers

    python3 attitude_record.py --dry-run          # check the sequence fits the workspace, no hardware
    python3 attitude_record.py --amp 6 --pid      # ~5.5 min, FF + PID(pressure)
    python3 attitude_analyze.py attitude_run_YYYYmmdd_HHMMSS.npz

SAFETY: the platform moves by itself.  Nobody near/under it, hand on the
hardware E-stop.  Ctrl+C arms the software e-stop (valves -> 0).  The
SafetyWatchdog runs exactly as in the GUI.  Platform must be at REST and still
when you start (calibration is done first, like the GUI "Calibrer" button).
"""
from __future__ import annotations

import argparse
import copy
import sys
import threading
import time

import numpy as np

import attitude_fusion as af
from attitude_fusion import DEG

IMU_PERIOD_S = 1.0 / 250.0
TARGET_RATE_HZ = 26.0
L_MIN_CHECK = 0.80


# ═════════════════════════════════════════════════════════════════════════════
# Hardware-independent recorder (injected callables -> testable without a Pi)
# ═════════════════════════════════════════════════════════════════════════════
class Recorder:
    def __init__(self, read_imu, get_fk, set_target, is_aborted, status=print):
        """read_imu() -> (gyro_dps[3], acc_ms2[3]);  get_fk() -> (roll,pitch,yaw) | None
        set_target(pose6) writes the commanded pose;  is_aborted() -> bool."""
        self.read_imu, self.get_fk, self.set_target = read_imu, get_fk, set_target
        self.is_aborted, self.status = is_aborted, status
        self.imu_t, self.gyro, self.acc = [], [], []
        self.wire_t, self.wire = [], []
        self.tgt_t, self.tgt = [], []
        self.phase_t, self.phase_n = [], []
        self._stop = threading.Event()
        self._threads = []

    # -- sensor threads --------------------------------------------------------
    def _imu_loop(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            try:
                g, a = self.read_imu()
                self.imu_t.append(time.perf_counter()); self.gyro.append(g); self.acc.append(a)
            except Exception:
                pass                                   # a dropped I²C read is just a missing sample
            nxt += IMU_PERIOD_S
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def _wire_loop(self):
        last = None
        while not self._stop.is_set():
            fk = self.get_fk()
            if fk is not None:
                fk = tuple(fk)
                if fk != last:
                    self.wire_t.append(time.perf_counter()); self.wire.append(fk); last = fk
            time.sleep(0.002)

    def start(self):
        for fn in (self._imu_loop, self._wire_loop):
            th = threading.Thread(target=fn, daemon=True); th.start(); self._threads.append(th)

    def stop(self):
        self._stop.set()
        for th in self._threads:
            th.join(timeout=1.0)

    # -- sequence --------------------------------------------------------------
    def _write(self, rpy_rad):
        pose = np.array([0.0, 0.0, af.HOME_Z, *rpy_rad])
        self.set_target(pose)
        self.tgt_t.append(time.perf_counter()); self.tgt.append(pose)

    def run_sequence(self, seq):
        period = 1.0 / TARGET_RATE_HZ
        for ph in seq:
            if self.is_aborted():
                self.status("aborted"); return False
            self.phase_t.append(time.perf_counter()); self.phase_n.append(ph["name"])
            self.status(f"[{ph['name']}] {ph['dur']:.1f} s")
            t_start = time.perf_counter()
            if ph["kind"] == "hold":
                self._write(np.array(ph["pose"], float) * DEG)
                while time.perf_counter() - t_start < ph["dur"]:
                    if self.is_aborted():
                        return False
                    time.sleep(0.05)
            else:
                while True:
                    tau = time.perf_counter() - t_start
                    if tau >= ph["dur"]:
                        break
                    if self.is_aborted():
                        return False
                    self._write(af.target_at([ph], tau))
                    time.sleep(period)
        return True

    def save(self, path):
        np.savez(path, imu_t=np.array(self.imu_t), gyro_dps=np.array(self.gyro), acc_ms2=np.array(self.acc),
                 wire_t=np.array(self.wire_t), wire_ang=np.array(self.wire),
                 tgt_t=np.array(self.tgt_t), tgt=np.array(self.tgt),
                 phase_t=np.array(self.phase_t), phase_name=np.array(self.phase_n))
        self.status(f"saved {path}: {len(self.imu_t)} IMU, {len(self.wire_t)} wire samples")


def scale_sequence(seq, s):
    """Shorten the sequence for plumbing tests (sines keep whole cycles)."""
    out = copy.deepcopy(seq)
    for p in out:
        p["dur"] *= s
        if "freq" in p:
            p["freq"] /= s
    return out


def check_workspace(seq, l_min=L_MIN_CHECK):
    from workspace import muscle_lengths_for_pose, L_MUSC_MAX
    worst, bad = 9.0, 0
    t = 0.0; T = sum(p["dur"] for p in seq)
    while t < T:
        r = af.target_at(seq, t)
        L = muscle_lengths_for_pose([0, 0, af.HOME_Z], r)
        worst = min(worst, L.min()); bad += int(L.min() < l_min or L.max() > L_MUSC_MAX)
        t += 0.05
    return worst, bad


# ═════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter, description=__doc__)
    ap.add_argument("--amp", type=float, default=6.0, help="tilt amplitude of the static poses [deg]")
    ap.add_argument("--pid", action="store_true", help="enable the length PID (pressure domain) on top of FF")
    ap.add_argument("--mass", type=float, default=29.14909, help="payload mass for the FF [kg]")
    ap.add_argument("--dur-scale", type=float, default=1.0, help="<1 shortens the sequence (plumbing tests only)")
    ap.add_argument("--dry-run", action="store_true", help="only validate the sequence against the workspace")
    ap.add_argument("--yes", action="store_true", help="skip the safety prompt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    seq = af.default_sequence(a.amp)
    T = sum(p["dur"] for p in seq)
    worst, bad = check_workspace(seq)
    print(f"sequence: {len(seq)} phases, {T:.0f} s ({T/60:.1f} min); shortest muscle {worst:.3f} m "
          f"(limit {L_MIN_CHECK}), {bad} out-of-workspace samples")
    if bad:
        sys.exit("sequence leaves the workspace: lower --amp")
    if a.dry_run:
        print("dry run OK"); return
    if a.dur_scale != 1.0:
        seq = scale_sequence(seq, a.dur_scale)
    if not a.yes:
        input("Platform at REST, area clear, hand on E-stop.  Press Enter to start (Ctrl+C = e-stop)… ")

    # ── same stack as robot_control_gui.py, without Tk ──────────────────────
    from smbus2 import SMBus
    from hardware import HardwareBuses
    from robot_state import RobotState
    from control_loop import ControlLoop
    from safety_watchdog import SafetyWatchdog
    from pid_controller import MuscleLengthPID, PIDConfig
    from stewart_feedforward import P_MIN_BAR, P_MAX_BAR
    from geometry import stewart_inverse_kinematics
    from imu import read_imu as imu_read

    class _NullLogger:                      # ControlLoop only touches it when state.logging_active
        is_active = False
        def __getattr__(self, name):
            return lambda *x, **k: None

    hw = HardwareBuses()
    bus_imu2 = SMBus(2)                     # private handle: no contention with the control loop
    state, lock = RobotState(), threading.Lock()
    pid = MuscleLengthPID(PIDConfig(p_total_max_bar=P_MAX_BAR, p_total_min_bar=P_MIN_BAR, d_filter_cutoff_hz=6.0))
    pid.set_gains(2.0, 2.0, 0.2)            # GUI defaults (pressure domain)
    state.config.mass_kg = a.mass
    ctrl = ControlLoop(state=state, hw=hw, bus_lock=lock, logger=_NullLogger(), pid_ctrl=pid,
                       rest_lengths=stewart_inverse_kinematics((0, 0, 0), (0, 0, 0)).tolist(),
                       on_calibration_done=lambda: None, on_status_update=lambda m: None,
                       on_seq_finished=lambda: None, on_pose_request=lambda *x: None)
    wd = SafetyWatchdog(state, bus_adc=hw.bus_adc, bus_lock=lock, on_event=lambda e: print("[SAFETY]", e.message))
    wd.start(); ctrl.start()

    def set_target(pose6):
        t, r = pose6[:3], pose6[3:]
        L = stewart_inverse_kinematics(t, r)
        with state.lock:
            state.target_translation_m = tuple(float(x) for x in t)
            state.target_rotation_rad = tuple(float(x) for x in r)
            state.target_lengths_m = L.tolist()

    def get_fk():
        with state.lock:
            return state.fk_rotation_rad if state.fk_info.get("valid") else None

    def read():
        d = imu_read(bus_imu2)
        return (d.gyro.x, d.gyro.y, d.gyro.z), (d.accel.x, d.accel.y, d.accel.z)

    def aborted():
        with state.lock:
            return state.estop_requested

    rec = Recorder(read, get_fk, set_target, aborted)
    out = a.out or time.strftime("attitude_run_%Y%m%d_%H%M%S.npz")
    ok = False
    try:
        print("calibrating wire offsets (platform at rest, 3 s)…")
        ctrl.start_calibration()
        t_end = time.time() + 20
        while time.time() < t_end and not (state.calibration_done and not state.is_calibrating):
            time.sleep(0.1)
        if not state.calibration_done:
            raise RuntimeError("calibration did not finish")
        set_target(np.array([0, 0, af.HOME_Z, 0, 0, 0]))
        with state.lock:
            state.config.ff_enabled = True
            state.config.pid_enabled = bool(a.pid)
        if a.pid:
            ctrl.reset_pid_state()
        print("moving to HOME…")
        time.sleep(8.0)
        rec.start()
        ok = rec.run_sequence(seq)
    except KeyboardInterrupt:
        print("Ctrl+C -> e-stop")
        state.request_estop("attitude_record/ctrl-c")
    except Exception as e:
        print("ERROR:", e)
        state.request_estop("attitude_record/error")
    finally:
        rec.stop()
        try:
            if not aborted():
                set_target(np.array([0, 0, af.HOME_Z, 0, 0, 0])); time.sleep(3.0)
            with state.lock:
                state.config.ff_enabled = False; state.config.pid_enabled = False
            ctrl.zero_all_valves()          # platform settles to its lowest position, like the GUI
        except Exception:
            pass
        wd.stop(); ctrl.stop(); hw.close(); bus_imu2.close()
        if rec.imu_t:
            rec.save(out)
    print("sequence", "completed" if ok else "INCOMPLETE", "->", out)


if __name__ == "__main__":
    main()