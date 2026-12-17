#!/usr/bin/env python3
"""
attitude_analyze.py -- compare gyro-only, wires-only and Kalman attitude on a
recorded run (attitude_record.py) or a simulated one (attitude_simulate.py).

    python3 attitude_analyze.py run.npz                # calibrate + compare + plots
    python3 attitude_analyze.py run.npz --cal run_cal.json --delay 0.07
    python3 attitude_analyze.py run.npz --wire-scale 5 --bias-rw 1e-4   # re-tune KF offline

There is no external ground truth on the real platform, so the comparison uses
three INDEPENDENT yardsticks:
  1. accelerometer tilt (gravity) during static windows -> roll/pitch error
  2. return to HOME: HOME is a known pose (yaw 0) -> drift of each estimator
  3. consistency: noise on static windows, wire delay vs gyro, and the
     command -> platform delay (useful for MOTION_LEAD_S of the cueing)
With a simulated log (has truth) the error vs the true attitude is printed too.
"""
import argparse
import os
import numpy as np

import attitude_fusion as af
from attitude_fusion import DEG, Run, KFParams

NAMES = ["wires", "gyro", "kalman"]


def deg(x):
    return np.degrees(x)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter, description=__doc__)
    ap.add_argument("log")
    ap.add_argument("--cal", help="reuse a calibration json instead of recomputing")
    ap.add_argument("--delay", type=float, help="wire delay [s] (default: estimated from the sine phases)")
    ap.add_argument("--wire-scale", type=float, default=KFParams.wire_sigma_scale)
    ap.add_argument("--gyro-scale", type=float, default=KFParams.gyro_noise_scale)
    ap.add_argument("--bias-rw", type=float, default=KFParams.bias_rw)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    run = Run(a.log)
    base = os.path.splitext(a.log)[0]
    cal = af.ImuCalibration.load(a.cal) if a.cal else af.calibrate(run)
    if not a.cal:
        cal.save(base + "_cal.json"); print("  saved", base + "_cal.json")
    t = run.imu_t

    # ── estimators ──────────────────────────────────────────────────────────
    gyro = af.run_gyro_only(run, cal)

    # wire delay w.r.t. the gyro, from the dynamic phases
    wire_interp = np.array([np.interp(t, run.wire_t, run.wire_ang[:, k]) for k in range(3)]).T
    lags = []
    for pre, ax in [("sine_roll", 0), ("sine_pitch", 1), ("sine_yaw", 2)]:
        for _, w0, w1 in run.windows(pre, 1.0):
            m = run.imu_mask(w0, w1)
            lags.append(af.estimate_lag(t[m], gyro[m, ax], wire_interp[m, ax]))
    wire_lag = float(np.median(lags)) if lags else float("nan")
    delay = a.delay if a.delay is not None else (wire_lag if np.isfinite(wire_lag) and 0 <= wire_lag < 0.3 else KFParams.delay_s)
    params = KFParams(gyro_noise_scale=a.gyro_scale, bias_rw=a.bias_rw,
                      wire_sigma_scale=a.wire_scale, delay_s=delay)
    kf, bias = af.run_kf(run, cal, params)
    wires = af.zoh(t, run.wire_t - delay, run.wire_ang)          # wires in PHYSICAL time
    est = {"wires": wires, "gyro": gyro, "kalman": kf}

    print("\n── Delays ───────────────────────────────────────────")
    print(f"  wires vs gyro (sine phases) : {1e3*wire_lag:6.1f} ms  ({len(lags)} windows)   → KF delay used: {1e3*delay:.1f} ms")
    tgt_i = np.array([np.interp(t, run.tgt_t, run.tgt[:, 3 + k]) for k in range(3)]).T
    pl = []
    for pre, ax in [("sine_roll", 0), ("sine_pitch", 1), ("sine_yaw", 2)]:
        for nm, w0, w1 in run.windows(pre, 1.0):
            m = run.imu_mask(w0, w1)
            lag = af.estimate_lag(t[m], tgt_i[m, ax], kf[m, ax], max_lag=1.5)
            g = np.std(kf[m, ax]) / max(np.std(tgt_i[m, ax]), 1e-9)
            pl.append((nm, lag, g))
    for nm, lag, g in pl:
        print(f"  command → platform ({nm:16s}): {1e3*lag:6.0f} ms, amplitude gain {g:4.2f}")
    if pl:
        print(f"  ⇒ suggested MOTION_LEAD_S ≈ {np.median([p[1] for p in pl if 'fast' not in p[0]]):.2f} s (slow sines)")

    # ── static windows ──────────────────────────────────────────────────────
    wins = run.windows("step_", 3.5) + run.windows("home_", 3.5) + run.windows("end_home", 3.5)
    R_pi = np.array(cal.R_pi); ab = np.array(cal.accel_bias)
    rows, noise = [], {n: [] for n in NAMES}
    for nm, w0, w1 in wins:
        m, mw = run.imu_mask(w0, w1), run.wire_mask(w0, w1)
        if m.sum() < 50 or mw.sum() < 5:
            continue
        f_p = (run.acc_ms2[m].mean(0) - ab) @ R_pi.T
        r_acc, p_acc = af.tilt_from_accel(f_p)
        rows.append((nm, w0, {n: est[n][m].mean(0) for n in NAMES}, r_acc, p_acc))
        noise["wires"].append(run.wire_ang[mw].std(0))
        noise["gyro"].append(gyro[m].std(0)); noise["kalman"].append(kf[m].std(0))

    print("\n── 1) Roll/pitch error vs accelerometer tilt, static windows [deg] ──")
    print(f"  {'estimator':8s}  {'roll mean|err|':>15s} {'pitch mean|err|':>16s}   (n={len(rows)} windows)")
    for n in NAMES:
        er = [abs(r[2][n][0] - r[3]) for r in rows]; ep = [abs(r[2][n][1] - r[4]) for r in rows]
        print(f"  {n:8s}  {deg(np.mean(er)):15.3f} {deg(np.mean(ep)):16.3f}")

    print("\n── 2) Return-to-HOME drift (true pose = 0,0,0 up to the wire offset) [deg] ──")
    hw = [r for r in rows if r[0].startswith(("home_", "end_home"))]
    cw = run.windows("cal_home", 3.5)
    print(f"  {'window':10s} {'t[s]':>6s}   " + "   ".join(f"{n:>8s} r/p/y" for n in NAMES))
    for nm, t0_, e, _, _ in ([("cal_home", cw[0][1], {n: est[n][run.imu_mask(cw[0][1], cw[0][2])].mean(0) for n in NAMES}, 0, 0)] if cw else []) + hw:
        print(f"  {nm:10s} {t0_ - run.t0:6.0f}   " + "   ".join("{:+6.2f}/{:+5.2f}/{:+5.2f}".format(*deg(e[n])) for n in NAMES))
    if hw:
        dur = (hw[-1][1] - run.t0) / 60
        print(f"  gyro-only yaw drift over run: {deg(hw[-1][2]['gyro'][2] - (est['gyro'][run.imu_mask(*cw[0][1:])].mean(0)[2] if cw else 0)):+.2f}° in {dur:.1f} min")

    print("\n── 3) Static noise (std inside static windows, mean over windows) [deg] ──")
    for n in NAMES:
        print(f"  {n:8s}  r/p/y = " + " / ".join(f"{deg(v):.4f}" for v in np.mean(noise[n], axis=0)))

    if run.has_truth:
        print("\n── 4) SIMULATION: error vs true attitude [deg RMS] ──")
        mask = run.imu_mask(t[0] + 2, t[-1] - 1)
        for n in NAMES:
            e = est[n][mask] - run.truth_ang[mask]
            print(f"  {n:8s}  r/p/y = " + " / ".join(f"{deg(np.sqrt(np.mean(e[:, k]**2))):.3f}" for k in range(3)))

    # ── plots ───────────────────────────────────────────────────────────────
    if a.no_plot:
        return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    tt = t - run.t0
    col = {"wires": "tab:blue", "gyro": "tab:red", "kalman": "tab:green"}
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for k, lab in enumerate(["roll", "pitch", "yaw"]):
        ax[k].plot(run.tgt_t - run.t0, deg(run.tgt[:, 3 + k]), "k--", lw=0.8, label="command")
        for n in NAMES:
            ax[k].plot(tt, deg(est[n][:, k]), color=col[n], lw=0.9, label=n)
        if run.has_truth:
            ax[k].plot(tt, deg(run.truth_ang[:, k]), "k:", lw=1.0, label="truth (sim)")
        ax[k].set_ylabel(f"{lab} [deg]"); ax[k].grid(alpha=0.3)
    ax[0].legend(ncol=5, fontsize=8); ax[2].set_xlabel("t [s]")
    plt.tight_layout(); plt.savefig(base + "_fig1_angles.png", dpi=110)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    # zoom on first fast sine
    zs = [w for w in run.windows("sine_roll_fast", 0.0)] or [w for w in run.windows("sine_roll", 0.0)]
    if zs:
        _, w0, w1 = zs[0]; m = run.imu_mask(w0 - 1, w1 + 1)
        ax[0, 0].plot(run.tgt_t - run.t0, deg(run.tgt[:, 3]), "k--", lw=0.8, label="command")
        ax[0, 0].plot(run.wire_t - run.t0 - delay, deg(run.wire_ang[:, 0]), ".-", color=col["wires"], ms=4, lw=0.6, label="wires (shifted by delay)")
        ax[0, 0].plot(tt[m], deg(gyro[m, 0]), color=col["gyro"], lw=0.9, label="gyro")
        ax[0, 0].plot(tt[m], deg(kf[m, 0]), color=col["kalman"], lw=1.2, label="kalman")
        ax[0, 0].set_xlim(w0 - run.t0 - 1, w1 - run.t0 + 1); ax[0, 0].set_title("zoom: roll, dynamic phase")
        ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=0.3)
    ax[0, 1].plot(tt, deg(bias), lw=0.8); ax[0, 1].set_title("Kalman residual gyro bias [deg/s] (platform frame)"); ax[0, 1].grid(alpha=0.3)
    for n in NAMES:
        ax[1, 0].plot([r[1] - run.t0 for r in hw], [deg(r[2][n][2]) for r in hw], "o-", color=col[n], label=n)
    ax[1, 0].set_title("yaw at HOME windows (should stay flat)"); ax[1, 0].set_xlabel("t [s]"); ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3)
    x = np.arange(2); wdt = 0.25
    for i, n in enumerate(NAMES):
        v = [deg(np.mean([abs(r[2][n][0] - r[3]) for r in rows])), deg(np.mean([abs(r[2][n][1] - r[4]) for r in rows]))]
        ax[1, 1].bar(x + (i - 1) * wdt, v, wdt, color=col[n], label=n)
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(["roll", "pitch"]); ax[1, 1].set_title("mean |error| vs accel tilt [deg]"); ax[1, 1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(base + "_fig2_diagnostics.png", dpi=110)
    print("\n  plots:", base + "_fig1_angles.png,", base + "_fig2_diagnostics.png")


if __name__ == "__main__":
    main()