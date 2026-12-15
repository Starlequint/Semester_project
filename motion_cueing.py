"""
Classical washout motion cueing for the Aeropoly pneumatic Stewart platform.

Input  (body frame, SI units, every control tick):
    specific_force   [fx, fy, fz]  m/s^2   what an accelerometer measures
                                           (fz ~ +9.81 at rest, includes gravity)
    angular_velocity [p, q, r]     rad/s   body rates

Output:
    translation [x, y, z]            m   relative to HOME
    rotation    [roll, pitch, yaw]   rad relative to HOME
    (update_pose() returns the absolute 6-vector the IK/workspace stage expects)

Structure (complementary filters, everything bounded by construction):
    f_xy --LP--> tilt coordination  (sustained surge/sway -> roll/pitch)
    f    --HP--> 2nd-order washout  (onset cue -> small translation)
    w    --HP--> integrate          (rotation onset cue -> small rotation)
    sum -> soft saturation -> output LP -> slew-rate limit
"""
import numpy as np
import constants as C


def soft_limit(x, limit):
    """Smooth saturation: slope 1 near 0, never exceeds `limit`."""
    return limit * np.tanh(x / limit)


def lp_coeff(dt, fc):
    """Exact discretisation of a 1st-order low-pass (valid for any dt)."""
    return 1.0 - np.exp(-2.0 * np.pi * np.asarray(fc, dtype=float) * dt)


class MotionCueing6DOF:

    def __init__(self, dt=C.DT):
        self.dt = dt
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """Call before each flight. States are initialised on first sample
        so that the gravity vector at rest does not create a start-up jump."""
        self._initialised = False
        self.f_low = np.zeros(3)       # low-passed specific force
        self.w_low = np.zeros(3)       # low-passed angular velocity
        self.pos = np.zeros(3)         # washout translation state
        self.vel = np.zeros(3)
        self.ang = np.zeros(3)         # washout rotation state
        self.tilt = np.zeros(2)        # roll, pitch from tilt coordination
        self.out = np.zeros(6)         # last output (after smoothing/slew)

    # ------------------------------------------------------------------
    def update(self, specific_force, angular_velocity, dt=None):
        f = np.asarray(specific_force, dtype=float)
        w = np.asarray(angular_velocity, dtype=float)
        dt = self.dt if dt is None else dt     # pass measured dt if available

        if not self._initialised:
            self.f_low = f.copy()
            self.w_low = w.copy()
            self._initialised = True

        # ---- 1. split specific force: low part -> tilt, high part -> translation
        cut = np.array([C.TILT_CUTOFF_HZ, C.TILT_CUTOFF_HZ, C.HEAVE_HP_CUTOFF_HZ])
        self.f_low += lp_coeff(dt, cut) * (f - self.f_low)
        a_high = f - self.f_low                # exactly complementary

        # ---- 2. translational washout:  x'' = k a - 2 z wn x' - wn^2 x
        wn = 2.0 * np.pi * C.TRANSLATION_NATURAL_FREQ_HZ
        acc = (C.TRANSLATION_GAIN * a_high
               - 2.0 * C.TRANSLATION_DAMPING * wn * self.vel
               - wn ** 2 * self.pos)
        self.vel += acc * dt                   # semi-implicit Euler (wn*dt << 1)
        self.pos += self.vel * dt

        # ---- 3. rotational washout: high-pass the rate, integrate
        self.w_low += lp_coeff(dt, C.ROTATION_HP_CUTOFF_HZ) * (w - self.w_low)
        self.ang += C.ROTATION_GAIN * (w - self.w_low) * dt
        rot_channel = soft_limit(self.ang, C.ROTATION_CHANNEL_MAX)

        # ---- 4. tilt coordination (uses the sustained part of the force)
        fz = max(self.f_low[2], 0.5 * C.G)     # avoid blow-up in ~zero-g
        desired = C.TILT_SIGN * C.TILT_GAIN * np.arctan2(
            np.array([self.f_low[1], self.f_low[0]]), fz)   # roll<-fy, pitch<-fx
        desired = np.clip(desired, -C.TILT_MAX, C.TILT_MAX)
        max_step = C.TILT_MAX_RATE * dt        # stay below rotational perception
        self.tilt += np.clip(desired - self.tilt, -max_step, max_step)

        rotation = rot_channel.copy()
        rotation[0] += self.tilt[0]
        rotation[1] += self.tilt[1]

        # ---- 5. soft limits inside the tested workspace
        translation = soft_limit(self.pos, C.MAX_TRANSLATION)
        rotation = soft_limit(rotation, C.MAX_ANGLE)

        # ---- 6. smooth + rate-limit (valves / PAM cannot follow faster anyway)
        target = np.concatenate([translation, rotation])
        smoothed = self.out + lp_coeff(dt, C.OUTPUT_SMOOTHING_HZ) * (target - self.out)
        max_rate = np.concatenate([C.MAX_LINEAR_RATE, C.MAX_ANGULAR_RATE]) * dt
        self.out = self.out + np.clip(smoothed - self.out, -max_rate, max_rate)

        return self.out[:3].copy(), self.out[3:].copy()

    # ------------------------------------------------------------------
    def update_pose(self, specific_force, angular_velocity, dt=None):
        """Absolute pose [x, y, z, roll, pitch, yaw] (m, rad) = HOME + cue.
        Feed this to workspace clamp -> IK (angles in rad; GUI uses degrees)."""
        t, r = self.update(specific_force, angular_velocity, dt)
        return C.HOME_POSE + np.concatenate([t, r])


# ----------------------------------------------------------------------
# Self-test with a synthetic flight (body frame, x fwd, y left, z up)
# ----------------------------------------------------------------------
def _synthetic_flight(dt):
    t = np.arange(0.0, 80.0, dt)
    f = np.tile([0.0, 0.0, C.G], (len(t), 1))
    w = np.zeros((len(t), 3))
    pitch = np.zeros(len(t))                       # +pitch = nose down
    for k, tk in enumerate(t):
        if 5 <= tk < 25:                           # takeoff roll, 2.5 m/s^2
            f[k, 0] = 2.5
        if 25 <= tk < 30:                          # rotation: nose up 3 deg/s
            w[k, 1] = -3 * C.DEG
        if tk >= 30 and tk < 45:                   # climb, 12 deg nose-up
            pitch[k] = -12 * C.DEG
        if 45 <= tk < 50:                          # level off
            w[k, 1] = +2.4 * C.DEG
        if 55 <= tk < 60:                          # bank right 25 deg
            w[k, 0] = 5 * C.DEG
            w[k, 2] = -3.3 * C.DEG                 # right turn = -yaw
        if 60 <= tk < 70:                          # steady coordinated turn
            f[k, 2] = C.G / np.cos(25 * C.DEG)
            w[k, 2] = -3.3 * C.DEG
        if 70 <= tk < 75:                          # roll out
            w[k, 0] = -5 * C.DEG
            w[k, 2] = -3.3 * C.DEG * (75 - tk) / 5
        if 62 <= tk < 64:                          # turbulence bump
            f[k, 2] += 1.5 * np.sin(2 * np.pi * (tk - 62) / 2.0)
    # sustained climb attitude => gravity component in the body x axis
    f[:, 0] += -C.G * np.sin(pitch) * (pitch != 0)
    return t, f, w


if __name__ == "__main__":
    mc = MotionCueing6DOF()
    t, f, w = _synthetic_flight(mc.dt)
    pose = np.array([mc.update(fk, wk) for fk, wk in zip(f, w)])
    tr = np.array([p[0] for p in pose]); ro = np.array([p[1] for p in pose])
    print("max |translation| [mm]:", np.round(np.abs(tr).max(0) * 1e3, 1),
          " limits", C.MAX_TRANSLATION * 1e3)
    print("max |rotation|   [deg]:", np.round(np.abs(ro).max(0) / C.DEG, 2),
          " limits", C.MAX_ANGLE / C.DEG)
    print("final pose (should return near 0):",
          np.round(tr[-1] * 1e3, 1), np.round(ro[-1] / C.DEG, 2))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        ax[0].plot(t, tr * 1e3); ax[0].set_ylabel("translation [mm]")
        ax[0].legend(["x", "y", "z"])
        ax[1].plot(t, ro / C.DEG); ax[1].set_ylabel("rotation [deg]")
        ax[1].legend(["roll", "pitch", "yaw"]); ax[1].set_xlabel("t [s]")
        plt.tight_layout(); plt.savefig("motion_cueing_selftest.png", dpi=110)
    except ImportError:
        pass
