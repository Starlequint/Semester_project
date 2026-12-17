"""
constants.py -- platform + motion-cueing constants for the Aeropoly
pneumatic Stewart platform (6 DMSP-40 PAMs, ITV2050 valves, RPi 4).

Source of every number: Drollinger semester report (June 2026) unless
marked  [TUNE]  (my starting guess, to be tuned on the real platform)
or      [CHECK] (must be verified against your code / hardware).

Units: SI everywhere (m, rad, s, m/s^2, rad/s).
Axes : x forward, y left, z up, right-handed; Euler ZYX (R = Rz Ry Rx),
       same convention as the IK in geometry.py.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
G = 9.81                                   # m/s^2
DEG = np.pi / 180.0

# ---------------------------------------------------------------------------
# Timing  (position ADC128D818: 6 ch x 12.2 ms = 73.2 ms -> max 13.67 Hz)
# ---------------------------------------------------------------------------
CONTROL_RATE_HZ = 13.0                     # control_loop.py rate
DT = 1.0 / CONTROL_RATE_HZ                 # ~0.077 s
NYQUIST_HZ = CONTROL_RATE_HZ / 2.0         # 6.5 Hz: no cue content above this

# ---------------------------------------------------------------------------
# Platform workspace (report: tested +-130 mm x/y, +-12 deg rot, z 50..325 mm)
# Limits used by the cueing are deliberately INSIDE the tested envelope:
# valve step response overshoots ~15 %, FF-only hysteresis error reaches
# 2-3 cm, and workspace.py will otherwise rescale the pose (distorting cues).
# ---------------------------------------------------------------------------
# Neutral pose = HOME of auto_sequence.py (tz = 0.185 m, muscles ~0.869 m, kappa ~13 %).
HOME_POSE = np.array([0.0, 0.0, 0.185, 0.0, 0.0, 0.0])   # x y z roll pitch yaw

MAX_TRANSLATION = np.array([0.080, 0.080, 0.030])        # m  around HOME  [TUNE]
MAX_ANGLE = np.array([8.0, 8.0, 8.0]) * DEG              # rad (roll,pitch,yaw) [TUNE]

# Muscle stroke, used by the safety watchdog (not by the cueing itself)
MUSCLE_L_MIN = 0.76                        # m, over-contraction -> e-stop (include 1cm margin)
MUSCLE_L_MAX = 1.00                        # m (workspace clamp)

# ---------------------------------------------------------------------------
# Actuation limits seen by the cueing (valve-dominated dynamics)
# Plots: ~12 deg or ~130 mm take ~1-1.5 s to settle with PID.
# ---------------------------------------------------------------------------
MAX_LINEAR_RATE = np.array([0.20, 0.20, 0.12])           # m/s    [TUNE]
MAX_ANGULAR_RATE = np.array([15.0, 15.0, 15.0]) * DEG    # rad/s  [TUNE]
OUTPUT_SMOOTHING_HZ = 1.5                  # LP on final pose; > this is not
                                           # trackable anyway [TUNE]

# Smallest motion the platform can actually reproduce: the PID freezes inside
# a 7 mm length deadband -> ~1 cm / ~1 deg residual.  Cues smaller than this
# are lost; keep gains high enough that important cues exceed it.
PLATFORM_DEADBAND_TRANSLATION = 0.010      # m
PLATFORM_DEADBAND_ROTATION = 1.0 * DEG     # rad

# ---------------------------------------------------------------------------
# Translational channel   (specific force -> high-passed -> 2nd-order washout)
#     x'' = gain * a_high - 2*zeta*wn*x' - wn^2 * x
# ---------------------------------------------------------------------------
TRANSLATION_GAIN = np.array([0.35, 0.35, 0.50])          # [TUNE] (surge, sway, heave)
TRANSLATION_NATURAL_FREQ_HZ = np.array([0.5, 0.5, 0.7])  # [TUNE]
TRANSLATION_DAMPING = 0.9 * np.ones(3)                   # zeta
# High-pass on specific force (complement of the tilt low-pass for x,y):
TILT_CUTOFF_HZ = 0.20                      # x,y split frequency
HEAVE_HP_CUTOFF_HZ = 0.20

# ---------------------------------------------------------------------------
# Rotational channel   (body angular velocity -> high-pass -> integrate)
# ---------------------------------------------------------------------------
ROTATION_GAIN = np.array([1.0, 1.0, 1.0])                # [TUNE]
ROTATION_HP_CUTOFF_HZ = np.array([0.30, 0.30, 0.20])     # [TUNE]
ROTATION_CHANNEL_MAX = np.array([4.0, 4.0, 8.0]) * DEG   # leaves room for tilt

# ---------------------------------------------------------------------------
# Tilt coordination (sustained surge/sway -> tilt, gravity does the rest)
#   roll  = TILT_SIGN[0] * atan2(f_y, f_z)
#   pitch = TILT_SIGN[1] * atan2(f_x, f_z)
# Defaults derived for x fwd / y left / z up, R = Rz Ry Rx:
#   +roll  = right side down, +pitch = nose down.
# [CHECK] verify signs on the real platform (see README at bottom of file).
# ---------------------------------------------------------------------------
TILT_SIGN = np.array([+1.0, -1.0])
TILT_GAIN = np.array([0.75, 0.75])                       # kept from your code
TILT_MAX = 5.0 * DEG                                     # [TUNE]
TILT_MAX_RATE = 3.0 * DEG                                # rad/s, below canal
                                                         # perception threshold


# ---------------------------------------------------------------------------
# --- Added after reading the control code (workspace.py, auto_sequence.py) ---
# ---------------------------------------------------------------------------
# The workspace is NOT a box.  Checked with workspace.py: each axis alone can
# reach ~10 deg / 100 mm, but all 6 axes together only reach ~25 % of that
# (L_MUSC_MIN = 0.78 m).  The limits above are therefore a compromise and the
# offline planner additionally applies clamp_pose_to_workspace() around HOME.
WORKSPACE_L_MIN = 0.80          # m, a bit stricter than workspace.py (0.78)
WORKSPACE_L_MAX = 1.00          # m

# Mapping from the cueing frame (x forward, y left, z up, right-handed, the
# frame of the aircraft body) to the PLATFORM frame of geometry.py.
# Identity assumes platform x = seat forward, y = left, z = up.
# [CHECK] See README_integration: enter a pose in the GUI and watch the seat.
# Must be a proper rotation / signed permutation with det = +1.
BODY_TO_PLATFORM = np.eye(3)

# Horizontal heading correction applied to the complete cue vector before
# sending it to the platform. 0 deg = body +X maps to platform +X; positive
# angles rotate toward platform +Y (left). The GUI slider can change this
# while planning a flight. Initial 90 deg correction addresses the observed
# forward-cue / left-side-lift mismatch; verify at low amplitude on hardware.
CUE_HEADING_OFFSET_DEG = 90.0

# Point whose motion the passenger feels (head / seat reference), in PLATFORM
# coordinates, relative to the platform-frame origin (centre of the attach
# plane, z = 0).  IK rotates about the origin, so a pitch of 6 deg moves a
# point 0.8 m above it by ~84 mm.  The planner compensates for this.
# [CHECK] measure your seat/head height above the attach plane.
SEAT_REFERENCE_POINT = np.array([0.0, 0.0, 0.0])         # m

# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------
# Valves (rise ~0.3 s, overshoot) + 13 Hz sensing + PAM friction delay the
# real motion.  Because the flight is known in advance we send the motion
# EARLY by this amount, relative to the video clock.  [TUNE] on the platform.
MOTION_LEAD_S = 0.35
PLAYER_RATE_HZ = 2 * CONTROL_RATE_HZ       # target updates; control loop reads
                                           # the newest one at 13 Hz
PRE_FLIGHT_HOME_S = 4.0                    # = HOME_DWELL_S in auto_sequence.py
POST_FLIGHT_REST_BLEND_S = 3.0             # inputs eased to "at rest" at the end
POST_FLIGHT_SETTLE_S = 10.0                # washout back to HOME before stopping
