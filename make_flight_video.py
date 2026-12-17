#!/usr/bin/env python3
"""
make_flight_video.py -- synthetic out-the-window video from the SAME trajectory
CSV that drives the platform (so video and motion cannot disagree).

    python3 make_flight_video.py demo_flight.csv -o demo_flight.mp4
    python3 make_flight_video.py demo_flight.csv -o test.mp4 --res 640x360 --fps 20 --duration 20   # quick test
    python3 make_flight_video.py demo_flight.csv --snapshot 40 --out-png t40.png                   # one frame
    python3 make_flight_video.py flight_pose.csv --seat left                                       # passenger window

CSV: inputs (t,fx,fy,fz,p,q,r)  -> attitude/position dead-reckoned from them, or
     pose   (t,x,y,z,roll,pitch,yaw) -> used directly (better for long real flights).

SYNC with the platform (flight_player): the platform starts moving 4 s after the
GUI countdown ends.  The video begins with a LEAD-IN (default 14 s, static, big
counter) whose 0 is the first motion.  So: press PLAY when the GUI status shows
"départ dans 10 s" (10 s countdown + 4 s HOME hold = 14 s).  Different lead-in L:
press play when the countdown shows (L - 4) s.  A white/green square at the top
right turns green at motion start (useful to check sync on a camera recording).

Needs:  pip install numpy imageio imageio-ffmpeg pillow
"""
import argparse
import sys
import time

import numpy as np

import trajectory_tools as T

DEG = np.pi / 180


# ═════════════════════════════════════════════════════════════════════════════
# Scene
# ═════════════════════════════════════════════════════════════════════════════
HORIZON = np.array([208, 222, 236], np.float32)
ZENITH = np.array([55, 105, 190], np.float32)
SUN_DIR = np.array([0.55, -0.35, 0.55], np.float32); SUN_DIR /= np.linalg.norm(SUN_DIR)


def lerp(a, b, t):
    return a + (b - a) * t


class Camera:
    def __init__(self, w, h, hfov_deg, seat):
        self.w, self.h = w, h
        th = np.tan(np.radians(hfov_deg) / 2)
        u = (2 * (np.arange(w) + 0.5) / w - 1) * th
        v = -(2 * (np.arange(h) + 0.5) / h - 1) * th * h / w
        uu, vv = np.meshgrid(u, v)
        d = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3).astype(np.float32)
        self.dirs_cam = d / np.linalg.norm(d, axis=1, keepdims=True)
        fwd = {"forward": (1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0)}[seat]
        fwd = np.array(fwd, float); up = np.array([0, 0, 1.0]); right = np.cross(fwd, up)
        self.B = np.stack([right, up, fwd], axis=1)           # cam -> body

    def world_dirs(self, R_wb):
        return self.dirs_cam @ (R_wb @ self.B).T.astype(np.float32)


def render(cam_pos, dirs):
    """dirs: (N,3) unit world directions -> (N,3) uint8"""
    N = len(dirs)
    dx, dy, dz = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    # sky + sun
    k = np.clip(dz, 0, 1) ** 0.45
    img = lerp(HORIZON[None, :], ZENITH[None, :], k[:, None]).astype(np.float32)
    sun = np.clip(dirs @ SUN_DIR, 0, 1)
    img += (sun ** 400)[:, None] * np.array([255, 245, 200], np.float32) + (sun ** 20)[:, None] * 25
    # distant mountains (silhouette below a wavy elevation limit)
    az = np.arctan2(dy, dx)
    mh = 0.030 + 0.022 * np.sin(3 * az + 1) + 0.012 * np.sin(7 * az + 2) + 0.006 * np.sin(19 * az)
    m = (dz > 0) & (dz < mh)
    shade = 0.55 + 0.45 * np.clip(dz / np.maximum(mh, 1e-3), 0, 1)
    img[m] = lerp(np.array([92, 108, 128], np.float32), HORIZON, 0.45)[None, :] * shade[m, None]
    # ground
    g = dz < -1e-4
    cx, cy, cz = cam_pos
    t = np.full(N, np.inf, np.float32)
    t[g] = np.maximum(cz, 0.5) / -dz[g]
    hx = cx + t[g] * dx[g]; hy = cy + t[g] * dy[g]; dist = t[g]
    fine = np.exp(-dist / 500.0)
    chk = ((np.floor(hx / 250) + np.floor(hy / 250)) % 2)[:, None]
    c = lerp(np.array([62, 104, 52], np.float32), np.array([92, 128, 62], np.float32), chk)
    mean_c = np.array([77, 116, 57], np.float32)
    c = lerp(mean_c[None, :], c, np.exp(-dist / 7000.0)[:, None])        # no moire far away
    chk2 = ((np.floor(hx / 25) + np.floor(hy / 25)) % 2)[:, None]
    c = c * (1 - 0.10 * fine[:, None] * chk2)
    # roads on a 1 km grid
    road = ((np.abs((hx % 1000) - 500) < 5) | (np.abs((hy % 1000) - 500) < 5)) & (dist < 9000)
    c[road] = np.array([120, 118, 112], np.float32)
    # runway: x in [-150, 3500], |y| < 23
    rw = (hx > -150) & (hx < 3500) & (np.abs(hy) < 23)
    c[rw] = np.array([58, 58, 64], np.float32)
    mark = rw & (((np.abs(hy) < 0.6) & ((hx % 50) < 25)) | (np.abs(np.abs(hy) - 21.5) < 0.35))
    c[mark] = np.array([235, 235, 235], np.float32)
    thr = rw & (hx > 10) & (hx < 40) & (np.abs(hy) < 18) & ((np.floor(hy / 2) % 2) == 0)
    c[thr] = np.array([235, 235, 235], np.float32)
    fog = (1 - np.exp(-dist / 22000.0))[:, None]
    img[g] = lerp(c, HORIZON[None, :], fog)
    return np.clip(img, 0, 255).astype(np.uint8)


# ═════════════════════════════════════════════════════════════════════════════
# HUD
# ═════════════════════════════════════════════════════════════════════════════
def _font(size):
    from PIL import ImageFont
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def draw_hud(frame, t_flight, lead_left, speed_kmh, alt_m, roll_deg, pitch_deg, fonts, started):
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame); d = ImageDraw.Draw(im, "RGBA")
    W, H = im.size; small, big = fonts
    d.rectangle([0, H - int(H * 0.075), W, H], fill=(0, 0, 0, 120))
    txt = (f"t {max(t_flight, 0):6.1f} s     {speed_kmh:4.0f} km/h     alt {alt_m:5.0f} m"
           f"     roll {roll_deg:+5.1f}°   pitch {pitch_deg:+5.1f}°")
    d.text((int(W * 0.02), H - int(H * 0.062)), txt, fill=(255, 255, 255, 235), font=small)
    s = int(H * 0.05)
    d.rectangle([W - s - 12, 12, W - 12, 12 + s], fill=(60, 220, 90, 255) if started else (255, 255, 255, 255))
    if lead_left > 0:
        msg = f"DÉPART DANS {int(np.ceil(lead_left))}"
        w = d.textlength(msg, font=big)
        d.text(((W - w) / 2, H * 0.12), msg, fill=(255, 255, 255, 240), font=big, stroke_width=3, stroke_fill=(0, 0, 0, 200))
    return np.asarray(im)


# ═════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter, description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("-o", "--out", default="flight.mp4")
    ap.add_argument("--res", default="854x480")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--fov", type=float, default=80.0, help="horizontal field of view [deg]")
    ap.add_argument("--seat", choices=["forward", "left", "right"], default="forward")
    ap.add_argument("--eye-height", type=float, default=2.5, help="eye height above the wheels [m]")
    ap.add_argument("--lead-in", type=float, default=14.0, help="static countdown before motion [s]")
    ap.add_argument("--tail", type=float, default=5.0, help="hold the last frame [s]")
    ap.add_argument("--start", type=float, default=0.0, help="render from this flight time [s] (no lead-in)")
    ap.add_argument("--duration", type=float, help="render only this many seconds of flight")
    ap.add_argument("--deg", action="store_true", help="pose CSV angles are in degrees")
    ap.add_argument("--snapshot", type=float, help="write one PNG at this flight time and exit")
    ap.add_argument("--out-png", default="snapshot.png")
    ap.add_argument("--no-hud", action="store_true")
    a = ap.parse_args()

    W, H = (int(v) for v in a.res.lower().split("x"))
    tr = T.load_trajectory_any(a.csv, deg=a.deg)
    t_tr, T_end = tr["t"], float(tr["t"][-1])
    cam = Camera(W, H, a.fov, a.seat)
    fonts = (_font(max(12, H // 28)), _font(max(24, H // 7)))
    eye = np.array([0.0, 0.0, a.eye_height])

    def frame_at(t_flight, lead_left=0.0):
        k = int(np.clip(np.searchsorted(t_tr, t_flight), 0, len(t_tr) - 1))
        R, p, v = tr["R"][k], tr["pos"][k], tr["vel"][k]
        pos = p + R @ eye
        img = render(pos, cam.world_dirs(R)).reshape(H, W, 3)
        if a.no_hud:
            return img
        e = T.R_to_euler(R)
        return draw_hud(img, t_flight, lead_left, np.linalg.norm(v[:2]) * 3.6, p[2],
                        np.degrees(e[0]), np.degrees(-e[1]), fonts, lead_left <= 0)

    if a.snapshot is not None:
        from PIL import Image
        Image.fromarray(frame_at(a.snapshot)).save(a.out_png); print("wrote", a.out_png); return

    import imageio
    t0 = a.start
    t1 = min(T_end, t0 + a.duration) if a.duration else T_end
    lead = a.lead_in if a.start == 0 else 0.0
    n_lead, n_fly, n_tail = int(lead * a.fps), int((t1 - t0) * a.fps), int(a.tail * a.fps)
    total = n_lead + n_fly + n_tail
    print(f"{W}x{H} @ {a.fps:g} fps: {lead:g}s lead-in + {t1 - t0:.0f}s flight + {a.tail:g}s hold = {total} frames")
    wr = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=7, macro_block_size=1,
                            pixelformat="yuv420p", ffmpeg_log_level="error")
    tic = time.time()
    for i in range(total):
        if i < n_lead:
            img = frame_at(0.0, lead_left=lead - i / a.fps)
        elif i < n_lead + n_fly:
            img = frame_at(t0 + (i - n_lead) / a.fps)
        else:
            img = frame_at(t1)
        wr.append_data(img)
        if i % 100 == 0 and i:
            el = time.time() - tic
            print(f"  {i}/{total}  ({el:.0f}s, ~{el / i * (total - i):.0f}s left)", flush=True)
    wr.close()
    print("wrote", a.out)


if __name__ == "__main__":
    main()