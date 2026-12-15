#!/usr/bin/env python3
"""
video_to_trajectory.py

Estimate a *visual-motion proxy* trajectory from a cockpit-window video and
write the CSV format expected by flight_player.py:

    t,fx,fy,fz,p,q,r

IMPORTANT:
A monocular video cannot uniquely recover true aircraft acceleration or angular
rates. This tool estimates apparent camera/image motion and converts its
translational component into rough acceleration proxies using an assumed scene
depth. Treat the result as a visualization / tuning input, NOT flight data or
a validated motion-cue profile.

Assumed body axes for the output:
    x = forward, y = right, z = up
    fx/fy/fz = specific force [m/s^2], fz baseline = +9.81 m/s^2
    p/q/r = body angular rates [rad/s]

For a right-window view, image horizontal/vertical flow may not align with
aircraft axes. Review the plot and mapping options before using the CSV.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def smooth_signal(x, window):
    """Centered moving average; keeps array length unchanged."""
    window = max(1, int(window))
    if window == 1:
        return x.copy()
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="same")


def video_to_trajectory(
    video_path,
    csv_path,
    plot_path,
    assumed_depth_m=30.0,
    flow_scale=1.0,
    smoothing_s=0.35,
    max_features=500,
    fov_horizontal_deg=90.0,
    fov_vertical_deg=60.0,
    fx_from="image_x",
    fy_from="image_y",
    accel_limit=2.0,
    tail_seconds=0.0,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 1e-3:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 2 or height < 2:
        cap.release()
        raise RuntimeError("Video has invalid frame dimensions")

    # Approximate pinhole camera focal lengths from the user's assumed FOV.
    fx_px = width / (2.0 * np.tan(np.deg2rad(fov_horizontal_deg) / 2.0))
    fy_px = height / (2.0 * np.tan(np.deg2rad(fov_vertical_deg) / 2.0))
    dt = 1.0 / fps

    # Landing is near the end: seek straight to the last N seconds instead
    # of decoding/tracking the full video. --tail-seconds 0 processes all.
    start_frame = 0
    if tail_seconds and tail_seconds > 0 and total_frames > 0:
        start_frame = max(0, total_frames - int(round(tail_seconds * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    gray_prev = None
    points_prev = None
    rows = []
    visual_vx, visual_vy, camera_rot = [], [], []
    times = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # CSV time starts at zero at the beginning of the analyzed tail.
        t = frame_idx * dt
        times.append(t)

        flow_x = flow_y = rot_rad = 0.0
        if gray_prev is not None:
            if points_prev is None or len(points_prev) < 20:
                points_prev = cv2.goodFeaturesToTrack(
                    gray_prev, maxCorners=max_features, qualityLevel=0.01,
                    minDistance=8, blockSize=7
                )

            if points_prev is not None and len(points_prev) >= 8:
                next_pts, status, _err = cv2.calcOpticalFlowPyrLK(
                    gray_prev, gray, points_prev, None,
                    winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS |
                              cv2.TERM_CRITERIA_COUNT, 30, 0.01)
                )
                good0 = points_prev[status.reshape(-1) == 1]
                good1 = next_pts[status.reshape(-1) == 1]

                if len(good0) >= 8:
                    # Robust global affine estimate: translation + in-plane rotation
                    # + scale. This is image motion, not aircraft attitude.
                    M, inliers = cv2.estimateAffinePartial2D(
                        good0, good1, method=cv2.RANSAC,
                        ransacReprojThreshold=3.0
                    )
                    if M is not None:
                        flow_x = float(M[0, 2])
                        flow_y = float(M[1, 2])
                        rot_rad = float(np.arctan2(M[1, 0], M[0, 0]))

                    points_prev = good1.reshape(-1, 1, 2)
                else:
                    points_prev = None

        # Convert image displacement to approximate scene-relative velocity:
        # v ~= pixel_rate * assumed_depth / focal_length.
        # This is highly dependent on scene depth and camera direction.
        visual_vx.append(flow_x * fps * assumed_depth_m / fx_px * flow_scale)
        visual_vy.append(flow_y * fps * assumed_depth_m / fy_px * flow_scale)
        camera_rot.append(rot_rad * fps)
        gray_prev = gray
        frame_idx += 1

    cap.release()
    if frame_idx < 3:
        raise RuntimeError("Video is too short; need at least 3 frames")

    t = np.asarray(times)
    vx = np.asarray(visual_vx)
    vy = np.asarray(visual_vy)
    rot_rate = np.asarray(camera_rot)

    smooth_n = max(1, int(round(smoothing_s * fps)))
    vx_s = smooth_signal(vx, smooth_n)
    vy_s = smooth_signal(vy, smooth_n)
    rot_s = smooth_signal(rot_rate, smooth_n)

    # Differentiate smoothed visual velocity to get acceleration proxies.
    ax_proxy = smooth_signal(np.gradient(vx_s, dt), smooth_n)
    ay_proxy = smooth_signal(np.gradient(vy_s, dt), smooth_n)

    # Select which image-derived acceleration proxy goes to each body channel.
    source_map = {"image_x": ax_proxy, "image_y": ay_proxy, "zero": np.zeros_like(t)}
    fx = np.clip(source_map[fx_from], -accel_limit, accel_limit)
    fy = np.clip(source_map[fy_from], -accel_limit, accel_limit)
    fz = np.full_like(t, 9.81)

    # Affine image rotation is an apparent camera roll proxy only.
    # Pitch/yaw rates cannot be reliably separated from scene translation.
    p = np.clip(rot_s, -0.25, 0.25)
    q = np.zeros_like(t)
    r = np.zeros_like(t)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "fx", "fy", "fz", "p", "q", "r"])
        for i in range(len(t)):
            writer.writerow([
                f"{t[i]:.6f}", f"{fx[i]:.6f}", f"{fy[i]:.6f}",
                f"{fz[i]:.6f}", f"{p[i]:.6f}", f"{q[i]:.6f}", f"{r[i]:.6f}"
            ])

    # Plot both image-derived signals and what was actually written to CSV.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(t, vx_s, label="image-x apparent velocity")
    axes[0].plot(t, vy_s, label="image-y apparent velocity")
    axes[0].set_ylabel("proxy velocity [m/s]")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(t, ax_proxy, label="image-x acceleration proxy")
    axes[1].plot(t, ay_proxy, label="image-y acceleration proxy")
    axes[1].set_ylabel("proxy accel [m/s²]")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(t, fx, label="fx output")
    axes[2].plot(t, fy, label="fy output")
    axes[2].plot(t, p, label="p output [rad/s]")
    axes[2].plot(t, fz, label="fz = 9.81 baseline")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("CSV channels")
    axes[2].legend(ncol=2)
    axes[2].grid(True)

    fig.suptitle(
        "Video-derived visual-motion proxies (NOT recovered aircraft dynamics)\\n"
        f"Assumed scene depth={assumed_depth_m:g} m, FOV={fov_horizontal_deg:g}°x"
        f"{fov_vertical_deg:g}°, smoothing={smoothing_s:g} s"
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Processed {frame_idx} frames at {fps:.3f} fps ({t[-1]:.2f} s)")
    print(f"CSV:  {csv_path}")
    print(f"Plot: {plot_path}")
    print("WARNING: outputs are image-motion proxies, not true aircraft dynamics.")
    print(f"Peak |fx|={np.max(np.abs(fx)):.3f} m/s², "
          f"peak |fy|={np.max(np.abs(fy)):.3f} m/s², "
          f"peak |p|={np.max(np.abs(p)):.3f} rad/s")


def main():
    parser = argparse.ArgumentParser(
        description="Convert cockpit-window video into a visual-motion proxy CSV."
    )
    parser.add_argument("video", help="Input video file (e.g. landing.mp4)")
    parser.add_argument("-o", "--output", default=None, help="Output trajectory CSV")
    parser.add_argument("--plot", default=None, help="Output plot PNG")
    parser.add_argument("--depth", type=float, default=30.0,
                        help="Assumed average scene depth in metres (default: 30)")
    parser.add_argument("--flow-scale", type=float, default=1.0,
                        help="Scale apparent velocity/acceleration proxies")
    parser.add_argument("--smooth", type=float, default=0.35,
                        help="Smoothing window in seconds (default: 0.35)")
    parser.add_argument("--fov-x", type=float, default=90.0,
                        help="Horizontal camera FOV in degrees")
    parser.add_argument("--fov-y", type=float, default=60.0,
                        help="Vertical camera FOV in degrees")
    parser.add_argument("--max-accel", type=float, default=2.0,
                        help="Clamp proxy fx/fy to +/- this value in m/s²")
    parser.add_argument("--tail-seconds", type=float, default=0.0,
                        help="Analyze only the final N seconds (default 0 = entire video)")
    parser.add_argument("--fx-map", choices=["image_x", "image_y", "zero"],
                        default="image_x", help="Image-motion proxy mapped to fx")
    parser.add_argument("--fy-map", choices=["image_x", "image_y", "zero"],
                        default="image_y", help="Image-motion proxy mapped to fy")
    args = parser.parse_args()

    video = Path(args.video)
    output = Path(args.output) if args.output else video.with_name(video.stem + "_trajectory.csv")
    plot = Path(args.plot) if args.plot else video.with_name(video.stem + "_flight_plots.png")

    video_to_trajectory(
        video, output, plot,
        assumed_depth_m=args.depth,
        flow_scale=args.flow_scale,
        smoothing_s=args.smooth,
        fov_horizontal_deg=args.fov_x,
        fov_vertical_deg=args.fov_y,
        fx_from=args.fx_map,
        fy_from=args.fy_map,
        accel_limit=args.max_accel,
        tail_seconds=args.tail_seconds,
    )


if __name__ == "__main__":
    main()
