#!/usr/bin/env python3
"""
VS_stop_sign: ROS2 Humble node for visual servoing on a stop-sign-like shape.

Changes in this version:
- Assume the detected black line has a known physical length (KNOWN_LINE_LEN_CM).
- Fit the line with RANSAC, then recover the *inlier segment endpoints*.
- Compute the midpoint of that segment.
- Publish the vector FROM the frame center TO the segment midpoint in centimeters.
  (msg.x = dx_cm to the right, msg.y = dy_cm downward, msg.z = line angle [rad])
"""

from __future__ import annotations
import math
from typing import Optional, Tuple

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3

# ================== Config (edit to taste) ==================
SENSOR_ID = 0
FPS = 25
OUT_W, OUT_H = 1640, 1232

GST_PIPELINE = (
    f"nvarguscamerasrc sensor_id={SENSOR_ID} "
    "aelock=1 "
    'exposuretimerange="32000000 32000000" '
    'gainrange="2 4" '
    "! video/x-raw(memory:NVMM),"
    f"width=(int){OUT_W}, height=(int){OUT_H},"
    f"format=(string)NV12,framerate=(fraction){FPS}/1 ! "
    "nvvidconv quality=50000 ! video/x-raw,format=(string)BGRx ! appsink"
)

# Template: white shape on black background
TEMPLATE_PATH = "/home/cv_ws/src/visual_servoing/visual_servoing/connector.png"
SCORE_THR = 0.50
MIN_AREA = 20000

# Circle ROI scale (inside shape’s min enclosing circle)
CIRCLE_SCALE = 0.75

# Optional center crop (preprocessing). 0 disables.
CENTER_CROP_SIDE = 1000
CENTER_CROP_XSHIFT = 100

# Initialization attempts for shape detection
INIT_MAX_FRAMES = 50

# Visualization flag
VISUALIZE = 1

# NEW: Known physical length of the black line (centimeters)
KNOWN_LINE_LEN_CM = 10.0

COLOR_LOW = (60, 65, 60)
COLOR_HIGH = (150, 255, 255)

# --- Camera intrinsics (pixels) ---
F_PX = 1068.645  # calibrated focal length in pixels
# If you have the principal point from calibration, set them; otherwise None uses the (cropped) image center.
CX_PX = None
CY_PX = None
# ===========================================================


# ----------------- Utility functions -----------------

def load_template_contour(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Template image not found: {path}")
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("No contour found in template image.")
    return max(cnts, key=cv2.contourArea)


def color_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array(COLOR_LOW, np.uint8)
    hi = np.array(COLOR_HIGH, np.uint8)
    m = cv2.inRange(hsv, lo, hi)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    return m


def shape_mask_from_match(
    bgr: np.ndarray,
    template_cnt: np.ndarray,
    score_thr: float = 0.03,
    min_area: int = 2000,
) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 2
    )
    cnts, _ = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_KCOS)

    best: Optional[Tuple[float, np.ndarray]] = None
    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        score = cv2.matchShapes(c, template_cnt, cv2.CONTOURS_MATCH_I1, 0.0)
        if best is None or score < best[0]:
            best = (score, c)

    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    if best is not None and best[0] < score_thr:
        c = cv2.convexHull(best[1])
        cv2.drawContours(mask, [c], -1, 255, thickness=-1)
        k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    return mask  # 0 if not found


def build_circle_mask_from_shape(shape_mask: np.ndarray, scale: float = 1.0) -> Optional[np.ndarray]:
    cnts, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    (x_f, y_f), r_f = cv2.minEnclosingCircle(c)
    r = int(max(1, round(r_f * scale)))
    circle = np.zeros_like(shape_mask)
    cv2.circle(circle, (int(round(x_f)), int(round(y_f))), r, 255, thickness=-1)
    return circle


def axis_from_hull_diameter(
    shape_mask: np.ndarray, frame_shape: Tuple[int, int, int]
) -> Optional[Tuple[Tuple[int, int], float, Tuple[Tuple[int, int], Tuple[int, int]]]]:
    """Use the farthest pair of convex-hull points as the shape axis.
    Returns: center (cx,cy), angle_deg [0,180), (p1,p2) axis endpoints across frame.
    """
    cnts, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c, returnPoints=True).reshape(-1, 2).astype(np.float32)
    if len(hull) < 2:
        return None

    M = cv2.moments(c)
    if M["m00"] <= 1e-9:
        return None
    cx, cy = M["m10"]/M["m00"], M["m01"]/M["m00"]

    # farthest pair (O(n^2) but tiny for a hull)
    maxd, h1, h2 = -1.0, None, None
    for i in range(len(hull)):
        diff = hull - hull[i]
        d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
        j = int(np.argmax(d2))
        if d2[j] > maxd:
            maxd, h1, h2 = float(d2[j]), hull[i], hull[j]

    vx, vy = (h2[0] - h1[0]), (h2[1] - h1[1])
    angle_deg = (math.degrees(math.atan2(vy, vx)) + 180.0) % 180.0

    # extend axis across frame, centered at centroid
    h, w = frame_shape[:2]
    L = 0.5 * min(w, h)
    n = math.hypot(vx, vy)
    ux, uy = (vx / n, vy / n) if n > 1e-6 else (1.0, 0.0)
    p1 = (int(np.clip(cx - ux * L, 0, w - 1)), int(np.clip(cy - uy * L, 0, h - 1)))
    p2 = (int(np.clip(cx + ux * L, 0, w - 1)), int(np.clip(cy + uy * L, 0, h - 1)))
    return (int(round(cx)), int(round(cy))), angle_deg, (p1, p2)


def fit_line_ransac_with_segment(
    mask: np.ndarray,
    max_iters: int = 150,
    dist_thr: float = 2.5,
    subsample_max: int = 4000,
    min_inliers: int = 250,
    early_stop_inlier_ratio: float = 0.65,
):
    """
    Returns:
      seg_p1, seg_p2: endpoints of the inlier *segment* (float, float)
      raw_deg, raw_rad, acute_deg, acute_rad
      inlier_count
    """
    ys, xs = np.where(mask > 0)
    if xs.size < 2:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)

    # subsample for speed
    if len(pts) > subsample_max:
        idx = np.random.choice(len(pts), subsample_max, replace=False)
        P = pts[idx]
    else:
        P = pts

    best_idx = None
    best_cnt = 0
    n = len(P)
    if n < 2:
        return None

    rng = np.random.default_rng()
    for _ in range(max_iters):
        i1, i2 = rng.integers(0, n, size=2)
        if i1 == i2:
            continue
        p1 = P[i1]
        p2 = P[i2]
        v = p2 - p1
        nv = np.hypot(v[0], v[1])
        if nv < 1e-6:
            continue
        v = v / nv  # normalize
        # signed perpendicular distances: |(P - p1) x v|
        d = np.abs((P[:, 0] - p1[0]) * v[1] - (P[:, 1] - p1[1]) * v[0])
        inl = np.where(d <= dist_thr)[0]
        cnt = inl.size
        if cnt > best_cnt:
            best_cnt, best_idx = cnt, inl
            if cnt >= early_stop_inlier_ratio * n:
                break

    if best_idx is None or best_cnt < min_inliers:
        return None

    inliers = P[best_idx].reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(inliers, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = float(vx), float(vy), float(x0), float(y0)

    # Unit direction
    norm = math.hypot(vx, vy)
    ux, uy = (vx / norm, vy / norm) if norm > 1e-6 else (1.0, 0.0)

    # Project inlier points onto the line to recover *segment* endpoints
    Qi = inliers[:, 0, :]  # (M, 2)
    # t = dot(Q - p0, u)
    t = (Qi[:, 0] - x0) * ux + (Qi[:, 1] - y0) * uy
    tmin, tmax = float(np.min(t)), float(np.max(t))
    seg_p1 = (x0 + tmin * ux, y0 + tmin * uy)
    seg_p2 = (x0 + tmax * ux, y0 + tmax * uy)

    raw_deg = (math.degrees(math.atan2(vy, vx)) + 180.0) % 180.0
    raw_rad = math.radians(raw_deg)
    acute_deg = raw_deg if raw_deg <= 90.0 else raw_deg - 180.0
    acute_rad = math.radians(acute_deg)
    return seg_p1, seg_p2, raw_deg, raw_rad, acute_deg, acute_rad, best_cnt

# --- add near your imports/utilities ---
def acute_angle_diff_rad(line_deg: float, connector_deg: float) -> float:
    """Return smallest signed diff (line - connector) in radians, in [-pi/2, pi/2]."""
    delta_deg = ((line_deg - connector_deg + 90.0) % 180.0) - 90.0
    return math.radians(delta_deg)



# ----------------- ROS2 Node -----------------
class VSStopSign(Node):
    def __init__(self):
        super().__init__("vs_stop_sign")
        self.get_logger().info("VS_stop_sign node starting…")

        # Load template contour
        try:
            self.template_cnt = load_template_contour(TEMPLATE_PATH)
        except Exception as e:
            self.get_logger().error(f"Template load failed: {e}")
            raise

        # Video capture
        self.cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            self.get_logger().warn("GStreamer failed to open. Check pipeline/camera.")

        # One-time state
        self.did_try_freeze = False
        self.init_attempts = 0
        self.frozen_shape_mask: Optional[np.ndarray] = None
        self.frozen_circle_mask: Optional[np.ndarray] = None
        self.shape_center: Optional[Tuple[int, int]] = None
        self.shape_axis_pts: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        self.shape_angle_deg: Optional[float] = None

        # Publishers
        self.vec_pub = self.create_publisher(Vector3, "/vs_stop_sign", 10)

        # Timer
        period = max(0.001, 1.0 / float(FPS))
        self.timer = self.create_timer(period, self.tick)

    def destroy_node(self):
        try:
            if self.cap:
                self.cap.release()
        finally:
            if VISUALIZE > 0:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            super().destroy_node()

    # ------------- Main loop -------------
    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn("No frame from camera.")
            return

        # Optional center crop
        h, w = frame.shape[:2]
        if CENTER_CROP_SIDE > 0:
            side = min(CENTER_CROP_SIDE, w, h)
            x0 = (w - side) // 2 + CENTER_CROP_XSHIFT
            y0 = (h - side) // 2
            x0 = max(0, min(x0, w - side))
            y0 = max(0, min(y0, h - side))
            frame = frame[y0 : y0 + side, x0 : x0 + side]
            h, w = frame.shape[:2]

        # Ensure BGR
        bgr = (
            cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            if frame.ndim == 3 and frame.shape[2] == 4
            else frame
        )
        overlay = bgr.copy()

        # ---------- One-time shape matching (multi-frame init) ----------
        if not self.did_try_freeze:
            shape_m = shape_mask_from_match(
                bgr, self.template_cnt, score_thr=SCORE_THR, min_area=MIN_AREA
            )

            if np.count_nonzero(shape_m) > 0:
                self.did_try_freeze = True
                self.frozen_shape_mask = shape_m
                self.frozen_circle_mask = build_circle_mask_from_shape(
                    shape_m, scale=CIRCLE_SCALE
                )

                # Use hull-diameter axis
                res = axis_from_hull_diameter(self.frozen_shape_mask, bgr.shape)
                if res is not None:
                    self.shape_center, self.shape_angle_deg, self.shape_axis_pts = res
                else:
                    self.get_logger().warn("Axis estimation failed (hull).")
            else:
                self.init_attempts += 1
                if self.init_attempts >= INIT_MAX_FRAMES:
                    self.get_logger().error(
                        f"Failed to detect shape after {INIT_MAX_FRAMES} frames; shutting down."
                    )
                    rclpy.shutdown()
                    return
                # Not ready yet; wait for next frame
                if VISUALIZE > 0:
                    cv2.putText(
                        overlay,
                        f"Detecting shape... ({self.init_attempts}/{INIT_MAX_FRAMES})",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2,
                        cv2.LINE_AA,
                    )
                return

        # ---------- Per-frame processing inside the frozen circle ----------
        black_m = color_mask(bgr)

        if self.frozen_circle_mask is None:
            inside_mask = black_m
            circle_outline = None
        else:
            inside_mask = cv2.bitwise_and(black_m, self.frozen_circle_mask)
            circle_outline = cv2.Canny(self.frozen_circle_mask, 50, 150)

        fit = fit_line_ransac_with_segment(
            inside_mask,
            max_iters=150,
            dist_thr=2.5,
            subsample_max=4000,
            min_inliers=250,
            early_stop_inlier_ratio=0.65,
        )

        # Draw shape axis (cyan) for reference (optional)
        if self.shape_axis_pts is not None and VISUALIZE > 0:
            p1, p2 = self.shape_axis_pts
            cv2.line(overlay, p1, p2, (255, 255, 0), 2, cv2.LINE_AA)
        if VISUALIZE > 0:
            # Frame center marker
            frame_center = (int(w // 2), int(h // 2))
            cv2.drawMarker(overlay, frame_center, (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

        text_line = "center→mid vec: N/A"
        if fit is not None:
            (sx1, sy1), (sx2, sy2), raw_deg, raw_rad, line_actual_deg, line_actual_rad, _ = fit
            # segment endpoints (rounded for draw)
            ep1 = (int(round(sx1)), int(round(sy1)))
            ep2 = (int(round(sx2)), int(round(sy2)))

            # Midpoint of the black line segment
            mid_x = 0.5 * (sx1 + sx2)
            mid_y = 0.5 * (sy1 + sy2)
            mid_pt = (int(round(mid_x)), int(round(mid_y)))

            # --- Segment length in pixels (s_px) ---
            seg_len_px = math.hypot(sx2 - sx1, sy2 - sy1)

            # --- Choose principal point (center) in current (possibly cropped) image coords ---
            cx = CX_PX if CX_PX is not None else (w * 0.5)
            cy = CY_PX if CY_PX is not None else (h * 0.5)

            # Vector FROM principal point to segment midpoint (pixels)
            dx_px = (mid_x - cx)
            dy_px = (mid_y - cy)

            if self.shape_angle_deg is not None:
                rel_rad = acute_angle_diff_rad(raw_deg, self.shape_angle_deg)
                angle_out_rad = rel_rad
            else:
                angle_out_rad = raw_rad  # fallback to absolute line angle

            # --- Depth (cm) via pinhole model using known physical length ---
            # Z = f_px * L_cm / s_px   (assumes the black line is fronto-parallel to camera)
            if seg_len_px > 1e-6:
                Z_cm = (F_PX * KNOWN_LINE_LEN_CM) / seg_len_px

                # Convert pixel offsets to centimeters at depth Z
                dx_cm = dx_px * (Z_cm / F_PX)
                dy_cm = dy_px * (Z_cm / F_PX)
                mag_cm = math.hypot(dx_cm, dy_cm)

                # Publish (dx_cm, dy_cm, angle_rad) in drone body frame
                msg = Vector3()
                msg.x = float(dy_cm/100)    # to meters
                msg.y = float(-dx_cm/100)    # use -dy_cm if you want y-up world
                msg.z = float(angle_out_rad) # keep angle in radians
                self.vec_pub.publish(msg)

                text_line = (
                    f"center→mid: (dx={dx_cm:.2f} cm, dy={dy_cm:.2f} cm), "
                    f"|v|={mag_cm:.2f} cm, Z≈{Z_cm:.1f} cm, θ={angle_out_rad:.1f}°"
                )
            else:
                text_line = "center→mid: segment too short for metric scale"

            if VISUALIZE > 0:
                # Draw the detected inlier segment
                cv2.line(overlay, ep1, ep2, (0, 0, 255), 3, cv2.LINE_AA)
                # Draw midpoint
                cv2.circle(overlay, mid_pt, 6, (0, 255, 0), -1, cv2.LINE_AA)
                # Draw arrow from frame center to midpoint
                cv2.arrowedLine(
                    overlay,
                    (int(round(cx)), int(round(cy))),
                    mid_pt,
                    (255, 0, 255),
                    3,
                    tipLength=0.15,
                    line_type=cv2.LINE_AA,
                )

        # Compose visualization
        if VISUALIZE > 0:
            vis = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0.0)
            if circle_outline is not None:
                vis[circle_outline > 0] = (255, 255, 255)
            cv2.putText(
                vis, text_line, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
            )

            cv2.imshow("Overlay", cv2.resize(vis, None, fx=0.5, fy=0.5))
            if VISUALIZE > 1:
                stacked = np.hstack(
                    [
                        cv2.cvtColor(
                            (
                                self.frozen_circle_mask
                                if self.frozen_circle_mask is not None
                                else np.zeros_like(inside_mask)
                            ),
                            cv2.COLOR_GRAY2BGR,
                        ),
                        cv2.cvtColor(black_m, cv2.COLOR_GRAY2BGR),
                        cv2.cvtColor(inside_mask, cv2.COLOR_GRAY2BGR),
                    ]
                )
                cv2.imshow("Masks (circle | black | inside)", cv2.resize(stacked, None, fx=0.5, fy=0.5))
            cv2.waitKey(1)


# ----------------- Entrypoint -----------------

def main(args=None):
    rclpy.init(args=args)
    node = VSStopSign()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
