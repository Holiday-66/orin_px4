#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3

import cv2, numpy as np, math, time


# ─── Camera pipeline ───────────────────────────────────────────────────────────
SENSOR_ID  = 0          # 0 for CAM0, 1 for CAM1 on Xavier/Orin
FPS        = 25         # camera fps
OUT_W, OUT_H = 1640, 1232  # final frame size
VIS_SCALE = 0.5  # for visualization

# gst_pipeline = (
#     f"nvarguscamerasrc sensor_id={SENSOR_ID} ! video/x-raw(memory:NVMM),"
#     f"width=(int){OUT_W}, height=(int){OUT_H},"
#     f"format=(string)NV12,framerate=(fraction){FPS}/1 !"
#     "nvvidconv ! video/x-raw,format=(string)BGRx ! appsink"
# )

gst_pipeline = (
    f"nvarguscamerasrc sensor_id={SENSOR_ID} "
    # --- manual exposure settings ---
    "aelock=1 "
    'exposuretimerange="32000000 32000000" '  # min 13000, max 683709000 in ns
    'gainrange="4 6" '                 # gain range 1.0 - 10.625
    # ----------------------------------
    "! video/x-raw(memory:NVMM),"
    f"width=(int){OUT_W}, height=(int){OUT_H},"
    f"format=(string)NV12,framerate=(fraction){FPS}/1 ! "
    "nvvidconv quality=50000 ! video/x-raw,format=(string)BGRx ! appsink"
)

# ─── Detection parameters (unchanged) ──────────────────────────────────────────
MIN_R, MIN_AREA         = 20, 500
SCORE_THR, FILL_THR     = 0.06, 0.5
W_SHAPE, W_CENTER, W_PRED, W_RAD = 1.0, 0.8, 1.5, 1.0
F_PX         = 1068.645      # calibrated focal length in px
diag    = math.hypot(OUT_W, OUT_H)

def template_contour(path: str):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    _, bw = cv2.threshold(g, 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(bw,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=cv2.contourArea)

def score_candidate(x, y, r, s_shape, prev_c, prev_r):
    s_center = math.hypot(x - OUT_W/2, y - OUT_H/2) / diag
    if prev_c is not None:
        s_pred = math.hypot(x - prev_c[0], y - prev_c[1]) / (prev_r + 1e-6)
        s_rad  = abs(r - prev_r) / (prev_r + 1e-6)
    else:
        s_pred, s_rad = 0.5, 0.5

    s_tot = (W_SHAPE*(1 - s_shape) +
             W_CENTER*s_center +
             W_PRED*s_pred +
             W_RAD*s_rad)
    return s_tot, s_center, s_pred, s_rad

class VS_node(Node):
    def __init__(self):
        super().__init__('VS_node')
        # declare and read debug parameter
        self.declare_parameter('debug', 0)
        self.declare_parameter('mode', 0)
        self.declare_parameter('diameter', 60.0)
        self.declare_parameter('template_path', "/home/cv_ws/src/visual_servoing/visual_servoing/circle.png")
        self.debug = self.get_parameter('debug').value
        self.mode = self.get_parameter('mode').value
        self.template_path = self.get_parameter('template_path').value
        self.CNT = template_contour(self.template_path)
        self.R_REAL = (self.get_parameter('diameter').value / 2) / 1000  # in meters

        print(self.R_REAL)
        print(self.template_path)

        # publisher for dx, dy, Z_surface
        self.pub = self.create_publisher(Vector3, 'center_offset', 10)

        self.cap = cv2.VideoCapture(
            gst_pipeline,
            cv2.CAP_GSTREAMER
        )

        if not self.cap.isOpened():
            self.get_logger().error("Could not open Jetson camera")
            rclpy.shutdown()
            return

        # state
        self.prev_c = None
        self.prev_r = None
        self.frame_id = 0
        self.t0 = time.time()

        # timer-driven processing at ~FPS
        self.create_timer(1.0 / FPS, self.process_frame)

    def process_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().error("Frame grab failed, exiting.")
            rclpy.shutdown()
            return
        
        side = 1000

        x0 = (OUT_W - side) // 2
        y0 = (OUT_H - side) // 2

        x_shift = 100
        # y_shift = 100
        frame = frame[y0:y0+side, x0 + x_shift:x0 + x_shift + side]

        self.frame_id += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        gray = cv2.GaussianBlur(gray, (9,9), 1.5)

        # threshold + contours
        # _, bw = cv2.threshold(gray, 0, 255,
        #                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # bw = cv2.adaptiveThreshold(gray, 255,
        #                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        #                    cv2.THRESH_BINARY, 21, 2)
        
        bw = cv2.adaptiveThreshold(gray, 255,
                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY_INV, 31, 2)

        # cnts, _ = cv2.findContours(bw,
        #                     cv2.RETR_EXTERNAL,
        #                     cv2.CHAIN_APPROX_TC89_KCOS)

        cnts, _ = cv2.findContours(bw,
                            cv2.RETR_TREE,
                            cv2.CHAIN_APPROX_SIMPLE)

        best = None
        for cnt in cnts:
            if cv2.contourArea(cnt) < MIN_AREA:
                continue
            s_shape = cv2.matchShapes(cnt, self.CNT,
                                      cv2.CONTOURS_MATCH_I1, 0)
            if s_shape >= SCORE_THR:
                continue

            (x_f, y_f), r_f = cv2.minEnclosingCircle(cnt)
            x, y, r = int(round(x_f)), int(round(y_f)), int(round(r_f))
            if r < MIN_R or r > side // 2:
                continue

            s_tot, s_center, s_pred, s_rad = score_candidate(
                x, y, r, s_shape, self.prev_c, self.prev_r)

            if best is None or s_tot < best[0]:
                best = (s_tot, x, y, r,
                        1 - s_shape, s_center, s_pred, s_rad)
                
        if self.debug > 1:
            vis_cnts = frame.copy()
            cv2.drawContours(vis_cnts, cnts, -1, (0, 255, 0), 2)
            cv2.imshow("Contours", cv2.resize(vis_cnts, None, fx=VIS_SCALE, fy=VIS_SCALE))
        
        if self.debug > 0:
            vis = frame.copy()

        if best:
            sT, x, y, r, ss, sc, sp, sr = best

            # compute distance and offsets
            Z_center  = (F_PX * self.R_REAL) / r
            Z_surface = Z_center - self.R_REAL
            dx_px = x - side/2
            dy_px = y - side/2
            dx = dx_px * Z_center / F_PX
            dy = dy_px * Z_center / F_PX

            # publish dx, dy, Z_surface
            msg = Vector3(x=dy, y=-dx, z=Z_surface)
            self.pub.publish(msg)

            # optionally visualize
            if self.debug > 0:
                overlay = vis.copy()                       # keep original frame in vis
                cv2.circle(overlay, (x, y), r, (0, 255, 0), -1)  # -1  ⇒  filled

                # --- 2) blend it back with some transparency ---
                alpha = 0.35                               # 0 = invisible, 1 = solid green
                vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)

                cv2.circle(vis, (x, y), r, (0, 255, 0), 2)
                cv2.circle(vis, (x, y), 3, (0, 0, 255), -1)
                txt = (f"Dist={Z_surface:5.1f}m  "
                       f"dx={dx:+.5f}m dy={dy:+.5f}m  "
                       f"Tot={sT:.3f} S={ss:.3f} "
                       f"Cen={sc:.2f} Pred={sp:.2f} Rad={sr:.2f}")
                cv2.putText(vis, txt, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 2)

            # update history
            self.prev_c, self.prev_r = (x, y), r
        else:
            self.prev_c = self.prev_r = None

        if self.debug > 0:
            cv2.imshow("2-layer + radius (Jetson CSI)", cv2.resize(vis, None, fx=VIS_SCALE, fy=VIS_SCALE))
            if cv2.waitKey(1) & 0xFF == 27:
                self.get_logger().info("ESC pressed, shutting down.")
                rclpy.shutdown()

    def destroy_node(self):
        super().destroy_node()
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()

def main(args=None):
    rclpy.init(args=args)
    node = VS_node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
