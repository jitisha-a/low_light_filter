#!/usr/bin/env python3
"""
demo_viewer.py - side-by-side demo window for recording the README / LinkedIn video.

Left:  raw camera frame
Right: adaptive pipeline output, with marker outline, ID, path taken (LIGHT/HEAVY),
       smoothed brightness and processing time.

Optional: drives the robot forward slowly and stops when the target ID is detected.

Parameters follow the final report (Table 1, Algorithms 1-3). If your own
bench_adaptive / node code differs, paste your functions over the ones below.

Run (laptop):
    conda activate zerodce++_env
    source /opt/ros/jazzy/setup.bash
    python3 demo_viewer.py
Keys:  q = quit,  s = save screenshot,  g = start/stop driving (if DRIVE = True)
"""
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CompressedImage

# ---------------- settings ----------------
USE_COMPRESSED = True                # subscribe to /image_raw/compressed (lighter over WiFi)
RAW_TOPIC = "/image_raw"
COMPRESSED_TOPIC = "/image_raw/compressed"

ZERODCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lowlight_aruco")   # folder with zerodce_net.py
ZERODCE_WEIGHTS = os.path.join(ZERODCE_DIR, "weights", "Epoch99.pth")
SCALE_FACTOR = 12                    # fixed by the pretrained checkpoint, do not change
USE_GPU = True

TARGET_ID = 23
BRIGHTNESS_THRESHOLD = 24.0
HYSTERESIS = 2.0
SMOOTH_FRAMES = 15

DISPLAY_SCALE = 1.5                  # enlarge window for a sharper recording
HOLD_DETECTION_S = 0.6               # keep "DETECTED" banner up briefly so it's visible on video

DRIVE = True                        # True = drive forward and stop on detection
DRIVE_SPEED = -0.01                  # m/s (negative = reverse)
CMD_VEL_TOPIC = "/cmd_vel"
USE_TWIST_STAMPED = True            # check with: ros2 topic info /cmd_vel
# ------------------------------------------

# ---------- classical enhancement stage (Algorithm 1) ----------
_clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))


def classical_stage(gray, use_nlm=True):
    lo, hi = np.percentile(gray, (1, 99))
    if hi > lo:
        out = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    else:
        out = gray.copy()
    if use_nlm:
        out = cv2.fastNlMeansDenoising(out, None, h=15, templateWindowSize=7, searchWindowSize=21)
    out = _clahe.apply(out)
    blur = cv2.GaussianBlur(out, (0, 0), 3)
    out = cv2.addWeighted(out, 2.5, blur, -1.5, 0)   # unsharp mask, amount 1.5
    return out


# ---------- ArUco detector (tuned, Table 1) ----------
def make_detector():
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshConstant = 3
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 35
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate = 0.02
    params.polygonalApproxAccuracyRate = 0.04
    params.errorCorrectionRate = 0.7
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.ArucoDetector(dictionary, params)


# ---------- learned enhancement stage (Algorithm 2) ----------
class ZeroDCE:
    def __init__(self):
        sys.path.insert(0, ZERODCE_DIR)
        import zerodce_net as model  # vendored Zero-DCE++ model.py
        self.device = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
        self.net = model.enhance_net_nopool(SCALE_FACTOR).to(self.device)
        self.net.load_state_dict(torch.load(ZERODCE_WEIGHTS, map_location=self.device))
        self.net.eval()

    @torch.no_grad()
    def __call__(self, bgr):
        h = (bgr.shape[0] // SCALE_FACTOR) * SCALE_FACTOR
        w = (bgr.shape[1] // SCALE_FACTOR) * SCALE_FACTOR
        rgb = cv2.cvtColor(bgr[:h, :w], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        enhanced, _ = self.net(x)
        out = (enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        if gray.shape != bgr.shape[:2]:
            gray = cv2.resize(gray, (bgr.shape[1], bgr.shape[0]))
        return gray


# ---------- adaptive pipeline (Algorithm 3) ----------
class Adaptive:
    def __init__(self):
        self.zdce = ZeroDCE()
        self.detector = make_detector()
        self.hist = deque(maxlen=SMOOTH_FRAMES)
        self.dark_mode = False

    def detect(self, img):
        corners, ids, _ = self.detector.detectMarkers(img)
        return corners, ids

    def found(self, ids):
        return ids is not None and TARGET_ID in ids.flatten()

    def heavy(self, bgr):
        img = classical_stage(self.zdce(bgr), use_nlm=True)
        return img, *self.detect(img)

    def light(self, bgr):
        img = classical_stage(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), use_nlm=False)
        return img, *self.detect(img)

    def __call__(self, bgr):
        self.hist.append(float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean()))
        b = sum(self.hist) / len(self.hist)
        if self.dark_mode and b > BRIGHTNESS_THRESHOLD + HYSTERESIS:
            self.dark_mode = False
        elif not self.dark_mode and b < BRIGHTNESS_THRESHOLD:
            self.dark_mode = True

        if self.dark_mode:
            img, corners, ids = self.heavy(bgr)
            path = "HEAVY (dark)"
        else:
            img, corners, ids = self.light(bgr)
            path = "LIGHT"
            if not self.found(ids):
                img, corners, ids = self.heavy(bgr)
                path = "LIGHT -> HEAVY (fallback)"
        return img, corners, ids, path, b


def label(img, text, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class DemoViewer(Node):
    def __init__(self):
        super().__init__("demo_viewer")
        self.pipe = Adaptive()
        self.get_logger().info(f"Zero-DCE++ on {self.pipe.zdce.device}")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        if USE_COMPRESSED:
            self.create_subscription(CompressedImage, COMPRESSED_TOPIC, self.on_compressed, qos)
        else:
            self.create_subscription(Image, RAW_TOPIC, self.on_raw, qos)
        self.last_hit = 0.0
        self.driving = False
        self.stopped_on_marker = False
        if DRIVE:
            if USE_TWIST_STAMPED:
                from geometry_msgs.msg import TwistStamped as T
            else:
                from geometry_msgs.msg import Twist as T
            self.T = T
            self.cmd_pub = self.create_publisher(T, CMD_VEL_TOPIC, 10)

    # --- driving ---
    def send_speed(self, v):
        if not DRIVE:
            return
        msg = self.T()
        if USE_TWIST_STAMPED:
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.twist.linear.x = v
        else:
            msg.linear.x = v
        self.cmd_pub.publish(msg)

    # --- image callbacks ---
    def on_compressed(self, msg):
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            self.process(frame)

    def on_raw(self, msg):
        arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
        frame = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else arr[:, :, :3].copy()
        if msg.encoding in ("yuv422", "yuv422_yuy2"):
            frame = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_YUY2)
        self.process(frame)

    def process(self, frame):
        t0 = time.perf_counter()
        enh, corners, ids, path, bright = self.pipe(frame)
        ms = (time.perf_counter() - t0) * 1000
        hit = self.pipe.found(ids)
        now = time.time()
        if hit:
            self.last_hit = now
            if self.driving:
                self.send_speed(0.0)
                self.driving = False
                self.stopped_on_marker = True

        left = frame.copy()
        right = cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                col = (0, 255, 0) if i == TARGET_ID else (0, 0, 255)
                cv2.polylines(right, [c.astype(np.int32)], True, col, 2)
                p = c[0][0].astype(int)
                label(right, f"ID {i}", (p[0], max(p[1] - 8, 15)), col)

        label(left, "Raw camera", (10, 25))
        label(right, "Enhanced (adaptive pipeline)", (10, 25))
        label(right, f"Path: {path}", (10, 50), (0, 255, 255))
        label(right, f"Brightness {bright:.1f}  |  {ms:.0f} ms", (10, 75))
        h = right.shape[0]
        if now - self.last_hit < HOLD_DETECTION_S:
            label(right, f"MARKER {TARGET_ID} DETECTED", (10, h - 15), (0, 255, 0), 0.8)
        if self.stopped_on_marker:
            label(left, "ROBOT STOPPED", (10, h - 15), (0, 255, 0), 0.8)
        elif self.driving:
            label(left, f"Driving {abs(DRIVE_SPEED) * 100:.0f} cm/s", (10, h - 15), (255, 255, 0))

        view = np.hstack([left, right])
        if DISPLAY_SCALE != 1.0:
            view = cv2.resize(view, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        cv2.imshow("Low-light ArUco demo", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            self.send_speed(0.0)
            rclpy.shutdown()
        elif key == ord("s"):
            cv2.imwrite(f"demo_{int(now)}.png", view)
        elif key == ord("g") and DRIVE:
            self.driving = not self.driving
            self.stopped_on_marker = False
            self.send_speed(DRIVE_SPEED if self.driving else 0.0)

    def keep_driving(self):
        if self.driving:
            self.send_speed(DRIVE_SPEED)


def main():
    rclpy.init()
    node = DemoViewer()
    if DRIVE:
        node.create_timer(0.1, node.keep_driving)   # resend speed so the base doesn't time out
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.send_speed(0.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()