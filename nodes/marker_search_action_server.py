#!/usr/bin/env python3
"""
Marker search action server - same low-light Aruco pipeline as
marker_search_node.py, but wrapped as a ROS2 action instead of running
unconditionally from node startup.

Behaviour:
  - Node starts IDLE - no image subscription, robot not moving. Nothing
    happens until a goal is sent.
  - On goal received (marker_id): subscribes to the camera topic, starts
    crawling forward, runs detection per frame. Only while a goal is
    active is any image processing happening at all - this is the "on
    demand camera processing" behaviour discussed, so no backlog builds
    up on an idle subscription between searches.
  - Feedback published periodically (10 Hz) with current status +
    frame count, so the client can see it's alive without polling.
  - On confirmed detection: stops the robot, unsubscribes, returns
    success result with the detected marker id.
  - Cancel support: client can cancel mid-search - robot stops,
    subscription torn down, result reports cancelled.
  - Retargeting mid-search: sending a NEW goal while one is active
    preempts (aborts) the old one and starts fresh with the new
    marker_id. No need to explicitly cancel first - handle_accepted_callback
    does that for you, matching how Nav2-style action servers behave.

Requires the cde3310_interfaces package (colcon build it alongside this
package - it holds the MarkerSearch.action definition).
"""
import os
import sys
import threading

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
from geometry_msgs.msg import TwistStamped
import numpy as np
import cv2

from cde3310_interfaces.action import MarkerSearch

# ============================================================
# Same tuning knobs as marker_search_node.py
# ============================================================
USE_MODEL = False
USE_RAW_TOPIC = True
DISPLAY_ENABLED = False  # set True for debugging but heads up for latency in display

SEARCH_LINEAR_SPEED = 0.01
CONSECUTIVE_DETECTIONS_TO_STOP = 1
CMD_VEL_TOPIC = '/cmd_vel'
STOP_REPUBLISH_PERIOD_SEC = 0.1
FEEDBACK_PERIOD_SEC = 0.1  # 10 Hz feedback/cancel-check loop

if USE_MODEL:
    import torch
    # path to the vendored Zero-DCE++ folder (third_party/zero_dce_++/ in
    # this repo, or override via env var for local testing) - matches
    # filter_classic_and_model.py's resolution
    ZERO_DCE_REPO_PATH = os.environ.get(
        "ZERO_DCE_REPO_PATH",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "zero_dce_++"),
    )
    ZERO_DCE_REPO_PATH = os.path.abspath(ZERO_DCE_REPO_PATH)
    ZERO_DCE_WEIGHTS = os.path.join(ZERO_DCE_REPO_PATH, "Epoch99.pth")

    if not os.path.exists(ZERO_DCE_REPO_PATH):
        raise FileNotFoundError(f"Zero-DCE++ repo not found at: {ZERO_DCE_REPO_PATH}")
    if not os.path.exists(ZERO_DCE_WEIGHTS):
        raise FileNotFoundError(f"Zero-DCE++ weights not found at: {ZERO_DCE_WEIGHTS}")

    sys.path.append(ZERO_DCE_REPO_PATH)
    from model import enhance_net_nopool  # noqa: E402

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SCALE_FACTOR = 12

    def load_zero_dce_model():
        model = enhance_net_nopool(SCALE_FACTOR).to(DEVICE)
        state_dict = torch.load(ZERO_DCE_WEIGHTS, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def run_zero_dce(model, bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h = (rgb.shape[0] // SCALE_FACTOR) * SCALE_FACTOR
        w = (rgb.shape[1] // SCALE_FACTOR) * SCALE_FACTOR
        rgb = rgb[0:h, 0:w, :]
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            enhanced, params_maps = model(tensor)
        enhanced = enhanced.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
        enhanced = (enhanced * 255.0).astype(np.uint8)
        return cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)


# ============================================================
# Aruco detector setup - unchanged
# ============================================================
try:
    dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
except AttributeError:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

try:
    params_tuned = cv2.aruco.DetectorParameters_create()
except AttributeError:
    params_tuned = cv2.aruco.DetectorParameters()
params_tuned.adaptiveThreshConstant = 3
params_tuned.adaptiveThreshWinSizeMin = 3
params_tuned.adaptiveThreshWinSizeMax = 35
params_tuned.adaptiveThreshWinSizeStep = 4
params_tuned.minMarkerPerimeterRate = 0.02
params_tuned.polygonalApproxAccuracyRate = 0.04
params_tuned.errorCorrectionRate = 0.7

detector_tuned = {'dictionary': dictionary, 'params': params_tuned}
clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))


# ============================================================
# Classical pipeline steps - unchanged from marker_search_node.py
# ============================================================
def percentile_stretch(gray_f, low_pct=1, high_pct=99):
    p_low, p_high = np.percentile(gray_f, [low_pct, high_pct])
    if p_high - p_low < 1e-3:
        p_high = p_low + 1e-3
    stretched = (gray_f - p_low) / (p_high - p_low) * 255.0
    return np.clip(stretched, 0, 255), p_low, p_high


def denoise(gray_u8, h=15, template_window=7, search_window=21):
    return cv2.fastNlMeansDenoising(gray_u8, h=h,
                                     templateWindowSize=template_window,
                                     searchWindowSize=search_window)


def apply_clahe(gray_u8):
    return clahe.apply(gray_u8)


def unsharp_mask(gray_u8, sigma=3, amount=1.5):
    blurred = cv2.GaussianBlur(gray_u8, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(gray_u8, amount, blurred, -(amount - 1.0), 0)


def run_classical_pipeline(gray_u8, tag="", logger=None):
    gray_f = gray_u8.astype(np.float32)
    stretched_f, p_low, p_high = percentile_stretch(gray_f)
    if logger is not None:
        logger.info(f"[{tag}] stretch bounds: low={p_low:.1f}, high={p_high:.1f}", throttle_duration_sec=0.5)
    stretched_u8 = stretched_f.astype(np.uint8)
    denoised_u8 = denoise(stretched_u8)
    enhanced_u8 = apply_clahe(denoised_u8)
    return unsharp_mask(enhanced_u8)


def detect_markers(gray_img, detector):
    try:
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray_img, detector['dictionary'], parameters=detector['params']
        )
    except AttributeError:
        corners, ids, _ = cv2.aruco.ArucoDetector(
            detector['dictionary'], detector['params']
        ).detectMarkers(gray_img)
    return corners, ids


class MarkerSearchActionServer(Node):
    def __init__(self):
        super().__init__('marker_search_action_server')

        if USE_MODEL:
            self.get_logger().info('Loading Zero-DCE++ model...')
            self.zero_dce_model = load_zero_dce_model()
            self.get_logger().info(f'Zero-DCE++ loaded on device: {DEVICE}')
        else:
            self.zero_dce_model = None

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self._qos = qos
        self.image_sub = None  # only created while a goal is active

        self.cmd_vel_pub = self.create_publisher(TwistStamped, CMD_VEL_TOPIC, 10)

        # --- Per-goal search state ---
        self._goal_lock = threading.Lock()
        self._goal_handle = None
        self.target_marker_id = None
        self.consecutive_detections = 0
        self.frames_processed = 0
        self.detected_this_goal = False
        self.searching = False  # True only while a goal is executing

        # Keep republishing zero-velocity whenever we're not actively
        # searching, so nothing coasts on a stale Twist between goals.
        self.stop_timer = self.create_timer(STOP_REPUBLISH_PERIOD_SEC, self.stop_timer_callback)

        self._action_server = ActionServer(
            self,
            MarkerSearch,
            'marker_search',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            handle_accepted_callback=self.handle_accepted_callback,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info('marker_search_action_server ready, idle - waiting for a goal.')

    # ------------------------------------------------------------
    # Action server callbacks
    # ------------------------------------------------------------
    def goal_callback(self, goal_request):
        self.get_logger().info(f'Goal request: search for marker {goal_request.marker_id}')
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        self.get_logger().info('Cancel request received.')
        return CancelResponse.ACCEPT

    def handle_accepted_callback(self, goal_handle):
        with self._goal_lock:
            if self._goal_handle is not None and self._goal_handle.is_active:
                self.get_logger().info('New goal received - preempting current search.')
                self._goal_handle.abort()
            self._goal_handle = goal_handle
        goal_handle.execute()

    def execute_callback(self, goal_handle):
        self.target_marker_id = goal_handle.request.marker_id
        self.consecutive_detections = 0
        self.frames_processed = 0
        self.detected_this_goal = False
        self.searching = True

        self.get_logger().info(f'Starting search for marker {self.target_marker_id}')
        self.start_subscription()
        self.publish_search_velocity()

        rate = self.create_rate(1.0 / FEEDBACK_PERIOD_SEC)
        result = MarkerSearch.Result()

        while rclpy.ok():
            if not goal_handle.is_active:
                # Preempted by a newer goal in handle_accepted_callback
                self.get_logger().info('Goal preempted.')
                result.success = False
                result.detected_id = -1
                result.message = 'Preempted by a new goal'
                self.searching = False
                return result

            if goal_handle.is_cancel_requested:
                self.publish_stop()
                self.stop_subscription()
                goal_handle.canceled()
                result.success = False
                result.detected_id = -1
                result.message = 'Cancelled by client'
                self.searching = False
                return result

            if self.detected_this_goal:
                self.stop_subscription()
                goal_handle.succeed()
                result.success = True
                result.detected_id = self.target_marker_id
                result.message = f'Marker {self.target_marker_id} detected, robot stopped'
                self.searching = False
                return result

            feedback = MarkerSearch.Feedback()
            feedback.status = f'searching for marker {self.target_marker_id}'
            feedback.frames_processed = self.frames_processed
            goal_handle.publish_feedback(feedback)

            rate.sleep()

        result.success = False
        result.detected_id = -1
        result.message = 'Node shutting down'
        self.searching = False
        return result

    # ------------------------------------------------------------
    # Subscription lifecycle - only exists while a goal is active,
    # so no frame backlog builds up on an idle callback between goals.
    # ------------------------------------------------------------
    def start_subscription(self):
        if self.image_sub is not None:
            return
        if USE_RAW_TOPIC:
            self.image_sub = self.create_subscription(
                Image, '/image_raw', self.raw_callback, self._qos)
        else:
            self.image_sub = self.create_subscription(
                CompressedImage, '/image_raw/compressed', self.compressed_callback, self._qos)

    def stop_subscription(self):
        if self.image_sub is not None:
            self.destroy_subscription(self.image_sub)
            self.image_sub = None

    # ------------------------------------------------------------
    # cmd_vel helpers
    # ------------------------------------------------------------
    def stop_timer_callback(self):
        if not self.searching:
            self.publish_stop()

    def publish_search_velocity(self):
        twist = TwistStamped()
        twist.header.stamp = self.get_clock().now().to_msg()
        twist.header.frame_id = 'base_link'
        twist.twist.linear.x = SEARCH_LINEAR_SPEED
        self.cmd_vel_pub.publish(twist)

    def publish_stop(self):
        twist = TwistStamped()
        twist.header.stamp = self.get_clock().now().to_msg()
        twist.header.frame_id = 'base_link'
        self.cmd_vel_pub.publish(twist)

    # ------------------------------------------------------------
    # Image callbacks
    # ------------------------------------------------------------
    def raw_callback(self, msg):
        if msg.encoding in ('mono8',):
            gray = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif msg.encoding in ('rgb8', 'bgr8'):
            arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr
        else:
            self.get_logger().warn(f'Unhandled encoding: {msg.encoding}', throttle_duration_sec=5.0)
            return
        self.process(bgr)

    def compressed_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        self.process(bgr)

    def process(self, bgr_frame):
        if self.detected_this_goal or not self.searching:
            return

        self.frames_processed += 1
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

        if USE_MODEL:
            model_enhanced_bgr = run_zero_dce(self.zero_dce_model, bgr_frame)
            model_enhanced_gray = cv2.cvtColor(model_enhanced_bgr, cv2.COLOR_BGR2GRAY)
            filtered = run_classical_pipeline(model_enhanced_gray, tag="MODEL+CLASSICAL", logger=self.get_logger())
        else:
            filtered = run_classical_pipeline(gray, tag="CLASSICAL", logger=self.get_logger())

        corners, ids = detect_markers(filtered, detector_tuned)

        if ids is not None and self.target_marker_id in ids.flatten():
            self.consecutive_detections += 1
            self.get_logger().info(
                f'Marker {self.target_marker_id} detected - '
                f'{self.consecutive_detections}/{CONSECUTIVE_DETECTIONS_TO_STOP} consecutive frames',
                throttle_duration_sec=0.2
            )
        else:
            self.consecutive_detections = 0

        if self.consecutive_detections >= CONSECUTIVE_DETECTIONS_TO_STOP:
            self.get_logger().info(f'Marker {self.target_marker_id} confirmed - stopping.')
            self.detected_this_goal = True
            for _ in range(5):
                self.publish_stop()
        else:
            self.publish_search_velocity()

        if DISPLAY_ENABLED:
            display = cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(display, corners, ids)
            status = f"target={self.target_marker_id} consec={self.consecutive_detections}"
            cv2.putText(display, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imshow("Marker Search - filtered feed", display)
            cv2.waitKey(1)

    def destroy_node(self):
        self.publish_stop()
        super().destroy_node()


def main():
    rclpy.init()
    node = MarkerSearchActionServer()
    # MultiThreadedExecutor is required here - the execute_callback loop
    # uses rate.sleep() which blocks that callback's thread, so the image
    # subscription callback needs a separate thread to keep running
    # concurrently. A SingleThreadedExecutor would deadlock this.
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
    if DISPLAY_ENABLED:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
