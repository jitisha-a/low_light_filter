#!/usr/bin/env python3
"""
low-light aruco filter node without image brightening ml model (zero-dce++)
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
import numpy as np
import cv2

USE_RAW_TOPIC = True   # True = /image_raw, False = /image_raw/compressed 
DISPLAY_ENABLED = False  # set True for visual debugging; however take not of possible latency in display
SHOW_COMPARISON_PANEL = False  # only used when DISPLAY_ENABLED is True.
                                # False = single window, just the final filtered output.
                                # True  = side-by-side window, raw feed vs filtered output.

# ============================================================
# Aruco detector setup (compatible with OpenCV 4.x/5.x)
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
# custom pipeline steps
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


def detect_and_label(gray_img, label, detector):
    try:
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray_img, detector['dictionary'], parameters=detector['params']
        )
    except AttributeError:
        corners, ids, _ = cv2.aruco.ArucoDetector(
            detector['dictionary'], detector['params']
        ).detectMarkers(gray_img)
    display = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    if ids is not None:
        try:
            cv2.aruco.drawDetectedMarkers(display, corners, ids)
        except AttributeError:
            pass
        status = f"{label}: DETECTED {ids.flatten()}"
        color = (0, 255, 0)
    else:
        status = f"{label}: no marker"
        color = (0, 0, 255)
    cv2.putText(display, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return display


class ClassicalFilterNode(Node):
    def __init__(self):
        super().__init__('filter_classic')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        if USE_RAW_TOPIC:
            self.sub = self.create_subscription(
                Image, '/image_raw', self.raw_callback, qos)
            self.get_logger().info('Subscribed to /image_raw (uncompressed), waiting for frames...')
        else:
            self.sub = self.create_subscription(
                CompressedImage, '/image_raw/compressed', self.compressed_callback, qos)
            self.get_logger().info('Subscribed to /image_raw/compressed, waiting for frames...')

    def raw_callback(self, msg):
        if msg.encoding in ('mono8',):
            gray = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
        elif msg.encoding in ('rgb8', 'bgr8'):
            arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
            code = cv2.COLOR_RGB2GRAY if msg.encoding == 'rgb8' else cv2.COLOR_BGR2GRAY
            gray = cv2.cvtColor(arr, code)
        else:
            self.get_logger().warn(f'Unhandled encoding: {msg.encoding}', throttle_duration_sec=5.0)
            return
        self.process(gray)

    def compressed_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return
        self.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    def process(self, gray):
        self.get_logger().info(
            f"RAW min={gray.min()}, max={gray.max()}, mean={gray.mean():.1f}, std={gray.std():.1f}",
            throttle_duration_sec=1.0
        )

        filtered = run_classical_pipeline(gray, tag="CLASSICAL", logger=self.get_logger())

        if DISPLAY_ENABLED:
            if SHOW_COMPARISON_PANEL:
                p_raw = detect_and_label(gray, "RAW", detector_tuned)
                p_filtered = detect_and_label(filtered, "CLASSICAL", detector_tuned)
                combined = np.hstack([p_raw, p_filtered])
                cv2.imshow("Raw | Classical filtered", combined)
            else:
                result = detect_and_label(filtered, "CLASSICAL", detector_tuned)
                cv2.imshow("Classical-only Low-Light Filter", result)
            cv2.waitKey(1)


def main():
    rclpy.init()
    node = ClassicalFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
    if DISPLAY_ENABLED:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
