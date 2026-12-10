#!/usr/bin/env python3
"""
low-light Aruco filter + added zero_dce++ model for additional image brightening

ATTRIBUTION.md covers license/citation for usage of model
"""
import os
import sys
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
import numpy as np
import cv2
import torch

# ============================================================
# path to the vendored Zero-DCE++ folder (lowlight_aruco/
# in this repo, or override via env var for local testing)
# ============================================================
ZERO_DCE_REPO_PATH = os.environ.get(
    "ZERO_DCE_REPO_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lowlight_aruco"),
)
ZERO_DCE_REPO_PATH = os.path.abspath(ZERO_DCE_REPO_PATH)
ZERO_DCE_WEIGHTS = os.path.join(ZERO_DCE_REPO_PATH, "weights", "Epoch99.pth")

if not os.path.exists(ZERO_DCE_REPO_PATH):
    raise FileNotFoundError(f"Zero-DCE++ folder not found at: {ZERO_DCE_REPO_PATH}")
if not os.path.exists(ZERO_DCE_WEIGHTS):
    raise FileNotFoundError(f"Zero-DCE++ weights not found at: {ZERO_DCE_WEIGHTS}")

sys.path.append(ZERO_DCE_REPO_PATH)
from zerodce_net import enhance_net_nopool  # noqa: E402  (vendored Zero-DCE++, see third_party/ATTRIBUTION.md)

USE_RAW_TOPIC = True   # True = /image_raw, False = /image_raw/compressed
DISPLAY_ENABLED = True  # set True for debugging but heads up for latency in display
SHOW_COMPARISON_PANEL = True  # only used when DISPLAY_ENABLED is True.
                                # False = single window, just the final output (model+classical).
                                # True  = side-by-side window, raw feed vs model+classical output.
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SCALE_FACTOR = 12
# above is required by the pretrained Epoch99.pth checkpoint - enhance_net_nopool
# internally downsamples the input by this factor before estimating the
# brightening curve, then upsamples the result back (part of how
# Zero-DCE++ stays lightweight/fast). Input H/W get cropped to a multiple
# of this value below, since the downsample->upsample round-trip only
# works out cleanly on exact multiples. Value copied directly from the
# official Zero-DCE++ repo - don't change it, since the checkpoint was
# trained assuming this exact internal scale.

# ============================================================
# Zero-DCE++ setup - loaded once at startup, not per-frame to reduce overheads
# ============================================================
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
# aruco detector setup (compatible with OpenCV 4.x/5.x)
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
# custom pipeline steps (runs on top of Zero-DCE++ output)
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


class ZeroDCEClassicalFilterNode(Node):
    def __init__(self):
        super().__init__('low_light_filter_zerodce_classical')

        self.get_logger().info('Loading Zero-DCE++ model...')
        self.zero_dce_model = load_zero_dce_model()
        self.get_logger().info(f'Zero-DCE++ loaded on device: {DEVICE}')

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
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        self.get_logger().info(
            f"RAW min={gray.min()}, max={gray.max()}, mean={gray.mean():.1f}, std={gray.std():.1f}",
            throttle_duration_sec=1.0
        )

        model_enhanced_bgr = run_zero_dce(self.zero_dce_model, bgr_frame)
        model_enhanced_gray = cv2.cvtColor(model_enhanced_bgr, cv2.COLOR_BGR2GRAY)

        filtered = run_classical_pipeline(model_enhanced_gray, tag="ZERODCE+CLASSICAL", logger=self.get_logger())

        if DISPLAY_ENABLED:
            if SHOW_COMPARISON_PANEL:
                # crop raw to match filtered's size (Zero-DCE++ output is
                # cropped to a multiple of SCALE_FACTOR, a few px smaller
                # than the original frame)
                crop_h, crop_w = filtered.shape
                gray_cropped = gray[0:crop_h, 0:crop_w]
                p_raw = detect_and_label(gray_cropped, "RAW", detector_tuned)
                p_filtered = detect_and_label(filtered, "ZERODCE+CLASSICAL", detector_tuned)
                combined = np.hstack([p_raw, p_filtered])
                cv2.imshow("Raw | filter classic + ml model", combined)
            else:
                result = detect_and_label(filtered, "ZERODCE+CLASSICAL", detector_tuned)
                cv2.imshow("filter classic + ml model", result)
            cv2.waitKey(1)


def main():
    rclpy.init()
    node = ZeroDCEClassicalFilterNode()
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
