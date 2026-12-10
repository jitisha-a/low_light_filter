#!/usr/bin/env python3
"""
low-light Aruco filter + MobileIE model for additional image brightening

Mirrors sci_&_classic_filter.py (SCI version), swapping in MobileIE
(AVC2-UESTC/MobileIE, ICCV 2025) as the enhancement model. CPU or GPU is
chosen with the USE_GPU flag below.

Unlike Zero-DCE++ (curve) and SCI (Retinex division), MobileIE is supervised:
it was trained on paired low/normal-light images (LOL) and outputs the
enhanced image directly.

ATTRIBUTION.md covers license/citation for usage of model
"""
import os
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
import numpy as np
import cv2
import torch

# ============================================================
# path to the vendored MobileIE folder (third_party/mobileie/ in this repo,
# or override via env var for local testing)
# ============================================================
MOBILEIE_REPO_PATH = os.environ.get(
    "MOBILEIE_REPO_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "mobileie"),
)
MOBILEIE_REPO_PATH = os.path.abspath(MOBILEIE_REPO_PATH)

# Pretrained re-parameterized ("slim") checkpoints from MobileIE's pretrain/:
#   lolv2_real_best_slim.pkl = trained on LOL-v2-real (689 real low/normal pairs,
#                              more scene variety) -- default
#   lolv1_best_slim.pkl      = trained on LOL-v1 (485 real pairs), brightens a
#                              bit more aggressively
# Both are the same 4K-param network, so you can swap freely.
MOBILEIE_WEIGHTS_NAME = "lolv2_real_best_slim.pkl"
MOBILEIE_WEIGHTS = os.path.join(MOBILEIE_REPO_PATH, "weights", MOBILEIE_WEIGHTS_NAME)
MOBILEIE_CHANNELS = 12  # fixed by the pretrained checkpoints (config/lle.yaml), don't change

if not os.path.exists(MOBILEIE_REPO_PATH):
    raise FileNotFoundError(f"MobileIE folder not found at: {MOBILEIE_REPO_PATH}")
if not os.path.exists(MOBILEIE_WEIGHTS):
    raise FileNotFoundError(f"MobileIE weights not found at: {MOBILEIE_WEIGHTS}")

sys.path.append(MOBILEIE_REPO_PATH)
from mobileie_model import MobileIELLENetS  # noqa: E402  (vendored, see third_party/mobileie/)

# NOTE: the vendored file is named mobileie_model.py (not model.py), so unlike
# Zero-DCE++ and SCI it won't shadow their model.py if a benchmarking script
# imports more than one of them in the same process.

USE_RAW_TOPIC = True   # True = /image_raw, False = /image_raw/compressed
DISPLAY_ENABLED = True  # set True for debugging but heads up for latency in display
SHOW_COMPARISON_PANEL = True  # only used when DISPLAY_ENABLED is True.
                                # False = single window, just the final output (model+classical).
                                # True  = side-by-side window, raw feed vs model+classical output.

# ============================================================
# GPU flag
# ============================================================
USE_GPU = True  # True  = run MobileIE on the GPU (CUDA) if one is available.
                # False = force CPU, even if a GPU is available (useful for
                #         comparing latency, or matching what the Pi 4 would do,
                #         since it has no CUDA GPU).
                # If True but CUDA isn't available (e.g. CPU-only PyTorch
                # build, driver issue), it falls back to CPU with a warning.
LOG_INFERENCE_TIME = True  # logs MobileIE time per frame (throttled), handy for CPU vs GPU comparison


def pick_device(use_gpu):
    if use_gpu and torch.cuda.is_available():
        return torch.device('cuda'), None
    if use_gpu:
        return torch.device('cpu'), ("USE_GPU=True but CUDA is not available "
                                     "(torch.cuda.is_available() is False) - falling back to CPU")
    return torch.device('cpu'), None


DEVICE, DEVICE_WARNING = pick_device(USE_GPU)

if DEVICE.type == 'cuda':
    # input frame size is fixed, so let cuDNN pick the fastest conv algorithm
    # once and reuse it (first frame or two will be slower while it tunes)
    torch.backends.cudnn.benchmark = True


# ============================================================
# MobileIE setup - loaded once at startup, not per-frame to reduce overhead
# ============================================================
def load_mobileie_model():
    # The .pkl is a plain state_dict (already re-parameterized), so it loads
    # straight into the slim network. map_location='cpu' first, then .to(DEVICE),
    # same pattern as the SCI node, so it works with USE_GPU on or off.
    # strict=True (the repo uses strict=False) so a wrong checkpoint fails
    # loudly instead of silently leaving random weights in some layers.
    model = MobileIELLENetS(channels=MOBILEIE_CHANNELS)
    state_dict = torch.load(MOBILEIE_WEIGHTS, map_location='cpu')
    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)
    model.eval()
    return model


def run_mobileie(model, bgr_frame):
    # MobileIE's slim net is plain same-padding convs + global pooling, so no
    # crop/resize is needed (unlike Zero-DCE++'s SCALE_FACTOR=12 requirement).
    # Preprocessing matches the repo's data/lledata.py: RGB, float in [0, 1].
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        # direct mapping: output IS the enhanced image (no curve / illumination map)
        enhanced = model(tensor)
    # output isn't bounded by the network itself, so clamp like the repo's
    # test/demo code does (out.clip(0, 1))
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
# custom pipeline steps (runs on top of MobileIE output)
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


class MobileIEClassicalFilterNode(Node):
    def __init__(self):
        super().__init__('low_light_filter_mobileie_classical')

        if DEVICE_WARNING:
            self.get_logger().warn(DEVICE_WARNING)
        if DEVICE.type == 'cuda':
            self.get_logger().info(f'Using GPU: {torch.cuda.get_device_name(0)}')
        else:
            self.get_logger().info(f'Using CPU (USE_GPU={USE_GPU})')

        self.get_logger().info(f'Loading MobileIE model ({MOBILEIE_WEIGHTS_NAME})...')
        self.mobileie_model = load_mobileie_model()
        self.get_logger().info(f'MobileIE loaded on device: {DEVICE}')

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

        t0 = time.perf_counter()
        model_enhanced_bgr = run_mobileie(self.mobileie_model, bgr_frame)
        # (the .cpu() copy inside run_mobileie already waits for the GPU to
        # finish, so this timing is accurate on both CPU and GPU)
        if LOG_INFERENCE_TIME:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.get_logger().info(f"MobileIE on {DEVICE.type}: {dt_ms:.1f} ms", throttle_duration_sec=1.0)
        model_enhanced_gray = cv2.cvtColor(model_enhanced_bgr, cv2.COLOR_BGR2GRAY)
        self.get_logger().info(
            f"MobileIE min={model_enhanced_gray.min()}, max={model_enhanced_gray.max()}, mean={model_enhanced_gray.mean():.1f}, std={model_enhanced_gray.std():.1f}",
            throttle_duration_sec=1.0
        )

        filtered = run_classical_pipeline(model_enhanced_gray, tag="MOBILEIE+CLASSICAL", logger=self.get_logger())

        if DISPLAY_ENABLED:
            if SHOW_COMPARISON_PANEL:
                # MobileIE output is same H/W as input (no crop needed), so no
                # size reconciliation against raw is required here.
                p_raw = detect_and_label(gray, "RAW", detector_tuned)
                p_filtered = detect_and_label(filtered, "MOBILEIE+CLASSICAL", detector_tuned)
                combined = np.hstack([p_raw, p_filtered])
                cv2.imshow("Raw | filter classic + MobileIE model", combined)
            else:
                result = detect_and_label(filtered, "MOBILEIE+CLASSICAL", detector_tuned)
                cv2.imshow("filter classic + MobileIE model", result)
            cv2.waitKey(1)


def main():
    rclpy.init()
    node = MobileIEClassicalFilterNode()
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
