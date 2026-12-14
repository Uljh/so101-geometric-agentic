"""Shared configuration for SO-101 hand-eye geometric interface."""
import os
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"

URDF_PATH = ASSETS_DIR / "so101_new_calib.urdf"
FOLLOWER_CALIB_PATH = Path(
    str(Path.home() / ".cache/huggingface/lerobot/calibration/robots/so101_follower/follower_arm.json")
)
LEADER_CALIB_PATH = Path(
    str(Path.home() / ".cache/huggingface/lerobot/calibration/teleoperators/so101_leader/leader_arm.json")
)

# Robot ports and camera indices (override via env vars or CLI flags)
FOLLOWER_PORT = os.environ.get("SO101_FOLLOWER_PORT", "COM6")
LEADER_PORT = os.environ.get("SO101_LEADER_PORT", "COM5")
WRIST_CAM_INDEX = 0
TOP_CAM_INDEX = 1
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

# ChArUco board specification (7x5 squares on A4 landscape, 30mm default square size)
CHARUCO_SQUARES_X = 7
CHARUCO_SQUARES_Y = 5
CHARUCO_SQUARE_LEN_M = 0.030   # 30.0 mm (can be overridden by actual ruler measurement)
CHARUCO_MARKER_LEN_M = 0.022   # 22.0 mm
CHARUCO_DICT_ID = cv2.aruco.DICT_5X5_100

# Saved calibration artifacts
TOP_INTRINSICS_PATH = DATA_DIR / "top_intrinsics.json"
HAND_EYE_PATH = DATA_DIR / "top_hand_eye.json"

ARM_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
ALL_JOINTS = ARM_JOINTS + ["gripper"]
STS3215_MAX_RES = 4095.0  # MODEL_RESOLUTION["sts3215"] - 1


def create_charuco_board(square_len_m: float = CHARUCO_SQUARE_LEN_M,
                         marker_len_m: float = CHARUCO_MARKER_LEN_M):
    dictionary = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT_ID)
    board = cv2.aruco.CharucoBoard(
        (CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
        float(square_len_m),
        float(marker_len_m),
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)
    return dictionary, board, detector


def _frame_looks_corrupt(frame) -> bool:
    if frame is None or frame.size == 0:
        return True
    # Detect classic Windows DSHOW MJPG half-black corrupt stream (top noise + bottom all black)
    h = frame.shape[0]
    bottom_mean = float(frame[h // 4 :].mean())
    bottom_std = float(frame[h // 4 :].std())
    return bottom_mean < 2.0 and bottom_std < 2.0


def open_camera(index: int = TOP_CAM_INDEX, lock_focus: bool = True) -> cv2.VideoCapture:
    """Open OpenCV camera cleanly with warmup and automatic corrupt-frame fallback."""
    candidates = [
        ("DSHOW+MJPG", cv2.CAP_DSHOW, True, lock_focus),
        ("DSHOW+MJPG(noAF)", cv2.CAP_DSHOW, True, False),
        ("MSMF+MJPG", cv2.CAP_MSMF, True, False),
        ("DSHOW+RAW", cv2.CAP_DSHOW, False, False),
        ("DEFAULT", cv2.CAP_ANY, False, False),
    ]
    for label, backend, use_mjpg, set_af in candidates:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        if set_af:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        # Warmup and check frame integrity
        frame = None
        for _ in range(12):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        if frame is not None and not _frame_looks_corrupt(frame):
            print(f"[Camera {index}] Opened cleanly via {label} ({frame.shape[1]}x{frame.shape[0]})", flush=True)
            return cap
        print(f"[Camera {index}] {label} produced black/corrupt frame, trying fallback...", flush=True)
        last_cap = cap
        cap.release()
    raise RuntimeError(
        f"Camera {index} opened with corrupt/black stream on all backends. "
        "Please unplug and replug the camera USB cable for 2 seconds and retry."
    )
