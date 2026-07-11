"""
config.py
---------
Single source of truth for every tunable value in the project.

Why a separate config file?
In an interview you can say: "I kept configuration separate from logic so that
changing a threshold or the restricted zone never requires touching detection,
tracking, or intrusion code." That is the entire justification -- nothing fancier.
"""

import os

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_VIDEO_PATH = os.path.join(BASE_DIR, "input", "input_video.mp4")

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
OUTPUT_VIDEO_PATH = os.path.join(OUTPUT_DIR, "annotated_output.mp4")
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, "intrusion_log.csv")

# ---------------------------------------------------------------------------
# YOLO DETECTION SETTINGS
# ---------------------------------------------------------------------------
# "n" (nano) is the smallest/fastest YOLOv8 variant -- good enough for person
# detection and keeps this runnable on a CPU for interview demo purposes.
# Ultralytics will auto-download this weight file the first time it is used.
YOLO_MODEL_PATH = "yolov8n.pt"

# In the COCO dataset (which YOLOv8's pretrained weights are trained on),
# class ID 0 is always "person". We hardcode it here instead of matching by
# string name because it's faster and unambiguous.
PERSON_CLASS_ID = 0

# Minimum confidence for a detection to be kept at all.
CONFIDENCE_THRESHOLD = 0.4

# IoU threshold used by YOLO's internal Non-Max Suppression (NMS) to remove
# duplicate/overlapping boxes for the same object.
IOU_THRESHOLD = 0.45

# ---------------------------------------------------------------------------
# DEEPSORT TRACKING SETTINGS
# ---------------------------------------------------------------------------
# Number of consecutive frames a track can go undetected before DeepSORT
# deletes it. Higher = more tolerant of brief occlusion, but also more likely
# to keep "ghost" tracks alive.
MAX_AGE = 30

# Number of consecutive detections needed before a track is "confirmed"
# (i.e. before we trust its ID enough to show/alert on it). This avoids
# flickering false-positive detections from instantly becoming tracked people.
N_INIT = 3

# ---------------------------------------------------------------------------
# RESTRICTED ZONE (ROI) SETTINGS
# ---------------------------------------------------------------------------
# Polygon points in (x, y) pixel coordinates, in the SAME resolution as the
# input video. These are NOT guaranteed to fit every video -- see README
# section "How to Configure the Restricted Zone" for how to find/adjust these.
RESTRICTED_ZONE = [
    (300, 200),
    (800, 200),
    (900, 600),
    (250, 600),
]

# We use the bottom-center point of a person's bounding box (approximates
# where their feet touch the ground) rather than the box center, because the
# center of a bounding box for a standing person is roughly at their torso,
# which can appear "inside" a zone drawn on the floor even when their feet
# (their actual physical position) are not. This is explained further in
# intrusion.py and in the README.
USE_BOTTOM_CENTER_POINT = True

# ---------------------------------------------------------------------------
# DISPLAY / OUTPUT SETTINGS
# ---------------------------------------------------------------------------
WINDOW_NAME = "CCTV Intrusion Detection"

COLOR_NORMAL_BOX = (0, 255, 0)        # green: person tracked, not intruding
COLOR_INTRUSION_BOX = (0, 0, 255)     # red: person currently inside restricted zone
COLOR_ZONE = (255, 255, 0)            # cyan: restricted zone polygon outline
COLOR_TEXT = (255, 255, 255)          # white: general HUD text

QUIT_KEY = "q"
