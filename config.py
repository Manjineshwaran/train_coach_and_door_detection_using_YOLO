import os

# ================= PATHS ================= #
MODEL_PATH = r"models/best.pt"
VIDEO_PATH = r"Input/DHN_side_view1.mp4"

OUTPUT_DIR = r"Output"
COACHES_DIR = os.path.join(OUTPUT_DIR, "coaches")
REPORT_DIR = os.path.join(OUTPUT_DIR, "report_images")
FULL_VIDEO_PATH = os.path.join(OUTPUT_DIR, "full_processed.mp4")

# ================= THRESHOLDS ================= #
CONF_THRESHOLD = 0.7
FRAME_INTERVAL = 10  # pick one frame every N frames for minimal set

# ================= TRAIN INFO ================= #
TRAIN_NUMBER = "12191"

# ================= CREATE OUTPUT FOLDERS ================= #
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(COACHES_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
