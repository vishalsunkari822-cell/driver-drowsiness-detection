"""
config.py
---------
All tunable settings live here so you don't have to hunt through
the codebase during demo-day tuning. Change numbers here, not in
the detector files.
"""

# ---------------- CAMERA ----------------
CAMERA_INDEX = 0            # 0 = default webcam
FRAME_WIDTH = 640            # smaller = faster, less lag
FRAME_HEIGHT = 480
PROCESS_EVERY_N_FRAMES = 1   # set to 2 or 3 on slow laptops to skip frames

# ---------------- DROWSINESS (EAR) ----------------
EAR_THRESHOLD = 0.21         # below this -> eye considered "closed"
EAR_CONSEC_FRAMES = 15       # frames eyes must stay closed before "drowsy"
                              # (roughly 0.5-0.7 sec at 20-30 fps)
DROWSY_ALERT_SECONDS = 1.5   # seconds of continuous closure that triggers alert

# Blink detection (a blink is a SHORT closure, not drowsiness)
BLINK_MIN_FRAMES = 2
BLINK_MAX_FRAMES = 10        # longer than this counts toward drowsiness instead

# ---------------- DISTRACTION (Head Pose) ----------------
YAW_THRESHOLD_DEG = 25        # looking left/right beyond this = turned away
PITCH_THRESHOLD_DEG = 20      # looking up/down beyond this = turned away
DISTRACTION_ALERT_SECONDS = 1.5   # how long turned away before alert (lowered so it's easy to test)

# ---------------- ATTENTION SCORE ----------------
ATTENTION_START_SCORE = 100
ATTENTION_DECAY_EYES_CLOSED = 0.8   # points lost per frame eyes closed
ATTENTION_DECAY_DISTRACTED = 0.6    # points lost per frame distracted
ATTENTION_RECOVERY_RATE = 0.4       # points regained per frame when attentive
ATTENTION_MIN = 0
ATTENTION_MAX = 100

# ---------------- ALERTS ----------------
ENABLE_VOICE_ALERTS = True
ENABLE_BEEP_ALERTS = True
BEEP_FREQ_HZ = 1000
BEEP_DURATION_MS = 300
ALERT_COOLDOWN_SECONDS = 2.0   # unused now that alarms run continuously, kept for reference
ALARM_BEEP_GAP_SECONDS = 0.4   # gap between beeps WHILE the alarm is actively sounding
ALARM_VOICE_REPEAT_SECONDS = 4.0  # how often "Wake up!" repeats while the alarm continues

# ---------------- NIGHT MODE ----------------
NIGHT_MODE_DEFAULT = False
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID = (8, 8)

# ---------------- REPORT ----------------
REPORT_OUTPUT_DIR = "session_reports"

# ---------------- MEDIAPIPE LANDMARK INDICES ----------------
# Standard 6-point EAR landmark sets for MediaPipe Face Mesh (468 pts)
LEFT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144]

# Head pose 2D landmark indices (must match model_points order in distraction_detector.py)
HEAD_POSE_IDX = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_corner": 33,
    "right_eye_corner": 263,
    "left_mouth_corner": 61,
    "right_mouth_corner": 291,
}