"""
predictive.py
--------------
Predictive Drowsiness Detection (Early Warning System)

Goal: instead of only reacting once the driver is ALREADY drowsy
(EAR below threshold right now), watch trends over the last
30-60 seconds and flag a driver who is *heading toward* drowsiness,
1-2 minutes before it actually happens.

No deep learning here on purpose - just rolling-window statistics
over three signals, all cheap to compute per-frame:

  1. Blink rate (blinks per minute)
  2. Eye closure duration (how long, on average, each blink/closure lasts)
  3. Head nodding (small vertical head bobs)

Usage from your main loop (see integration notes at the bottom of
this file / the message that ships with it):

    predictor = PredictiveDrowsinessDetector()

    # every frame, after you've computed `ear` (and optionally the
    # y-coordinate of a stable face landmark, e.g. the nose tip):
    predictor.update(ear, head_y)
    status, info = predict_drowsiness(predictor)

    # status is one of: "NORMAL", "WARNING", "DROWSY_SOON"
"""

import time
from collections import deque

# ---------------------------------------------------------------
# Tunable thresholds - tweak these to match your camera/subject.
# ---------------------------------------------------------------

WINDOW_SECONDS = 60          # how much history we keep for trend analysis
EAR_CLOSED_THRESHOLD = 0.21  # EAR below this = "eye closed" for this frame

# Blink rate (blinks per minute) reference points.
BLINK_RATE_NORMAL = 10       # typical relaxed blink rate
BLINK_RATE_WARNING = 14      # elevated - something's changing
BLINK_RATE_DROWSY = 18       # clearly elevated - fatigue signature

# A blink rate that's too LOW is just as concerning as one that's too
# high: once someone is fighting sleep, blinking often collapses
# because the eyes just stay shut for extended stretches instead of
# closing and reopening normally. Only evaluated once we've collected
# at least MIN_SPAN_FOR_BLINK_RATE seconds of data, so we don't false
# -trigger in the first few seconds of a session before any blinks
# have had a chance to happen.
BLINK_RATE_VERY_LOW = 5
MIN_SPAN_FOR_BLINK_RATE = 15

# How much the average blink/closure duration has to grow (as a
# ratio of recent-vs-earlier average) to count as "increasing".
CLOSURE_DURATION_GROWTH_RATIO = 1.4

# Head-nod detection: a "nod" is a vertical head-position dip of at
# least this many pixels (or normalized units, depending on what you
# feed in) that recovers within NOD_MAX_DURATION seconds.
HEAD_NOD_MIN_DELTA = 8
HEAD_NOD_MAX_DURATION = 1.0
HEAD_NOD_WARNING_COUNT = 2   # nods within the window to trigger WARNING
HEAD_NOD_DROWSY_COUNT = 4    # nods within the window to trigger DROWSY_SOON


class PredictiveDrowsinessDetector:
    """
    Rolling-window buffer + trend detector.

    Call `update(ear, head_y)` once per frame, then call
    `predict_drowsiness(detector)` (module-level function below) to
    get the current early-warning status.
    """

    def __init__(self, window_seconds=WINDOW_SECONDS,
                 ear_threshold=EAR_CLOSED_THRESHOLD):
        self.window_seconds = window_seconds
        self.ear_threshold = ear_threshold

        # Raw EAR history: (timestamp, ear_value)
        self._ear_history = deque()

        # Completed blink/closure events: (end_timestamp, duration_seconds)
        self._closure_events = deque()

        # Head-position history: (timestamp, head_y)
        self._head_history = deque()

        # Completed nod events: just timestamps
        self._nod_events = deque()

        # State for tracking an in-progress eye closure.
        self._eye_currently_closed = False
        self._closure_start_time = None

        # State for tracking an in-progress head dip.
        self._head_baseline_y = None
        self._dip_start_time = None
        self._dip_start_y = None

    # ------------------------------------------------------------
    # Ingest one frame of data
    # ------------------------------------------------------------

    def update(self, ear, head_y=None, timestamp=None):
        """
        Call once per frame.

        ear:      current Eye Aspect Ratio value (float)
        head_y:   optional - a stable vertical face landmark
                  (e.g. nose tip y-coordinate, in pixels or
                  normalized 0-1 units, whatever your mediapipe
                  pipeline already gives you). Pass None to skip
                  head-nod tracking.
        timestamp: optional - defaults to time.time()
        """
        now = timestamp if timestamp is not None else time.time()

        self._update_ear_and_blinks(ear, now)
        if head_y is not None:
            self._update_head_nods(head_y, now)

        self._prune_old_data(now)

    def _update_ear_and_blinks(self, ear, now):
        self._ear_history.append((now, ear))

        eye_closed_now = ear < self.ear_threshold

        if eye_closed_now and not self._eye_currently_closed:
            # Eye just closed - start timing the closure.
            self._eye_currently_closed = True
            self._closure_start_time = now

        elif not eye_closed_now and self._eye_currently_closed:
            # Eye just opened - closure/blink event complete.
            self._eye_currently_closed = False
            if self._closure_start_time is not None:
                duration = now - self._closure_start_time
                self._closure_events.append((now, duration))
            self._closure_start_time = None

    def _update_head_nods(self, head_y, now):
        self._head_history.append((now, head_y))

        # Establish a slow-moving baseline (simple running average)
        # so we detect *dips away from normal posture*, not just
        # any movement.
        if self._head_baseline_y is None:
            self._head_baseline_y = head_y
        else:
            self._head_baseline_y = (0.95 * self._head_baseline_y) + (0.05 * head_y)

        delta = head_y - self._head_baseline_y

        if self._dip_start_time is None:
            if delta >= HEAD_NOD_MIN_DELTA:
                # Head has dropped away from baseline - possible nod start.
                self._dip_start_time = now
                self._dip_start_y = head_y
        else:
            elapsed = now - self._dip_start_time
            if delta < HEAD_NOD_MIN_DELTA * 0.4:
                # Head recovered back toward baseline quickly enough -> a nod.
                if elapsed <= HEAD_NOD_MAX_DURATION:
                    self._nod_events.append(now)
                self._dip_start_time = None
                self._dip_start_y = None
            elif elapsed > HEAD_NOD_MAX_DURATION:
                # Took too long / head just moved and stayed there -
                # not a nod, reset tracking.
                self._dip_start_time = None
                self._dip_start_y = None

    def _prune_old_data(self, now):
        cutoff = now - self.window_seconds

        while self._ear_history and self._ear_history[0][0] < cutoff:
            self._ear_history.popleft()

        while self._closure_events and self._closure_events[0][0] < cutoff:
            self._closure_events.popleft()

        while self._head_history and self._head_history[0][0] < cutoff:
            self._head_history.popleft()

        while self._nod_events and self._nod_events[0] < cutoff:
            self._nod_events.popleft()

    # ------------------------------------------------------------
    # Derived metrics used by predict_drowsiness()
    # ------------------------------------------------------------

    def blink_rate_per_minute(self):
        """Blinks counted in the current window, scaled to a per-minute rate."""
        if not self._ear_history:
            return 0.0
        span = self._ear_history[-1][0] - self._ear_history[0][0]
        if span <= 0:
            return 0.0
        blinks = len(self._closure_events)
        return blinks * (60.0 / span)

    def average_closure_duration(self):
        """Average duration (seconds) of closures/blinks in the window."""
        if not self._closure_events:
            return 0.0
        durations = [d for _, d in self._closure_events]
        return sum(durations) / len(durations)

    def closure_duration_increasing(self):
        """
        True if closures in the second half of the window are
        noticeably longer, on average, than closures in the first
        half - i.e. the driver's blinks/closures are getting slower.
        """
        events = list(self._closure_events)
        if len(events) < 4:
            return False  # not enough data to trust a trend

        mid = len(events) // 2
        earlier = [d for _, d in events[:mid]]
        recent = [d for _, d in events[mid:]]

        earlier_avg = sum(earlier) / len(earlier) if earlier else 0.0
        recent_avg = sum(recent) / len(recent) if recent else 0.0

        if earlier_avg <= 0:
            return False
        return recent_avg >= earlier_avg * CLOSURE_DURATION_GROWTH_RATIO

    def ear_trend_decreasing(self):
        """
        True if the average EAR in the second half of the window is
        meaningfully lower than the first half - eyes are, on
        average, staying more "half closed" over time.
        """
        values = list(self._ear_history)
        if len(values) < 10:
            return False

        mid = len(values) // 2
        earlier = [v for _, v in values[:mid]]
        recent = [v for _, v in values[mid:]]

        earlier_avg = sum(earlier) / len(earlier)
        recent_avg = sum(recent) / len(recent)

        return recent_avg < earlier_avg * 0.95  # ~5%+ drop

    def nod_count(self):
        return len(self._nod_events)

    def elapsed_seconds(self):
        """How much data (seconds) is currently in the window - used
        to avoid judging blink rate before enough time has passed."""
        if not self._ear_history:
            return 0.0
        return self._ear_history[-1][0] - self._ear_history[0][0]


# ---------------------------------------------------------------
# Public prediction function
# ---------------------------------------------------------------

def predict_drowsiness(data_buffer):
    """
    data_buffer: a PredictiveDrowsinessDetector instance that has
                 already been fed frames via .update(...)

    Returns a tuple: (status, info)
        status: "NORMAL" | "WARNING" | "DROWSY_SOON"
        info:   dict of the metrics that produced the decision,
                useful for debugging / on-screen display.
    """
    blink_rate = data_buffer.blink_rate_per_minute()
    ear_dropping = data_buffer.ear_trend_decreasing()
    closure_growing = data_buffer.closure_duration_increasing()
    nods = data_buffer.nod_count()
    elapsed = data_buffer.elapsed_seconds()

    info = {
        "blink_rate": round(blink_rate, 1),
        "avg_closure_duration": round(data_buffer.average_closure_duration(), 3),
        "ear_dropping": ear_dropping,
        "closure_growing": closure_growing,
        "nod_count": nods,
    }

    # --- DROWSY_SOON: strongest combined signal ---

    # A very low blink rate (near zero) after we've had enough time to
    # observe one is a strong sign the eyes are staying closed for long
    # stretches instead of blinking normally - treat it as urgent.
    if elapsed >= MIN_SPAN_FOR_BLINK_RATE and blink_rate < BLINK_RATE_VERY_LOW:
        info["reason"] = "Blink rate too low - eyes may be staying closed"
        return "DROWSY_SOON", info

    if blink_rate > BLINK_RATE_DROWSY and ear_dropping:
        info["reason"] = "High blink rate + falling EAR trend"
        return "DROWSY_SOON", info

    if closure_growing and nods >= HEAD_NOD_DROWSY_COUNT:
        info["reason"] = "Closures lengthening + frequent head nods"
        return "DROWSY_SOON", info

    # --- WARNING: an early single signal, not yet a full pattern ---
    if closure_growing:
        info["reason"] = "Eye closure duration trending up"
        return "WARNING", info

    if blink_rate > BLINK_RATE_WARNING:
        info["reason"] = "Blink rate above normal"
        return "WARNING", info

    if nods >= HEAD_NOD_WARNING_COUNT:
        info["reason"] = "Repeated small head nods detected"
        return "WARNING", info

    info["reason"] = "No fatigue trend detected"
    return "NORMAL", info


# ---------------------------------------------------------------
# OpenCV on-screen display helper
# ---------------------------------------------------------------

def draw_prediction_overlay(frame, status, info=None):
    """
    Draws the early-warning status onto an OpenCV BGR frame in-place.
    Call this after predict_drowsiness() each frame, right before
    cv2.imshow(...).
    """
    import cv2  # local import so this module stays optional-dependency-light

    colors = {
        "NORMAL": (0, 200, 0),        # green
        "WARNING": (0, 165, 255),     # orange
        "DROWSY_SOON": (0, 0, 255),   # red
    }
    color = colors.get(status, (255, 255, 255))

    if status == "DROWSY_SOON":
        text = "ALERT: Drowsiness Likely Soon!"
    elif status == "WARNING":
        text = "Warning: Fatigue signs detected"
    else:
        text = "Status: Normal"

    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, color, 2, cv2.LINE_AA)

    if info is not None:
        detail = f"Blink rate: {info.get('blink_rate', 0)}/min  Nods: {info.get('nod_count', 0)}"
        cv2.putText(frame, detail, (20, 65), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1, cv2.LINE_AA)

    return frame
