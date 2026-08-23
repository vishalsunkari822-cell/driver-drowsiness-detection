"""
drowsiness_detector.py
-----------------------
Feature A: Drowsiness Detection

Tracks:
- Real-time eye state (OPEN / CLOSED) using EAR
- Sleep counter (how many "drowsy events" have happened this session)
- Blink rate (blinks per minute)
- Fatigue score (0-100, rises the more the driver has been drowsy/blinking a lot)

This class is self-contained: feed it EAR values frame by frame,
it hands back a status dict you can pass straight to the UI overlay.
"""

import time
import config


class DrowsinessDetector:
    def __init__(self):
        self.closed_frame_count = 0        # consecutive frames eyes have been closed
        self.eyes_closed = False
        self.eye_closed_start_time = None

        self.sleep_counter = 0             # number of "drowsy" events (long closures)
        self.blink_count = 0               # number of quick blinks
        self.blink_timestamps = []         # for rolling blink-rate calc

        self.total_closed_time = 0.0       # cumulative seconds eyes were closed
        self.fatigue_score = 0.0           # 0-100

        self.is_drowsy = False             # true while in an active drowsy alert state
        self.session_start = time.time()

    def update(self, avg_ear):
        """
        Call this once per frame with the current average EAR
        (average of left and right eye EAR). Returns a status dict.
        """
        now = time.time()
        eye_closed_this_frame = avg_ear < config.EAR_THRESHOLD

        if eye_closed_this_frame:
            if not self.eyes_closed:
                # transition: open -> closed
                self.eyes_closed = True
                self.eye_closed_start_time = now
            self.closed_frame_count += 1
        else:
            if self.eyes_closed:
                # transition: closed -> open. Decide blink vs drowsy event.
                closed_duration = now - (self.eye_closed_start_time or now)
                self._handle_eye_reopened(closed_duration)
            self.eyes_closed = False
            self.closed_frame_count = 0
            self.is_drowsy = False

        # While eyes remain closed, check if we've crossed the drowsy time threshold
        if self.eyes_closed and self.eye_closed_start_time is not None:
            closed_duration = now - self.eye_closed_start_time
            if closed_duration >= config.DROWSY_ALERT_SECONDS:
                self.is_drowsy = True

        self._update_fatigue_score()

        return {
            "ear": avg_ear,
            "eye_state": "CLOSED" if self.eyes_closed else "OPEN",
            "is_drowsy": self.is_drowsy,
            "sleep_counter": self.sleep_counter,
            "blink_rate_per_min": self._current_blink_rate(),
            "fatigue_score": round(self.fatigue_score, 1),
        }

    def _handle_eye_reopened(self, closed_duration_sec):
        frames_closed = self.closed_frame_count
        self.total_closed_time += closed_duration_sec

        if config.BLINK_MIN_FRAMES <= frames_closed <= config.BLINK_MAX_FRAMES:
            # short closure -> a normal blink
            self.blink_count += 1
            self.blink_timestamps.append(time.time())
        elif frames_closed > config.BLINK_MAX_FRAMES:
            # long closure -> a drowsiness / "microsleep" event
            self.sleep_counter += 1

    def _current_blink_rate(self):
        """Blinks in the last 60 seconds, extrapolated to a per-minute rate."""
        now = time.time()
        self.blink_timestamps = [t for t in self.blink_timestamps if now - t <= 60]
        return len(self.blink_timestamps)

    def _update_fatigue_score(self):
        """
        Simple, explainable fatigue formula for demo purposes:
        - Each sleep event (microsleep) adds weight
        - Cumulative closed-eye time adds weight
        - Abnormally high or low blink rate adds a little weight
          (very low blink rate can indicate a fixed/drowsy stare;
           very high can indicate strain)
        """
        blink_rate = self._current_blink_rate()
        blink_penalty = 0
        if blink_rate < 5 or blink_rate > 30:
            blink_penalty = 5

        score = (self.sleep_counter * 12) + (self.total_closed_time * 1.5) + blink_penalty
        self.fatigue_score = min(100.0, score)

    def reset_session(self):
        self.__init__()