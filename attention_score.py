"""
attention_score.py
--------------------
Feature D: Attention Score (the headline demo feature)

A single 0-100 number that's easy for judges to read at a glance.
Starts at 100. Drains when eyes are closed or driver is distracted.
Recovers slowly when the driver is attentive again, so the score
tells a "story" over the session instead of just flickering.
"""

import config


class AttentionScore:
    def __init__(self):
        self.score = float(config.ATTENTION_START_SCORE)
        self.history = []  # (timestamp, score) pairs for the report/graph

    def update(self, eyes_closed: bool, is_distracted: bool, timestamp: float):
        if eyes_closed:
            self.score -= config.ATTENTION_DECAY_EYES_CLOSED
        if is_distracted:
            self.score -= config.ATTENTION_DECAY_DISTRACTED
        if not eyes_closed and not is_distracted:
            self.score += config.ATTENTION_RECOVERY_RATE

        self.score = max(config.ATTENTION_MIN, min(config.ATTENTION_MAX, self.score))
        self.history.append((timestamp, round(self.score, 1)))
        return round(self.score, 1)

    def level_label(self):
        """A friendly label to show alongside the raw number."""
        if self.score >= 80:
            return "FOCUSED", (0, 200, 0)      # green (BGR for OpenCV)
        elif self.score >= 50:
            return "MODERATE", (0, 200, 255)   # amber
        else:
            return "LOW", (0, 0, 255)          # red

    def reset_session(self):
        self.__init__()