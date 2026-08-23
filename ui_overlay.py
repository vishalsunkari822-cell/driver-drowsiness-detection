"""
ui_overlay.py
--------------
Everything drawn on top of the webcam feed: eye status, distraction
warning, attention score bar, alert banner, and a small stats panel.
Keeping all drawing code in one place makes it easy to restyle
right before your demo without touching the detection logic.
"""

import cv2

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (0, 0, 255)
GREEN = (0, 200, 0)
AMBER = (0, 200, 255)


def draw_overlay(frame, drowsy_status, distraction_status, attention_score, night_mode, fps):
    h, w = frame.shape[:2]

    # semi-transparent side panel for readability
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (300, 190), BLACK, -1)
    frame = cv2.addWeighted(panel, 0.35, frame, 0.65, 0)

    y = 25
    _text(frame, f"EAR: {drowsy_status['ear']:.3f}", 10, y)
    y += 25
    eye_color = RED if drowsy_status["eye_state"] == "CLOSED" else GREEN
    _text(frame, f"Eyes: {drowsy_status['eye_state']}", 10, y, eye_color)
    y += 25
    _text(frame, f"Blink rate: {drowsy_status['blink_rate_per_min']}/min", 10, y)
    y += 25
    _text(frame, f"Sleep events: {drowsy_status['sleep_counter']}", 10, y)
    y += 25
    fatigue_color = RED if drowsy_status["fatigue_score"] > 60 else (AMBER if drowsy_status["fatigue_score"] > 30 else GREEN)
    _text(frame, f"Fatigue: {drowsy_status['fatigue_score']}/100", 10, y, fatigue_color)
    y += 25
    dir_color = RED if distraction_status["direction"] != "FORWARD" else GREEN
    _text(frame, f"Head: {distraction_status['direction']}", 10, y, dir_color)
    y += 25
    _text(frame, f"FPS: {fps:.1f}" + ("  [NIGHT]" if night_mode else ""), 10, y)

    # Attention score bar (top-right)
    label, color = attention_score.level_label()
    score = attention_score.score
    bar_x1, bar_y1 = w - 220, 20
    bar_x2, bar_y2 = w - 20, 45
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), WHITE, 2)
    fill_x2 = int(bar_x1 + (bar_x2 - bar_x1) * (score / 100))
    cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x2, bar_y2), color, -1)
    _text(frame, f"Attention: {int(score)} ({label})", bar_x1, bar_y1 - 10, WHITE, scale=0.55)

    # Big centered alert banner
    if drowsy_status["is_drowsy"]:
        _banner(frame, "DROWSINESS ALERT - WAKE UP!", RED)
    elif distraction_status["is_distracted"]:
        _banner(frame, "EYES ON THE ROAD!", AMBER)

    return frame


def _text(frame, text, x, y, color=WHITE, scale=0.6, thickness=2):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _banner(frame, text, color):
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
    x = (w - tw) // 2
    y = h - 40
    cv2.rectangle(frame, (x - 15, y - th - 15), (x + tw + 15, y + 10), BLACK, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)


def draw_no_face_warning(frame):
    h, w = frame.shape[:2]
    _banner(frame, "FACE NOT DETECTED", AMBER)
    return frame