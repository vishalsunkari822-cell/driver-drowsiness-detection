"""
main.py
--------
Driver Drowsiness & Distraction Monitoring System
Combines: EAR-based drowsiness detection, head-pose distraction
detection, escalating alerts, live attention score, night mode,
and an end-of-session driver report.

Run:
    python main.py

Keys while running:
    q  - quit (also saves a session report)
    n  - toggle night mode (low-light enhancement)
    r  - reset session stats
"""

import time
import cv2
import mediapipe as mp

import config
from ear_utils import eye_aspect_ratio, landmarks_to_pixel_coords
from drowsiness_detector import DrowsinessDetector
from distraction_detector import DistractionDetector
from attention_score import AttentionScore
from alert_system import AlertSystem
import ui_overlay
import report_generator


def apply_night_mode(frame):
    """CLAHE-based contrast boost so face landmarks are still trackable in low light."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP_LIMIT, tileGridSize=config.CLAHE_TILE_GRID)
    l = clahe.apply(l)
    enhanced = cv2.merge((l, a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def main():
    # ---------- setup ----------
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check CAMERA_INDEX in config.py "
              "and make sure no other app is using the camera.")
        return

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    drowsiness = DrowsinessDetector()
    distraction = DistractionDetector(config.FRAME_WIDTH, config.FRAME_HEIGHT)
    attention = AttentionScore()
    alerts = AlertSystem()

    night_mode = config.NIGHT_MODE_DEFAULT
    session_start = time.time()
    frame_count = 0
    fps = 0.0
    prev_time = time.time()

    print("Driver Monitoring System running. Press 'q' to quit, 'n' for night mode, 'r' to reset.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("WARNING: Failed to read frame from camera. Retrying...")
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)  # mirror for natural selfie-view
            frame_count += 1

            # performance: optionally skip processing on some frames
            do_process = (frame_count % config.PROCESS_EVERY_N_FRAMES == 0)

            proc_frame = apply_night_mode(frame) if night_mode else frame
            rgb_frame = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)

            drowsy_status = None
            distraction_status = None
            face_found = False

            if do_process:
                results = face_mesh.process(rgb_frame)

                if results.multi_face_landmarks:
                    face_found = True
                    face_landmarks = results.multi_face_landmarks[0]
                    h, w = frame.shape[:2]
                    landmarks_px = landmarks_to_pixel_coords(face_landmarks, w, h)

                    left_ear = eye_aspect_ratio(landmarks_px, config.LEFT_EYE_EAR_IDX)
                    right_ear = eye_aspect_ratio(landmarks_px, config.RIGHT_EYE_EAR_IDX)
                    avg_ear = (left_ear + right_ear) / 2.0

                    drowsy_status = drowsiness.update(avg_ear)
                    distraction_status = distraction.update(landmarks_px)

                    now = time.time()
                    score = attention.update(
                        eyes_closed=(drowsy_status["eye_state"] == "CLOSED"),
                        is_distracted=distraction_status["is_distracted"],
                        timestamp=now,
                    )

                    # ---------- alerts (state-driven: drowsy > distracted > normal) ----------
                    alerts.update(
                        is_drowsy=drowsy_status["is_drowsy"],
                        is_distracted=distraction_status["is_distracted"],
                    )
                else:
                    # No face visible -- treat as a distraction state so the
                    # system keeps reminding the driver until they're back
                    # in frame and facing forward, instead of going silent.
                    alerts.update(is_drowsy=False, is_distracted=True)

            # ---------- FPS calc ----------
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)  # smoothed FPS

            # ---------- draw UI ----------
            if face_found:
                frame = ui_overlay.draw_overlay(
                    frame, drowsy_status, distraction_status, attention, night_mode, fps
                )
            else:
                frame = ui_overlay.draw_no_face_warning(frame)

            cv2.imshow("Driver Drowsiness & Distraction Monitor", frame)

            # ---------- key handling ----------
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("n"):
                night_mode = not night_mode
                print(f"Night mode: {'ON' if night_mode else 'OFF'}")
            elif key == ord("r"):
                drowsiness.reset_session()
                distraction.reset_session()
                attention.reset_session()
                alerts.shutdown()  # stop any active alarm before resetting
                session_start = time.time()
                print("Session stats reset.")

    except KeyboardInterrupt:
        print("Interrupted by user.")

    finally:
        alerts.shutdown()  # stop any looping alarm cleanly before exiting

        # ---------- generate report on exit ----------
        if drowsy_status and distraction_status:
            summary, json_path, txt_path = report_generator.generate_report(
                drowsy_status, distraction_status, attention, session_start
            )
            print("\n--- SESSION SUMMARY ---")
            for k, v in summary.items():
                print(f"{k}: {v}")
            print(f"\nSaved report to: {json_path} and {txt_path}")

        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()


if __name__ == "__main__":
    main()