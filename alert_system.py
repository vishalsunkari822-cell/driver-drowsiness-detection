"""
alert_system.py
-----------------
Feature C: Alert System (state-driven redesign)

Behaves like a real co-driver instead of firing one-off alerts:

- Three states: NORMAL, DROWSY_ALERT_ACTIVE, DISTRACTION_ALERT_ACTIVE
- Entering DROWSY_ALERT_ACTIVE starts a looping alarm (continuous beep +
  repeated "Wake up!" voice message) that keeps going until the driver
  is no longer drowsy.
- Entering DISTRACTION_ALERT_ACTIVE starts a repeated "Focus on the
  road" voice reminder that keeps going until the driver looks forward
  again. No beep for distraction -- voice only, so it doesn't sound
  identical to the drowsiness alarm.
- Drowsiness always wins: if both conditions are true at once, only the
  drowsiness alarm plays.
- State transitions only happen on CHANGE, not every frame -- calling
  update() every frame with the same values is a cheap no-op, so
  main.py can call it unconditionally in its loop without worrying
  about re-triggering audio.

Everything audio-related runs on a single background thread per alarm
(started on state entry, stopped on state exit) so the video loop is
never blocked.
"""

import time
import threading
import platform
import numpy as np
import config

try:
    import simpleaudio as sa
    _HAS_SIMPLEAUDIO = True
except ImportError:
    _HAS_SIMPLEAUDIO = False

# winsound ships built into Python on Windows -- no pip install needed.
# Preferred on Windows since simpleaudio needs a C++ compiler to build,
# which most laptops don't have set up.
try:
    import winsound
    _HAS_WINSOUND = platform.system() == "Windows"
except ImportError:
    _HAS_WINSOUND = False

try:
    import pyttsx3
    _HAS_PYTTSX3 = True
except ImportError:
    _HAS_PYTTSX3 = False


# ---------------- states ----------------
NORMAL = "NORMAL"
DROWSY_ALERT_ACTIVE = "DROWSY_ALERT_ACTIVE"
DISTRACTION_ALERT_ACTIVE = "DISTRACTION_ALERT_ACTIVE"

_VOICE_MESSAGES = {
    DROWSY_ALERT_ACTIVE: "Wake up! You are feeling sleepy.",
    DISTRACTION_ALERT_ACTIVE: "Focus on the road.",
}


def _generate_beep_wave(freq_hz, duration_ms, sample_rate=44100):
    """Generate a simple sine-wave beep as 16-bit PCM audio, in memory (simpleaudio fallback)."""
    t = np.linspace(0, duration_ms / 1000, int(sample_rate * duration_ms / 1000), False)
    wave = np.sin(freq_hz * t * 2 * np.pi)
    audio = (wave * (2 ** 15 - 1) / np.max(np.abs(wave))).astype(np.int16)
    return audio, sample_rate


class AlertSystem:
    def __init__(self):
        self._beep_audio, self._sample_rate = _generate_beep_wave(
            config.BEEP_FREQ_HZ, config.BEEP_DURATION_MS
        )

        self._state = NORMAL
        self._state_lock = threading.Lock()

        self._alarm_thread = None
        self._stop_event = threading.Event()
        self.is_alarm_playing = False   # exposed flags, per your requirement #6
        self.is_voice_running = False

        self._tts_engine = None
        if config.ENABLE_VOICE_ALERTS and _HAS_PYTTSX3:
            try:
                self._tts_engine = pyttsx3.init()
                self._tts_engine.setProperty("rate", 165)
            except Exception:
                self._tts_engine = None  # fail silently, beeps still work

    # ---------- public API ----------

    def update(self, is_drowsy: bool, is_distracted: bool):
        """
        Call this once per frame with the current detection booleans.
        Drowsiness takes priority over distraction. Safe to call every
        frame with unchanged values -- only a state CHANGE starts or
        stops audio.
        """
        if is_drowsy:
            desired_state = DROWSY_ALERT_ACTIVE
        elif is_distracted:
            desired_state = DISTRACTION_ALERT_ACTIVE
        else:
            desired_state = NORMAL

        with self._state_lock:
            if desired_state == self._state:
                return  # no change -> do nothing, avoids re-triggering audio every frame

            self._stop_alarm_locked()
            self._state = desired_state

            if desired_state != NORMAL:
                self._start_alarm_locked(desired_state)

    def shutdown(self):
        """Call on app exit to cleanly stop any playing alarm."""
        with self._state_lock:
            self._stop_alarm_locked()
            self._state = NORMAL

    # ---------- internals ----------

    def _start_alarm_locked(self, state):
        self._stop_event = threading.Event()
        self.is_alarm_playing = True
        self.is_voice_running = True
        self._alarm_thread = threading.Thread(
            target=self._alarm_loop, args=(state, self._stop_event), daemon=True
        )
        self._alarm_thread.start()

    def _stop_alarm_locked(self):
        if self._alarm_thread is not None and self._alarm_thread.is_alive():
            self._stop_event.set()
        self.is_alarm_playing = False
        self.is_voice_running = False

    def _alarm_loop(self, state, stop_event):
        """
        Runs on its own thread for the lifetime of one alert state.
        Drowsy: continuous beep + voice repeated every ALARM_VOICE_REPEAT_SECONDS.
        Distracted: voice-only reminder repeated on the same interval, no beep.
        Exits as soon as stop_event is set (i.e. the state changed).
        """
        message = _VOICE_MESSAGES[state]
        beep_this_state = (state == DROWSY_ALERT_ACTIVE) and config.ENABLE_BEEP_ALERTS

        self._speak_blocking(message)
        last_voice_time = time.time()

        while not stop_event.is_set():
            if beep_this_state:
                self._beep()

            now = time.time()
            if now - last_voice_time >= config.ALARM_VOICE_REPEAT_SECONDS:
                if stop_event.is_set():
                    break
                self._speak_blocking(message)
                last_voice_time = time.time()

            gap = config.ALARM_BEEP_GAP_SECONDS if beep_this_state else 0.3
            if stop_event.wait(timeout=gap):
                break

    def _beep(self):
        # Prefer winsound on Windows: built in, no compiler needed.
        if _HAS_WINSOUND:
            try:
                winsound.Beep(config.BEEP_FREQ_HZ, config.BEEP_DURATION_MS)
            except Exception:
                pass
            return

        if _HAS_SIMPLEAUDIO:
            try:
                play_obj = sa.play_buffer(self._beep_audio, 1, 2, self._sample_rate)
                play_obj.wait_done()  # block so the loop's gap timing stays accurate
                return
            except Exception:
                pass

        print("\a", end="", flush=True)  # terminal bell, last resort

    def _speak_blocking(self, message):
        """
        Runs on the alarm thread (already off the main video loop), so
        blocking here is fine -- it just pauses beeping for the moment
        the sentence is spoken, then the loop resumes.
        """
        if not config.ENABLE_VOICE_ALERTS or self._tts_engine is None:
            return
        try:
            self._tts_engine.say(message)
            self._tts_engine.runAndWait()
        except Exception:
            pass