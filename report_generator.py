"""
report_generator.py
---------------------
"Driver Report" advanced feature: at the end of a session, dump a
JSON + human-readable summary (and a PNG chart of the attention
score over time, if matplotlib is available). Great for a demo
slide: "here's what the system logged during a 2-minute drive."
"""

import os
import json
import time
import config


def generate_report(drowsy_status, distraction_status, attention_score, session_start_time):
    os.makedirs(config.REPORT_OUTPUT_DIR, exist_ok=True)
    duration_sec = round(time.time() - session_start_time, 1)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    summary = {
        "session_duration_sec": duration_sec,
        "total_sleep_events": drowsy_status["sleep_counter"],
        "final_fatigue_score": drowsy_status["fatigue_score"],
        "final_blink_rate_per_min": drowsy_status["blink_rate_per_min"],
        "total_distraction_events": distraction_status["distraction_events"],
        "final_attention_score": attention_score.score,
        "min_attention_score": min((s for _, s in attention_score.history), default=100),
        "avg_attention_score": (
            round(sum(s for _, s in attention_score.history) / len(attention_score.history), 1)
            if attention_score.history else 100
        ),
    }

    json_path = os.path.join(config.REPORT_OUTPUT_DIR, f"session_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    txt_path = os.path.join(config.REPORT_OUTPUT_DIR, f"session_{timestamp}.txt")
    with open(txt_path, "w") as f:
        f.write("DRIVER SESSION REPORT\n")
        f.write("=" * 30 + "\n")
        for k, v in summary.items():
            f.write(f"{k.replace('_', ' ').title()}: {v}\n")

    _maybe_plot_chart(attention_score, timestamp)

    return summary, json_path, txt_path


def _maybe_plot_chart(attention_score, timestamp):
    if not attention_score.history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")  # no GUI needed, just save to file
        import matplotlib.pyplot as plt

        times = [t for t, _ in attention_score.history]
        scores = [s for _, s in attention_score.history]
        start = times[0]
        rel_times = [t - start for t in times]

        plt.figure(figsize=(8, 3))
        plt.plot(rel_times, scores, color="tab:blue")
        plt.title("Attention Score Over Session")
        plt.xlabel("Time (s)")
        plt.ylabel("Attention Score")
        plt.ylim(0, 100)
        plt.tight_layout()
        chart_path = os.path.join(config.REPORT_OUTPUT_DIR, f"session_{timestamp}_chart.png")
        plt.savefig(chart_path)
        plt.close()
    except ImportError:
        pass  # matplotlib optional; report still works without the chart