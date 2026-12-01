r"""Replay recorded uncertain intervals and compare prediction drift only.

The source CSV stores candidate distances to the old prediction, not candidate
coordinates. Consequently this replay fixes the recorded statuses and measures
prediction trajectories; it does not claim new assignments or detections.
Run from the project root with the project environment:
    .\.venv\Scripts\python.exe "image processing\tracking\compare_prediction_drift_offline.py"
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
from ids_ueye_live_bead_tracking_prediction_decay_experiment import (
    DEFAULT_MAX_EXTRAPOLATION_FRAMES,
    DEFAULT_VELOCITY_DECAY,
    advance_uncertain_prediction,
    associate,
)

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "captures" / "live_bead_tracking_20261022_204735.csv"
SCENARIOS = {2: 140, 1: 441, 3: 498, 4: 532}
UNCERTAIN = {"ambiguous", "missing", "inactive"}


def read_rows():
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def replay_track(rows, track_id, inactive_frame):
    by_frame = {int(r["frame"]): r for r in rows if int(r["track_id"]) == track_id}
    first_uncertain = inactive_frame - 4
    baseline = by_frame[first_uncertain - 1]
    baseline_position = (float(baseline["confirmed_x_px"]), float(baseline["confirmed_y_px"]))
    before = by_frame[first_uncertain]
    previous = by_frame[first_uncertain - 1]
    old_pred = (float(previous["predicted_x_px"]), float(previous["predicted_y_px"]))
    first_old = (float(before["predicted_x_px"]), float(before["predicted_y_px"]))
    velocity = (first_old[0] - old_pred[0], first_old[1] - old_pred[1])
    new_state = {"confirmed_position": baseline_position,
                 "last_confirmed_position": baseline_position,
                 "predicted_position": old_pred, "velocity": velocity,
                 "missed": 0, "uncertain_frames": 0}
    old_final = new_final = None
    old_max_drift = new_max_drift = 0.0
    statuses = []
    old_trace, new_trace = [], []
    for frame in range(first_uncertain, inactive_frame + 1):
        row = by_frame[frame]
        status = row["status"]
        if status not in UNCERTAIN:
            raise AssertionError(f"expected uncertain status at T{track_id} frame {frame}, got {status}")
        statuses.append(status)
        old_final = (float(row["predicted_x_px"]), float(row["predicted_y_px"]))
        new_pred, new_velocity, uncertain_count = advance_uncertain_prediction(
            new_state, DEFAULT_VELOCITY_DECAY, DEFAULT_MAX_EXTRAPOLATION_FRAMES)
        new_state.update(predicted_position=new_pred, velocity=new_velocity,
                         uncertain_frames=uncertain_count)
        old_drift = math.dist(old_final, baseline_position)
        new_drift = math.dist(new_pred, baseline_position)
        old_max_drift = max(old_max_drift, old_drift)
        new_max_drift = max(new_max_drift, new_drift)
        old_trace.append(old_final)
        new_trace.append(new_pred)
    if statuses[-1] != "inactive" or statuses.count("inactive") != 1:
        raise AssertionError(f"T{track_id} did not become inactive only at its specified final frame")
    if len(statuses) != 5:
        raise AssertionError(f"T{track_id}: expected five uncertain frames; got {len(statuses)}")
    return {
        "track": track_id, "first_uncertain": first_uncertain,
        "inactive_frame": inactive_frame, "statuses": statuses,
        "old_final_drift": math.dist(old_final, baseline_position),
        "new_final_drift": math.dist(new_trace[-1], baseline_position),
        "old_max_drift": old_max_drift, "new_max_drift": new_max_drift,
        "old_final": old_final, "new_final": new_trace[-1],
        "confirmed": baseline_position,
    }


def main():
    rows = read_rows()
    results = [replay_track(rows, tid, frame) for tid, frame in SCENARIOS.items()]
    print(f"Replay source: {CSV_PATH}")
    print(f"Assumptions: recorded statuses fixed; decay={DEFAULT_VELOCITY_DECAY}; "
          f"extrapolate={DEFAULT_MAX_EXTRAPOLATION_FRAMES} uncertain frames")
    print("No camera or detector was used; assignment outcomes are not recomputed.")
    for r in results:
        ratio = (1.0 - r["new_final_drift"] / r["old_final_drift"]
                 if r["old_final_drift"] else 0.0)
        print(f"T{r['track']} frames {r['first_uncertain']} to {r['inactive_frame']}: "
              f"statuses={','.join(r['statuses'])}; inactivity unchanged at frame {r['inactive_frame']}; "
              f"final drift {r['old_final_drift']:.2f}px -> {r['new_final_drift']:.2f}px "
              f"({ratio:.1%} lower); max drift {r['old_max_drift']:.2f}px -> "
              f"{r['new_max_drift']:.2f}px; new prediction=({r['new_final'][0]:.3f},"
              f"{r['new_final'][1]:.3f})")
        assert r["new_final_drift"] < r["old_final_drift"] or r["old_final_drift"] == 0
    # Unit checks: prediction never rewrites confirmation, and inactive IDs cannot resume.
    state = {"confirmed_position": (10.0, 10.0), "last_confirmed_position": (10.0, 10.0),
             "predicted_position": (10.0, 10.0), "velocity": (20.0, 0.0),
             "missed": 0, "uncertain_frames": 0}
    p1, v1, n1 = advance_uncertain_prediction(state, DEFAULT_VELOCITY_DECAY,
                                               DEFAULT_MAX_EXTRAPOLATION_FRAMES)
    state.update(predicted_position=p1, velocity=v1, uncertain_frames=n1)
    p2, v2, n2 = advance_uncertain_prediction(state, DEFAULT_VELOCITY_DECAY,
                                               DEFAULT_MAX_EXTRAPOLATION_FRAMES)
    state.update(predicted_position=p2, velocity=v2, uncertain_frames=n2)
    p3, _, _ = advance_uncertain_prediction(state, DEFAULT_VELOCITY_DECAY,
                                              DEFAULT_MAX_EXTRAPOLATION_FRAMES)
    assert p1 == (17.0, 10.0) and p2 == (19.45, 10.0) and p3 == p2
    assert state["last_confirmed_position"] == (10.0, 10.0)
    inactive = {7: {"confirmed_position": (20.0, 20.0),
                    "last_confirmed_position": (20.0, 20.0),
                    "predicted_position": (20.0, 20.0), "velocity": (0.0, 0.0),
                    "missed": 5, "uncertain_frames": 5, "status": "inactive"}}
    visible, current, _ = associate(inactive, [cv2.KeyPoint(21.0, 20.0, 3.0)], 50.0)
    assert not visible and current[7]["status"] == "inactive"
    assert current[7]["confirmed_position"] == (20.0, 20.0)
    print("PASS: all four recorded failure intervals retain their recorded five uncertain "
          "rows and inactivity frames in this fixed-status replay, while prediction drift falls.")
    print("PASS: last-confirmed position stays fixed during uncertainty; prediction holds "
          "after the configured horizon; inactive IDs are not reacquired.")


if __name__ == "__main__":
    main()
