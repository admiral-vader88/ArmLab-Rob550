"""
Task 3.5, step 1
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

FIELDS = ["session", "lighting", "trial", "truth_x", "truth_y", "truth_color",
          "truth_size", "truth_angle", "frames", "frames_found", "found",
          "det_x", "det_y", "det_z", "det_color", "det_size", "det_angle",
          "xy_err", "angle_err", "extra_dets_per_frame"]
COLORS = ("red", "orange", "yellow", "green", "blue", "violet")
MATCH_RADIUS_MM = 40.0      # a detection farther than this from the truth is not a match


def wrap90(angle_deg):
    """Reduce an angle to [-45, 45): squares look the same every 90 degrees."""
    return float(((angle_deg + 45.0) % 90.0) - 45.0)


def parse_trial(line):
    """'200 100 red 38 0 ; 300 -100 blue 25 30' -> list of truth dicts."""
    truths = []
    for part in line.split(";"):
        part = part.strip()
        if not part:
            continue
        f = part.split()
        if len(f) != 5:
            raise ValueError(f"need 5 values (x y color size angle), got: '{part}'")
        color = f[2].lower()
        if color not in COLORS:
            raise ValueError(f"color must be one of {COLORS}, got '{f[2]}'")
        size = float(f[3])
        if size not in (25.0, 38.0):
            raise ValueError("size must be 38 or 25")
        truths.append({"x": float(f[0]), "y": float(f[1]), "color": color,
                       "size": size, "angle": wrap90(float(f[4]))})
    if not truths:
        raise ValueError("no blocks given")
    return truths


def circular_mean_mod90(angles_deg):
    """Mean of angles that repeat every 90 degrees (multiply by 4 to make a full circle)."""
    z = np.mean(np.exp(1j * np.radians(4.0 * np.asarray(angles_deg))))
    return wrap90(np.degrees(np.angle(z)) / 4.0)


def mode(values):
    vals, counts = np.unique(np.asarray(values), return_counts=True)
    return vals[np.argmax(counts)]


def capture_trial(get_detections, truths, n_frames=10):
    """
    Look at n_frames detector results and summarize each placed block.

    get_detections() must return a fresh list of detection dicts each time it is called
    (see make_live_getter, which converts camera.py's BlockDetection objects).
    Returns one result dict per truth block.
    """
    frames = [get_detections() for _ in range(n_frames)]
    results = []
    for t in truths:
        matches, extra = [], []
        for dets in frames:
            best = None
            for d in dets:
                if d["world"] is None:
                    continue
                e = np.hypot(d["world"][0] - t["x"], d["world"][1] - t["y"])
                if e <= MATCH_RADIUS_MM and (best is None or e < best[0]):
                    best = (e, d)
            if best is not None:
                matches.append(best[1])
        res = {"frames": n_frames, "frames_found": len(matches),
               "found": int(len(matches) >= 0.5 * n_frames)}
        if matches:
            dx = float(np.median([m["world"][0] for m in matches]))
            dy = float(np.median([m["world"][1] for m in matches]))
            dz = float(np.median([m["world"][2] for m in matches]))
            ang = circular_mean_mod90([m["angle_deg"] for m in matches])
            res.update({"det_x": dx, "det_y": dy, "det_z": dz,
                        "det_color": str(mode([m["color"] for m in matches])),
                        "det_size": float(mode([m["size_mm"] for m in matches])),
                        "det_angle": ang,
                        "xy_err": float(np.hypot(dx - t["x"], dy - t["y"])),
                        "angle_err": wrap90(ang - t["angle"])})
        results.append(res)

    # Detections that match no placed block (false positives), averaged over frames.
    n_extra = []
    for dets in frames:
        count = 0
        for d in dets:
            if d["world"] is None:
                count += 1
                continue
            near = any(np.hypot(d["world"][0] - t["x"], d["world"][1] - t["y"]) <= MATCH_RADIUS_MM
                       for t in truths)
            count += 0 if near else 1
        n_extra.append(count)
    extra_per_frame = float(np.mean(n_extra))
    for r in results:
        r["extra_dets_per_frame"] = extra_per_frame
    return results


def append_rows(path, session, lighting, trial, truths, results):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for t, r in zip(truths, results):
            row = {"session": session, "lighting": lighting, "trial": trial,
                   "truth_x": t["x"], "truth_y": t["y"], "truth_color": t["color"],
                   "truth_size": t["size"], "truth_angle": t["angle"]}
            row.update(r)
            w.writerow(row)


def block_to_dict(b):
    """Turn one BlockDetection (from camera.py) into the plain dict the rest of this file uses."""
    w = b.world_xyz
    return {"world": None if w is None else [float(w[0]), float(w[1]), float(w[2])],
            "color": b.color,
            "size_label": b.size_name,
            "size_mm": float(b.size_mm),
            "angle_deg": float(b.angle_deg)}


def make_live_getter(camera, timeout_s=3.0):
    """
    Wait until the detector has finished a NEW frame, then return its blocks as dicts.

    camera.detect_count goes up by one at the end of every detect_blocks() call, and
    camera.blocks_published is a copy of the finished list. We read these two (not
    camera.blocks) because camera.blocks is briefly empty while the detector is working.
    """
    last = [camera.detect_count]

    def get():
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            count = camera.detect_count
            if count != last[0]:
                last[0] = count
                return [block_to_dict(b) for b in camera.blocks_published]
            time.sleep(0.02)
        raise RuntimeError("the detector did not produce new results (is the video thread running?)")
    return get


HELP = """
Block detector logger (Task 3.5). Type what you placed, for example:
    200 100 red 38 0 ; 300 -100 blue 25 30
  = x y color size angle ; x y color size angle ...   (mm, mm, name, 38 or 25, degrees)
Commands: show | light <text> | q
"""


def run_console(camera, out, lighting, frames):
    get = make_live_getter(camera)
    session = time.strftime("%Y%m%d_%H%M%S")
    trial = 0
    print(HELP)
    print(f"Logging to {out}. Lighting note: '{lighting}'")
    while True:
        try:
            line = input("trial> ").strip()
        except EOFError:
            print("No terminal input is available, so the logger stopped.")
            return
        low = line.lower()
        if low in ("q", "quit", "exit"):
            print("Logger stopped.")
            return
        if not line:
            continue
        if low.startswith("light "):
            lighting = line[6:].strip()
            print(f"  lighting note is now '{lighting}'")
            continue
        if low == "show":
            for d in get():
                w = d["world"]
                where = "no depth" if w is None else f"({w[0]:.0f}, {w[1]:.0f}, {w[2]:.0f})"
                print(f"  {d['color']} {d['size_label']} {where} angle {d['angle_deg']:.0f}")
            continue
        if not camera.camera_calibrated:
            print("  the camera is not calibrated: click Calibrate in the GUI first")
            continue
        try:
            truths = parse_trial(line)
        except ValueError as exc:
            print("  input error:", exc)
            continue
        results = capture_trial(get, truths, frames)
        trial += 1
        append_rows(out, session, lighting, trial, truths, results)
        for t, r in zip(truths, results):
            tag = f"{t['color']:6s} {t['size']:.0f} at ({t['x']:.0f},{t['y']:.0f})"
            if r["found"]:
                print(f"  {tag}: found {r['frames_found']}/{r['frames']}, "
                      f"xy error {r['xy_err']:.1f} mm, saw {r['det_color']}, "
                      f"angle error {r['angle_err']:+.1f}")
            else:
                print(f"  {tag}: NOT FOUND ({r['frames_found']}/{r['frames']} frames)")
        if results[0]["extra_dets_per_frame"] > 0:
            print(f"  note: {results[0]['extra_dets_per_frame']:.1f} detections per frame "
                  "matched none of the blocks you placed")


def start_console_logger(camera, out="detector_trials.csv", lighting="unspecified", frames=10):
    """Start the terminal logger in a background thread (called from control_station.py)."""
    import threading
    th = threading.Thread(target=run_console, args=(camera, out, lighting, frames),
                          daemon=True, name="detector-logger")
    th.start()
    return th