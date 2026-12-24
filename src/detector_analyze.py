"""
Task 3.5
"""
import csv
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["red", "orange", "yellow", "green", "blue", "violet"]
BOARD_CENTER = (250.0, 0.0)             # world x, y of the middle of the board
X_RANGE, Y_RANGE = (100.0, 400.0), (-300.0, 300.0)
MARGIN = 50.0                           # workspace view margin in pixels (1 px = 1 mm)

OUT = []


def say(text=""):
    print(text)
    OUT.append(text)


def to_workspace_px(x, y):
    """World (x, y) -> workspace view pixel, same convention as camera.py."""
    return MARGIN + (Y_RANGE[1] - y), MARGIN + (X_RANGE[1] - x)


def load(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            row = dict(r)
            for k in ("truth_x", "truth_y", "truth_size", "truth_angle", "frames",
                      "frames_found", "found", "extra_dets_per_frame"):
                row[k] = float(r[k])
            for k in ("det_x", "det_y", "det_z", "det_size", "det_angle", "xy_err", "angle_err"):
                row[k] = float(r[k]) if r[k] not in ("", None) else np.nan
            rows.append(row)
    return rows


def draw_board(ax):
    bx = [MARGIN, 650, 650, MARGIN, MARGIN]
    by = [350, 350, MARGIN, MARGIN, 350]
    ax.plot(bx, by, "k-", linewidth=2)
    ax.set_xlim(0, 700)
    ax.set_ylim(400, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Workspace X (pixel)")
    ax.set_ylabel("Workspace Y (pixel)")


def position_section(rows):
    found = [r for r in rows if r["found"] and np.isfinite(r["xy_err"])]
    say("POSITION")
    if not found:
        say("  no blocks were found, nothing to report")
        return
    err = np.array([r["xy_err"] for r in found])
    ex = np.array([r["det_x"] - r["truth_x"] for r in found])
    ey = np.array([r["det_y"] - r["truth_y"] for r in found])
    ez = np.array([r["det_z"] - r["truth_size"] for r in found])
    say(f"  blocks found: {len(found)}")
    say(f"  xy error: mean {err.mean():.2f} mm, median {np.median(err):.2f} mm, "
        f"max {err.max():.2f} mm, std {err.std():.2f} mm")
    say(f"  signed bias: x {ex.mean():+.2f} mm, y {ey.mean():+.2f} mm "
        "(a bias that does not average to zero points at calibration, not noise)")
    say(f"  height of top face minus true block height: mean {ez.mean():+.2f} mm, "
        f"max abs {np.abs(ez).max():.2f} mm")

    dist = np.array([np.hypot(r["truth_x"] - BOARD_CENTER[0], r["truth_y"] - BOARD_CENTER[1])
                     for r in found])
    say("  error against distance from the board center:")
    edges = [0, 100, 200, 300, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dist >= lo) & (dist < hi)
        if m.any():
            label = f"{lo:.0f} to {hi:.0f} mm" if hi < 1e8 else f"over {lo:.0f} mm"
            say(f"    {label:16s} n={m.sum():3d}  mean {err[m].mean():.2f} mm  max {err[m].max():.2f} mm")
    if len(found) >= 3 and dist.std() > 0:
        slope, icpt = np.polyfit(dist, err, 1)
        say(f"  straight line fit: error = {icpt:.2f} mm + {slope * 100:.2f} mm per 100 mm of distance")

    # Map, same style as the Checkpoint 2 board plane heatmap.
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    pts = np.array([to_workspace_px(r["truth_x"], r["truth_y"]) for r in found])
    drew = False
    if len(found) >= 4:
        try:
            top = max(float(np.percentile(err, 98)), 1.0)
            cs = ax.tricontourf(pts[:, 0], pts[:, 1], err, levels=100, cmap="jet",
                                vmin=0, vmax=top)
            cbar = fig.colorbar(cs, ax=ax)
            cbar.set_label("Detected position error (mm)")
            drew = True
        except (RuntimeError, ValueError):
            drew = False              # points on one line: cannot triangulate
    if not drew:
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=err, cmap="jet", s=60)
        fig.colorbar(sc, ax=ax).set_label("Detected position error (mm)")
    ax.plot(pts[:, 0], pts[:, 1], "k.", markersize=4)
    draw_board(ax)
    ax.set_title("Block Detector Position Error")
    fig.savefig("position_error_map.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.scatter(dist, err, s=22)
    if len(found) >= 3 and dist.std() > 0:
        xs = np.linspace(dist.min(), dist.max(), 10)
        ax.plot(xs, slope * xs + icpt, "r--", label="straight line fit")
        ax.legend()
    ax.set_xlabel("Distance from board center (mm)")
    ax.set_ylabel("xy error (mm)")
    ax.set_title("Position error against distance from the center")
    fig.tight_layout()
    fig.savefig("position_error_vs_distance.png", dpi=200)
    plt.close(fig)


def confusion(rows, ax_title="Color confusion matrix"):
    cols = COLORS + ["unknown", "not found"]
    M = np.zeros((len(COLORS), len(cols)), dtype=int)
    for r in rows:
        i = COLORS.index(r["truth_color"])
        if not r["found"]:
            j = len(cols) - 1
        else:
            j = cols.index(r["det_color"]) if r["det_color"] in cols else len(COLORS)
        M[i, j] += 1
    return M, cols


def color_section(rows):
    say("COLOR")
    M, cols = confusion(rows)
    for i, c in enumerate(COLORS):
        n = M[i].sum()
        if n:
            say(f"  {c:7s} right {M[i, i]}/{n} ({100.0 * M[i, i] / n:.0f}%)")
    off = [(M[i, j], COLORS[i], cols[j]) for i in range(len(COLORS))
           for j in range(len(cols)) if i != j and cols[j] != "not found" and M[i, j] > 0]
    off.sort(reverse=True)
    if off:
        say("  most common mistakes (true color -> detected color):")
        for n, a, b in off[:5]:
            say(f"    {a} -> {b}: {n} times")
        # lighting split: which lighting caused the mistakes
        by_light = {}
        for r in rows:
            if r["found"] and r["det_color"] != r["truth_color"]:
                by_light.setdefault(r["lighting"], []).append(f"{r['truth_color']}->{r['det_color']}")
        for light, lst in by_light.items():
            say(f"    under '{light}': {', '.join(sorted(set(lst)))} ({len(lst)} mistakes)")
    else:
        say("  no color mistakes in this data")

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    norm = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticks(range(len(COLORS)))
    ax.set_yticklabels(COLORS)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Detected color")
    ax.set_ylabel("True color")
    ax.set_title("Color confusion matrix (counts, shading = row fraction)")
    fig.colorbar(im, ax=ax, label="fraction of that true color")
    fig.tight_layout()
    fig.savefig("color_confusion.png", dpi=200)
    plt.close(fig)


def size_angle_section(rows):
    found = [r for r in rows if r["found"] and np.isfinite(r["det_size"])]
    say("SIZE AND ORIENTATION")
    for s in (38.0, 25.0):
        sub = [r for r in found if r["truth_size"] == s]
        if sub:
            ok = sum(1 for r in sub if r["det_size"] == s)
            say(f"  size {s:.0f} mm classified right: {ok}/{len(sub)} ({100.0 * ok / len(sub):.0f}%)")
    if found:
        ae = np.array([r["angle_err"] for r in found])
        say(f"  angle error (modulo 90): mean abs {np.abs(ae).mean():.2f} deg, "
            f"max abs {np.abs(ae).max():.2f} deg, signed mean {ae.mean():+.2f} deg")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
        ta = [r["truth_angle"] for r in found]
        da = [r["det_angle"] for r in found]
        axes[0].scatter(ta, da, s=22)
        axes[0].plot([-45, 45], [-45, 45], "r--", label="perfect")
        axes[0].set_xlabel("True angle (deg)")
        axes[0].set_ylabel("Detected angle (deg)")
        axes[0].set_title("Orientation (modulo 90)")
        axes[0].legend()
        sides = {38.0: [], 25.0: []}
        for r in found:
            sides[r["truth_size"]].append(r["det_size"])
        labels, vals = [], []
        for s in (25.0, 38.0):
            n = len(sides[s])
            ok = sum(1 for v in sides[s] if v == s)
            labels.append(f"{s:.0f} mm\n(n={n})")
            vals.append(100.0 * ok / n if n else 0.0)
        axes[1].bar(labels, vals, color="tab:green")
        axes[1].set_ylim(0, 105)
        axes[1].set_ylabel("classified right (%)")
        axes[1].set_title("Size classification")
        fig.tight_layout()
        fig.savefig("size_angle_check.png", dpi=200)
        plt.close(fig)


def detection_section(rows):
    say("DETECTION RATE")
    n = len(rows)
    found = sum(1 for r in rows if r["found"])
    frames = sum(r["frames"] for r in rows)
    ff = sum(r["frames_found"] for r in rows)
    say(f"  blocks present: {n}, found: {found} ({100.0 * found / n:.1f}%)")
    say(f"  frame level rate: {100.0 * ff / frames:.1f}% of all frames had the block")
    extra = np.mean([r["extra_dets_per_frame"] for r in rows])
    say(f"  false detections: {extra:.2f} per frame that matched no placed block")
    missed = [r for r in rows if not r["found"]]
    if missed:
        say("  missed blocks (where, which):")
        for r in missed:
            say(f"    ({r['truth_x']:.0f}, {r['truth_y']:.0f}) {r['truth_color']} "
                f"{r['truth_size']:.0f} mm, lighting '{r['lighting']}'")
    say("  rate by board region (x rows from the base side, y columns):")
    xe, ye = [100, 200, 300, 400.01], [-300.01, -100, 100, 300.01]
    for a, b in zip(xe[:-1], xe[1:]):
        cells = []
        for c, d in zip(ye[:-1], ye[1:]):
            sub = [r for r in rows if a <= r["truth_x"] < b and c <= r["truth_y"] < d]
            cells.append("  n/a  " if not sub else
                         f"{100.0 * sum(r['found'] for r in sub) / len(sub):4.0f}% ({len(sub)})")
        say(f"    x {a:3.0f}-{min(b, 400):3.0f}: " + " | ".join(cells))
    say("    (columns: y -300..-100, -100..100, 100..300)")

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    for r in rows:
        u, v = to_workspace_px(r["truth_x"], r["truth_y"])
        if r["found"]:
            ax.plot(u, v, "o", color="tab:green", markersize=6)
        else:
            ax.plot(u, v, "x", color="red", markersize=10, markeredgewidth=2)
    ax.plot([], [], "o", color="tab:green", label="found")
    ax.plot([], [], "x", color="red", label="missed")
    ax.legend(loc="lower right")
    draw_board(ax)
    ax.set_title("Detection map: where blocks were found and missed")
    fig.savefig("detection_map.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    rows = load(sys.argv[1])
    if not rows:
        print("The CSV has no rows.")
        return
    lights = sorted(set(r["lighting"] for r in rows))
    say(f"DATA: {len(rows)} blocks in {len(set((r['session'], r['trial']) for r in rows))} trials, "
        f"lighting: {', '.join(lights)}")
    say()
    position_section(rows)
    say()
    color_section(rows)
    say()
    size_angle_section(rows)
    say()
    detection_section(rows)
    with open("detector_summary.txt", "w") as fh:
        fh.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()