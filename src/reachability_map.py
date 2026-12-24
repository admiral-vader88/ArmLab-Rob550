"""
Reachability map
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

from kinematics import (DH_STD, IK_geometric, FK_dh, get_pose_from_T,
                        rotation_matrix_from_rpy, rotation_vector_from_matrix)

# ---------------- Settings ----------------
GRASP_OFFSET_MM = 85.0          # flange is 85 mm above the grasp point
X_RANGE = (100, 400)            # board in world frame (tag centers)
Y_RANGE = (-300, 300)
STEP = 10
POS_TOL_MM = 0.5                # round trip tolerance
ROT_TOL_RAD = 1e-3


def flange_pose(x, y, block_size_mm, yaw):
    """Top-down grasp: tool z axis points to the table (roll = pi)."""
    z_block_center = block_size_mm / 2.0
    z_flange = z_block_center + GRASP_OFFSET_MM
    return [x, y, z_flange, np.pi, 0.0, yaw]


def roundtrip_ok(q, pose):
    """True if FK(q) really gives the requested pose."""
    T = FK_dh(DH_STD, q, 6)
    pos_err = np.linalg.norm(T[:3, 3] - np.array(pose[:3]))
    R_t = rotation_matrix_from_rpy(*pose[3:])
    rot_err = np.linalg.norm(rotation_vector_from_matrix(R_t @ T[:3, :3].T))
    return pos_err < POS_TOL_MM and rot_err < ROT_TOL_RAD


def build_map(block_size_mm, yaw):
    xs = np.arange(X_RANGE[0], X_RANGE[1] + 1e-6, STEP)
    ys = np.arange(Y_RANGE[0], Y_RANGE[1] + 1e-6, STEP)
    ok = np.zeros((len(xs), len(ys)), dtype=bool)
    bad_roundtrip = 0
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            pose = flange_pose(x, y, block_size_mm, yaw)
            q = IK_geometric(DH_STD, pose)
            if q is None:
                continue
            if roundtrip_ok(q, pose):
                ok[i, j] = True
            else:
                bad_roundtrip += 1
    return xs, ys, ok, bad_roundtrip


def draw(ax, xs, ys, ok, title):
    # Plot like the camera Workspace view: +Y on the left, +X going up,
    # so the robot base is at the bottom.
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ax.scatter(Y[ok], X[ok], s=14, c="tab:green", marker="s", label="reachable")
    ax.scatter(Y[~ok], X[~ok], s=14, c="tab:red", marker="s", alpha=0.55,
               label="unreachable")

    # Board outline
    ax.add_patch(Rectangle((Y_RANGE[0], X_RANGE[0]),
                           Y_RANGE[1] - Y_RANGE[0], X_RANGE[1] - X_RANGE[0],
                           fill=False, edgecolor="black", linewidth=2))
    # Robot base
    ax.plot(0, 0, "k^", markersize=11, label="arm base")
    # 440 mm reference circle (the doc says this sets the outer edge)
    ax.add_patch(Circle((0, 0), 440, fill=False, linestyle="--",
                        edgecolor="gray", linewidth=1))
    ax.set_xlim(Y_RANGE[1] + 40, Y_RANGE[0] - 40)   # inverted: +Y on the left
    ax.set_ylim(-40, X_RANGE[1] + 60)
    ax.set_aspect("equal")
    ax.set_xlabel("World Y (mm)")
    ax.set_ylabel("World X (mm)")
    pct = 100.0 * ok.sum() / ok.size
    ax.set_title(f"{title}\n{ok.sum()} of {ok.size} points reachable ({pct:.0f}%)")


def main():
    cases = [
        ("38 mm block, gripper aligned (yaw 0 deg)", 38.0, 0.0),
        ("38 mm block, gripper turned (yaw 90 deg)", 38.0, np.pi / 2),
    ]
    results = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for ax, (title, size, yaw) in zip(axes, cases):
        xs, ys, ok, bad = build_map(size, yaw)
        results.append(ok)
        print(f"{title}: reachable {ok.sum()}/{ok.size}, "
              f"IK answers that failed the FK round trip: {bad}")
        draw(ax, xs, ys, ok, title)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Top-down grasp reachability on the board (grid 10 mm)")
    fig.tight_layout()
    fig.savefig("reachability_map_38mm.png", dpi=160)

    both = results[0] & results[1]
    either = results[0] | results[1]
    print(f"Reachable with BOTH yaws: {both.sum()}, with EITHER yaw: {either.sum()}")

    # 25 mm block: only the flange height changes (by 6.5 mm)
    xs, ys, ok25, bad25 = build_map(25.0, 0.0)
    diff = int((ok25 != results[0]).sum())
    print(f"25 mm block, yaw 0: reachable {ok25.sum()}/{ok25.size}, "
          f"points that differ from the 38 mm map: {diff}")
    fig2, ax2 = plt.subplots(figsize=(7, 8))
    draw(ax2, xs, ys, ok25, "25 mm block, gripper aligned (yaw 0 deg)")
    ax2.legend(loc="lower left", fontsize=8)
    fig2.tight_layout()
    fig2.savefig("reachability_map_25mm.png", dpi=160)

    np.save("reach_yaw0.npy", results[0])
    np.save("reach_yaw90.npy", results[1])


if __name__ == "__main__":
    main()
