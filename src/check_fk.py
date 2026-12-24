"""
Task 2.2 - Check PoX FK against the vendor.

Run against the REAL arm (not --sim).

This script:
    1. Randomly samples joint configurations within JOINT_LIMITS.
    2. Gets the vendor FK from the xArm SDK.
    3. Gets our FK using FK_pox().
    4. Compares position.
    5. Compares orientation using rotation matrices.
    6. Prints mean / median / max / p95 errors.
    7. Saves a position-error histogram.
    8. Saves position-error vs joint-angle plots.

Usage:

    python src/check_fk.py --ip <arm_ip>

Optional:

    python src/check_fk.py --ip <arm_ip> --n 500
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt

from kinematics import (
    FK_dh,
    FK_pox,
    DH_STD,
    M,
    S_list,
    get_pose_from_T,
    JOINT_LIMITS,
)

try:
    from xarm.wrapper import XArmAPI
except ImportError:
    XArmAPI = None


N_SAMPLES = 300


# ================================================================
# RPY -> Rotation matrix
# ================================================================

def rpy_to_R(roll, pitch, yaw):
    """
    Convert roll/pitch/yaw to a rotation matrix.

    Convention:
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    """

    cx, sx = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(yaw), np.sin(yaw)

    Rx = np.array([
        [1, 0, 0],
        [0, cx, -sx],
        [0, sx, cx]
    ])

    Ry = np.array([
        [cy, 0, sy],
        [0, 1, 0],
        [-sy, 0, cy]
    ])

    Rz = np.array([
        [cz, -sz, 0],
        [sz, cz, 0],
        [0, 0, 1]
    ])

    return Rz @ Ry @ Rx


# ================================================================
# Orientation error
# ================================================================

def orientation_error_deg(rpy_mine, rpy_sdk):
    """
    Compute the shortest rotation angle between two orientations.

    Returns error in degrees.
    """

    R_mine = rpy_to_R(*rpy_mine)
    R_sdk = rpy_to_R(*rpy_sdk)

    R_err = R_mine.T @ R_sdk

    value = (np.trace(R_err) - 1.0) / 2.0

    # Protect against floating point values slightly outside [-1, 1]
    value = np.clip(value, -1.0, 1.0)

    angle_rad = np.arccos(value)

    return np.degrees(angle_rad)


# ================================================================
# One PoX FK sweep
# ================================================================

def run_sweep(arm, n_samples=500, seed=0):
    """
    Randomly sample the complete joint space.

    For each q:

        1. Ask vendor FK.
        2. Run our FK_pox.
        3. Compare position.
        4. Compare orientation.

    Returns:
        q_used
        position_errors
        orientation_errors
        number_skipped
    """

    rng = np.random.default_rng(seed)

    q_used = []
    pos_errors = []
    ori_errors = []

    n_skipped = 0

    for i in range(n_samples):

        # --------------------------------------------------------
        # Random joint vector within all six joint limits
        # --------------------------------------------------------

        q = rng.uniform(
            JOINT_LIMITS[:, 0],
            JOINT_LIMITS[:, 1]
        )

        # --------------------------------------------------------
        # Vendor FK
        # --------------------------------------------------------

        code, pose_sdk = arm.get_forward_kinematics(
            list(q),
            input_is_radian=True,
            return_is_radian=True
        )

        if code != 0:
            n_skipped += 1
            continue

        pose_sdk = np.asarray(pose_sdk, dtype=float)

        # --------------------------------------------------------
        # Our PoX FK
        # --------------------------------------------------------

        T_mine = FK_pox(
            q,
            M,
            S_list
        )

        pose_mine = np.asarray(
            get_pose_from_T(T_mine),
            dtype=float
        )

        # --------------------------------------------------------
        # Position error
        # --------------------------------------------------------

        xyz_mine = pose_mine[:3]
        xyz_sdk = pose_sdk[:3]

        pos_err = np.linalg.norm(
            xyz_mine - xyz_sdk
        )

        # --------------------------------------------------------
        # Orientation error
        # --------------------------------------------------------

        ori_err = orientation_error_deg(
            pose_mine[3:6],
            pose_sdk[3:6]
        )

        # --------------------------------------------------------
        # Store results
        # --------------------------------------------------------

        q_used.append(q)
        pos_errors.append(pos_err)
        ori_errors.append(ori_err)

        # --------------------------------------------------------
        # Progress indicator
        # --------------------------------------------------------

        if (i + 1) % 50 == 0:
            print(
                f"  completed {i + 1}/{n_samples}"
            )

    return (
        np.asarray(q_used),
        np.asarray(pos_errors),
        np.asarray(ori_errors),
        n_skipped,
    )


# ================================================================
# DH vs PoX comparison
# ================================================================

def compare_dh_pox(n_samples=500, seed=42):
    """Compare DH FK and PoX FK using the same random joint-space sampling."""

    rng = np.random.default_rng(seed)

    position_errors = []
    orientation_errors = []

    for _ in range(n_samples):
        q = rng.uniform(
            JOINT_LIMITS[:, 0],
            JOINT_LIMITS[:, 1]
        )

        T_dh = FK_dh(DH_STD, q, 6)
        T_pox = FK_pox(q, M, S_list)

        # Position error [mm]
        p_dh = T_dh[:3, 3]
        p_pox = T_pox[:3, 3]
        position_errors.append(np.linalg.norm(p_dh - p_pox))

        # Orientation error [deg]
        R_dh = T_dh[:3, :3]
        R_pox = T_pox[:3, :3]
        R_err = R_dh.T @ R_pox

        value = (np.trace(R_err) - 1.0) / 2.0
        value = np.clip(value, -1.0, 1.0)
        orientation_errors.append(np.degrees(np.arccos(value)))

    return (
        np.asarray(position_errors),
        np.asarray(orientation_errors),
    )


# ================================================================
# Statistics
# ================================================================

def print_stats(position_errors, orientation_errors):

    print("\nPosition error:")

    print(
        f"  mean   = {np.mean(position_errors):.9f} mm"
    )

    print(
        f"  median = {np.median(position_errors):.9f} mm"
    )

    print(
        f"  max    = {np.max(position_errors):.9f} mm"
    )

    print(
        f"  p95    = {np.percentile(position_errors, 95):.9f} mm"
    )

    print("\nOrientation error:")

    print(
        f"  mean   = {np.mean(orientation_errors):.9f} deg"
    )

    print(
        f"  median = {np.median(orientation_errors):.9f} deg"
    )

    print(
        f"  max    = {np.max(orientation_errors):.9f} deg"
    )

    print(
        f"  p95    = {np.percentile(orientation_errors, 95):.9f} deg"
    )


# ================================================================
# Plots
# ================================================================

def make_plots(q_all, pos_errors, prefix):

    # ------------------------------------------------------------
    # Position-error histogram
    # ------------------------------------------------------------

    plt.figure()

    plt.hist(
        pos_errors,
        bins=50
    )

    plt.xlabel("Position error (mm)")
    plt.ylabel("Count")
    plt.title("PoX FK Position Error Histogram")

    plt.tight_layout()

    plt.savefig(
        f"{prefix}_pos_error_hist.png",
        dpi=200
    )

    plt.close()

    # ------------------------------------------------------------
    # Error vs each joint
    # ------------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8)
    )

    for j in range(6):

        ax = axes[j // 3, j % 3]

        ax.scatter(
            np.degrees(q_all[:, j]),
            pos_errors,
            s=8,
            alpha=0.6
        )

        ax.set_xlabel(
            f"Joint {j + 1} (deg)"
        )

        ax.set_ylabel(
            "Position error (mm)"
        )

        ax.set_title(
            f"Position error vs Joint {j + 1}"
        )

        ax.grid(True)

    fig.suptitle(
        "PoX FK Position Error vs Joint Angles"
    )

    plt.tight_layout()

    plt.savefig(
        f"{prefix}_pos_error_vs_joints.png",
        dpi=200
    )

    plt.close()


# ================================================================
# Main
# ================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ip",
        required=True,
        help="IP address of the Lite 6"
    )

    parser.add_argument(
        "--n",
        type=int,
        default=N_SAMPLES,
        help="Number of random samples"
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Check SDK
    # ------------------------------------------------------------

    if XArmAPI is None:
        raise RuntimeError(
            "xarm SDK not importable. "
            "Run this inside the ArmLab environment."
        )

    # ------------------------------------------------------------
    # Print PoX parameters
    # ------------------------------------------------------------

    print("=" * 70)
    print("PoX FK VENDOR COMPARISON")
    print("=" * 70)

    print("\nM matrix:")
    print(M)

    print("\nS_list:")
    print(S_list)

    print("\nJoint limits (degrees):")
    print(np.degrees(JOINT_LIMITS))

    # ------------------------------------------------------------
    # Connect to real arm
    # ------------------------------------------------------------

    print("\nConnecting to arm at", args.ip, "...")

    arm = XArmAPI(
        args.ip,
        is_radian=True
    )

    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)

    print("Connected.")

    # ------------------------------------------------------------
    # Run PoX sweep
    # ------------------------------------------------------------

    print("\n")
    print("=" * 70)
    print(
        f"SWEEP: FK_pox(q, M, S_list) "
        f"[{args.n} samples]"
    )
    print("=" * 70)

    q_all, pos_errors, ori_errors, skipped = run_sweep(
        arm,
        n_samples=args.n,
        seed=42
    )

    # ------------------------------------------------------------
    # Results
    # ------------------------------------------------------------

    print(
        f"\nSkipped: {skipped}/{args.n}"
    )

    print(
        f"Valid samples: {len(pos_errors)}"
    )

    if len(pos_errors) == 0:
        arm.disconnect()
        raise RuntimeError(
            "No valid FK samples were returned by the vendor."
        )

    print_stats(
        pos_errors,
        ori_errors
    )

    # ------------------------------------------------------------
    # DH vs PoX statistics
    # ------------------------------------------------------------

    dh_pox_pos_errors, dh_pox_ori_errors = compare_dh_pox(
        n_samples=args.n,
        seed=42
    )

    print("\n")
    print("=" * 70)
    print("DH vs PoX COMPARISON")
    print("=" * 70)

    print_stats(
        dh_pox_pos_errors,
        dh_pox_ori_errors
    )

    # ------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------

    make_plots(
        q_all,
        pos_errors,
        "pox"
    )

    print("\nPlots saved as:")
    print("  pox_pos_error_hist.png")
    print("  pox_pos_error_vs_joints.png")

    # ------------------------------------------------------------
    # Disconnect
    # ------------------------------------------------------------

    arm.disconnect()

    print("\nDisconnected.")


# ================================================================
# Entry point
# ================================================================

if __name__ == "__main__":
    main()