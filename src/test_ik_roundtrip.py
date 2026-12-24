import numpy as np

from kinematics import (
    DH_STD,
    JOINT_LIMITS,
    Q_DEFAULT,
    FK_dh,
    get_pose_from_T,
    IK_geometric,
    IK_numerical,
    rotation_matrix_from_rpy,
    rotation_vector_from_matrix,
)


# ============================================================
# SETTINGS
# ============================================================

N = 500

np.random.seed(0)

random_qs = np.random.uniform(
    JOINT_LIMITS[:, 0],
    JOINT_LIMITS[:, 1],
    size=(N, 6)
)


# ============================================================
# POSE ERROR
# ============================================================

def pose_error(pose1, pose2):

    pose1 = np.asarray(pose1).ravel()
    pose2 = np.asarray(pose2).ravel()

    # Position error in mm
    position_error = np.linalg.norm(
        pose1[:3] - pose2[:3]
    )

    # Orientation error in radians
    R1 = rotation_matrix_from_rpy(
        pose1[3],
        pose1[4],
        pose1[5]
    )

    R2 = rotation_matrix_from_rpy(
        pose2[3],
        pose2[4],
        pose2[5]
    )

    R_error = R1 @ R2.T

    rotation_vector = rotation_vector_from_matrix(
        R_error
    )

    orientation_error = np.linalg.norm(
        rotation_vector
    )

    return position_error, orientation_error


# ============================================================
# GEOMETRIC IK
# ============================================================

geo_position_errors = []
geo_orientation_errors = []
geo_failures = 0


for q in random_qs:

    T = FK_dh(
        DH_STD,
        q,
        6
    )

    target_pose = get_pose_from_T(T)

    q_ik = IK_geometric(
        DH_STD,
        target_pose
    )

    if q_ik is None:

        geo_failures += 1
        continue

    T_return = FK_dh(
        DH_STD,
        q_ik,
        6
    )

    returned_pose = get_pose_from_T(
        T_return
    )

    pos_error, rot_error = pose_error(
        target_pose,
        returned_pose
    )

    geo_position_errors.append(
        pos_error
    )

    geo_orientation_errors.append(
        np.degrees(rot_error)
    )


# ============================================================
# NUMERICAL IK
# ============================================================

num_position_errors = []
num_orientation_errors = []
num_failures = 0


for q in random_qs:

    T = FK_dh(
        DH_STD,
        q,
        6
    )

    target_pose = get_pose_from_T(T)

    q_ik = IK_numerical(
        DH_STD,
        target_pose,
        q0=Q_DEFAULT,
        joint_limits=JOINT_LIMITS,
        w_rot=200.0
    )

    if q_ik is None:

        num_failures += 1
        continue

    T_return = FK_dh(
        DH_STD,
        q_ik,
        6
    )

    returned_pose = get_pose_from_T(
        T_return
    )

    pos_error, rot_error = pose_error(
        target_pose,
        returned_pose
    )

    num_position_errors.append(
        pos_error
    )

    num_orientation_errors.append(
        np.degrees(rot_error)
    )


# ============================================================
# RESULTS
# ============================================================

print("=" * 60)
print("TASK 3.3 PART A - IK ROUND-TRIP TEST")
print("=" * 60)

print(
    f"Random configurations tested: {N}"
)

print()


# ------------------------------------------------------------
# Geometric
# ------------------------------------------------------------

print("GEOMETRIC IK")
print("-" * 60)

print(
    f"Successful: "
    f"{N - geo_failures} / {N}"
)

print(
    f"Failures:   "
    f"{geo_failures}"
)

if geo_position_errors:

    print(
        f"Mean position error:       "
        f"{np.mean(geo_position_errors):.6f} mm"
    )

    print(
        f"Maximum position error:    "
        f"{np.max(geo_position_errors):.6f} mm"
    )

    print(
        f"Mean orientation error:    "
        f"{np.mean(geo_orientation_errors):.6f} deg"
    )

    print(
        f"Maximum orientation error: "
        f"{np.max(geo_orientation_errors):.6f} deg"
    )

print()


# ------------------------------------------------------------
# Numerical
# ------------------------------------------------------------

print("NUMERICAL IK")
print("-" * 60)

print(
    f"Successful: "
    f"{N - num_failures} / {N}"
)

print(
    f"Failures:   "
    f"{num_failures}"
)

if num_position_errors:

    print(
        f"Mean position error:       "
        f"{np.mean(num_position_errors):.6f} mm"
    )

    print(
        f"Maximum position error:    "
        f"{np.max(num_position_errors):.6f} mm"
    )

    print(
        f"Mean orientation error:    "
        f"{np.mean(num_orientation_errors):.6f} deg"
    )

    print(
        f"Maximum orientation error: "
        f"{np.max(num_orientation_errors):.6f} deg"
    )

print()
print("=" * 60)