import numpy as np

from kinematics import (
    DH_STD,
    JOINT_LIMITS,
    FK_dh,
    get_pose_from_T,
    rotation_matrix_from_rpy,
    rotation_vector_from_matrix,
)
from lite6arm import Lite6Arm

N = 500
TOLERANCE_MM = 10.0

np.random.seed(0)  # same sweep as test_ik_roundtrip.py
random_qs = np.random.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1], size=(N, 6))


def pose_error(pose1, pose2):
    pose1 = np.asarray(pose1).ravel()
    pose2 = np.asarray(pose2).ravel()
    position_error = np.linalg.norm(pose1[:3] - pose2[:3])
    R1 = rotation_matrix_from_rpy(*pose1[3:])
    R2 = rotation_matrix_from_rpy(*pose2[3:])
    orientation_error = np.linalg.norm(rotation_vector_from_matrix(R1 @ R2.T))
    return position_error, orientation_error


def vendor_ik(arm, pose):
    """Return joint angles (rad) from the SDK, or None on failure."""
    try:
        result = arm.xarm.get_inverse_kinematics(
            list(pose), input_is_radian=True, return_is_radian=True
        )
    except Exception:
        return None
    if result is None or result[0] != 0 or result[1] is None:
        return None
    q = np.asarray(result[1], dtype=float).ravel()[:6]
    return q if q.size == 6 else None


arm = Lite6Arm()
if not arm.connected:
    raise SystemExit("Arm not connected - this test needs the real arm (arm never moves).")

pos_errors, rot_errors, failures = [], [], 0

for q in random_qs:
    target_pose = get_pose_from_T(FK_dh(DH_STD, q, 6))

    q_vendor = vendor_ik(arm, target_pose)
    if q_vendor is None:
        failures += 1
        continue

    returned_pose = get_pose_from_T(FK_dh(DH_STD, q_vendor, 6))  # OUR FK
    p, r = pose_error(target_pose, returned_pose)
    pos_errors.append(p)
    rot_errors.append(np.degrees(r))

print("=" * 60)
print("TASK 3.3 PART B - VENDOR IK vs OUR FK")
print("=" * 60)
print(f"Random configurations tested: {N}")
print(f"Successful: {N - failures} / {N}")
print(f"Failures:   {failures}")

if pos_errors:
    print(f"Mean position error:       {np.mean(pos_errors):.4f} mm")
    print(f"Maximum position error:    {np.max(pos_errors):.4f} mm")
    print(f"Mean orientation error:    {np.mean(rot_errors):.4f} deg")
    print(f"Maximum orientation error: {np.max(rot_errors):.4f} deg")
    within = int(np.sum(np.array(pos_errors) <= TOLERANCE_MM))
    print(f"Within {TOLERANCE_MM:.0f} mm: {within} / {len(pos_errors)}")
    print("PASS" if np.max(pos_errors) <= TOLERANCE_MM else "CHECK: some poses exceed 10 mm")
print("=" * 60)