"""
Kinematics for the UFactory Lite 6.

TODO: Implement all functions marked with TODO below.
      For FK, implement either the DH method or the PoX method (your choice).
      For IK, implement IK_geometric.
"""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares


# ======================================================================
# FK - DH Method
# ======================================================================

# Standard DH parameters for the UFactory Lite 6: https://docs.supportarticle.ufactory.cc/support_articles/developer/kinematic-and-dynamic-parameters/lite6.html
# One row per joint: [theta_offset (rad), d (mm), alpha (rad), a (mm)]
DH_STD = np.array([
    [0.0, 243.3, -90, 0.0], # TODO: student lab
    [-90, 0.0, 180, 200],
    [-90, 0.0, 90, 87],
    [0.0, 227.6, 90, 0.0],
    [0.0, 0.0, -90, 0.0],
    [0.0, 61.5, 0.0, 0.0],
], dtype=float)
DH_STD[:, 0] = np.radians(DH_STD[:, 0])
DH_STD[:, 2] = np.radians(DH_STD[:, 2])

# Lite 6 joint travel limits, matching the MuJoCo model
# (robot_assets/UfactoryLite6/xml/lite6.xml). Joint 3 is asymmetric.
JOINT_LIMITS_DEG = np.array([
    [-360.0, 360.0],   # Joint 1
    [-150.0, 150.0],   # Joint 2
    [  -3.5, 300.0],   # Joint 3
    [-360.0, 360.0],   # Joint 4
    [-124.0, 124.0],   # Joint 5
    [-360.0, 360.0],   # Joint 6
], dtype=float)
JOINT_LIMITS = np.radians(JOINT_LIMITS_DEG)   # (6, 2) in radians

# The arm's default (home) configuration, matching the UFactory Studio default.
# This is both the pose Initial Pose drives to and the seed IK_numerical starts from.
Q_DEFAULT_DEG = np.array([0.0, 9.9, 31.8, 0.0, 21.9, 0.0], dtype=float)
Q_DEFAULT = np.radians(Q_DEFAULT_DEG)         # (6,) in radians


def get_transform_from_dh(theta_offset, d, alpha, a, joint_angle):
    """
    Build the 4x4 transform for one DH row.

    DH row format (from arm.dh_params):
        theta_offset (rad), d (mm), alpha (rad), a (mm)
    joint_angle: current joint angle in radians.
    """
    theta = joint_angle + theta_offset
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def FK_dh(dh_params, joint_angles_rad, num_joints):
    """
    Forward kinematics via DH convention.

    Calls get_transform_from_dh for each joint and chains the results.

    dh_params:        DH table, flat list (SDK arm.dh_params has 7 rows, 4 values) or a (n, 4) array.
                      Each row: [theta_offset (rad), d (mm), alpha (rad), a (mm)]
    joint_angles_rad: joint angles in radians, length num_joints.
    num_joints:       number of joints to chain (pass 6 for end-effector).

    Returns 4x4 homogeneous transform (base -> end-effector).
    """
    dh = np.asarray(dh_params, dtype=float).reshape(-1, 4)[:num_joints]
    q = np.asarray(joint_angles_rad, dtype=float).ravel()[:num_joints]
    T = np.eye(4)
    for (theta_offset, d, alpha, a), angle in zip(dh, q):
        T = T @ get_transform_from_dh(theta_offset, d, alpha, a, angle)
    return T


# ======================================================================
# FK - PoX Method
# ======================================================================

# M and S_list are robot constants for the PoX method:
#   M:      4x4 end-effector transform at the zero (home) configuration.
#   S_list: 6x6 - one space-frame screw axis per row: [w1, w2, w3, v1, v2, v3]
# Units are mm, like FK_dh.

M = np.array([
    [1.0,  0.0,  0.0,   87.0],
    [0.0, -1.0,  0.0,    0.0],
    [0.0,  0.0, -1.0,  154.2],
    [0.0,  0.0,  0.0,    1.0],
], dtype=float)

S_list = np.array([
    [0.0,  0.0,  1.0,    0.0,    0.0,  0.0],
    [0.0,  1.0,  0.0, -243.3,    0.0,  0.0],
    [0.0, -1.0,  0.0,  443.3,    0.0,  0.0],
    [0.0,  0.0, -1.0,   0.0,   87.0,  0.0],
    [0.0,  1.0,  0.0, -215.7,    0.0, 87.0],
    [0.0,  0.0, -1.0,   0.0,   87.0,  0.0],
], dtype=float)


def to_s_matrix(w, v):
    """
    Build the 4x4 [S] skew-symmetric matrix for a screw axis.
    w: (3,) angular velocity component
    v: (3,) linear velocity component
    """
    w = np.asarray(w, dtype=float).reshape(3)
    v = np.asarray(v, dtype=float).reshape(3)

    wx, wy, wz = w
    vx, vy, vz = v

    return np.array([
        [0.0, -wz,  wy, vx],
        [wz,  0.0, -wx, vy],
        [-wy, wx,  0.0, vz],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)


def FK_pox(joint_angles_rad, m_mat, s_lst):
    """
    Forward kinematics via product of exponentials.

    Calls to_s_matrix for each joint and chains e^([S]*theta).

    joint_angles_rad: joint angles in radians (raw angles, offsets live in M).
    m_mat:            4x4 home configuration matrix M.
    s_lst:            (6, 6) screw axes, one per row: [w1, w2, w3, v1, v2, v3].

    Returns 4x4 homogeneous transform (base -> end-effector).
    """
    q = np.asarray(joint_angles_rad, dtype=float).ravel()
    S = np.asarray(s_lst, dtype=float)

    T = np.eye(4)

    for i in range(6):
        w = S[i, :3]
        v = S[i, 3:]

        S_matrix = to_s_matrix(w, v)

        T = T @ expm(S_matrix * q[i])

    T = T @ np.asarray(m_mat, dtype=float)

    return T


# ======================================================================
# FK - shared output helper
# ======================================================================

def get_pose_from_T(T):
    """
    Extract [x, y, z, phi, theta, psi] from a 4x4 homogeneous transform.
    x, y, z  in mm.  phi, theta, psi  in radians.

    Orientation is roll-pitch-yaw about fixed X, Y, Z axes (matches the
    xArm SDK convention and the GUI's Roll/Pitch/Yaw readout).

    Used by both FK_dh and FK_pox to produce the pose vector for the GUI.
    """
    x, y, z = T[0, 3], T[1, 3], T[2, 3]

    r20 = np.clip(T[2, 0], -1.0, 1.0)
    pitch = np.arcsin(-r20)

    if np.abs(r20) < 0.9999:
        roll = np.arctan2(T[2, 1], T[2, 2])
        yaw  = np.arctan2(T[1, 0], T[0, 0])
    else:
        roll = np.arctan2(-T[1, 2], T[1, 1])
        yaw  = 0.0

    return [x, y, z, roll, pitch, yaw]


# Claude
def rotation_matrix_from_rpy(roll, pitch, yaw):
    """Build R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1, 0, 0],
                   [0, cr, -sr],
                   [0, sr, cr]], dtype=float)

    Ry = np.array([[cp, 0, sp],
                   [0, 1, 0],
                   [-sp, 0, cp]], dtype=float)

    Rz = np.array([[cy, -sy, 0],
                   [sy, cy, 0],
                   [0, 0, 1]], dtype=float)

    return Rz @ Ry @ Rx


# Claude
def rotation_vector_from_matrix(R):
    """Return axis * angle for a rotation matrix."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(c)

    if angle < 1e-9:
        return np.zeros(3)

    s = np.sin(angle)
    if abs(s) < 1e-8:
        axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        if np.linalg.norm(axis) < 1e-9:
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis /= np.linalg.norm(axis)
        return axis * angle

    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2.0 * s)

    return axis * angle


def pose_residual(dh_params, q, target_pose, w_rot):
    """
    Six-element residual:
      [position error in mm,
       orientation rotation-vector error * w_rot].
    """
    T = FK_dh(dh_params, q, 6)

    p_current = T[:3, 3]
    R_current = T[:3, :3]

    p_target = np.asarray(target_pose[:3], dtype=float)
    R_target = rotation_matrix_from_rpy(
        target_pose[3], target_pose[4], target_pose[5]
    )

    position_error = p_target - p_current

    R_error = R_target @ R_current.T
    rotation_error = rotation_vector_from_matrix(R_error)

    return np.concatenate([
        position_error,
        w_rot * rotation_error,
    ])

# ======================================================================
# IK - Geometric Method
# ======================================================================

def IK_geometric(dh_params, pose, q_ref=None):
    """
    Geometric inverse kinematics for the Lite 6.

    pose: [x, y, z, roll, pitch, yaw] in mm/radians.
    q_ref: optional 6 joint angles (radians). When given, the solution closest to q_ref
        is returned instead of the one closest to Q_DEFAULT. Use it to follow a path
        without the joints flipping between solutions.

    Returns:
        numpy array of 6 joint angles in radians
        or None if the pose is unreachable.
    """
    pose = np.asarray(pose, dtype=float).ravel()

    if pose.size != 6:
        raise ValueError("pose must contain [x, y, z, roll, pitch, yaw]")

    x, y, z, roll, pitch, yaw = pose

    cr = np.cos(roll)
    sr = np.sin(roll)

    cp = np.cos(pitch)
    sp = np.sin(pitch)

    cy = np.cos(yaw)
    sy = np.sin(yaw)

    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cr, -sr],
        [0.0, sr, cr],
    ])

    Ry = np.array([
        [cp, 0.0, sp],
        [0.0, 1.0, 0.0],
        [-sp, 0.0, cp],
    ])

    Rz = np.array([
        [cy, -sy, 0.0],
        [sy,  cy, 0.0],
        [0.0, 0.0, 1.0],
    ])

    R06 = Rz @ Ry @ Rx

    p06 = np.array([x, y, z])

    d6 = float(dh_params[5][1])

    p_wc = p06 - d6 * R06[:, 2]

    xw, yw, zw = p_wc

    rho = np.hypot(xw, yw)

    if rho < 1e-9:
        q1_base = Q_DEFAULT[0]
    else:
        q1_base = np.arctan2(yw, xw)

    q1_branches = [(q1_base, rho), (q1_base + np.pi, -rho)]

    L1 = float(dh_params[1][3])
    a3 = float(dh_params[2][3])
    d4 = float(dh_params[3][1])

    L2 = np.hypot(a3, d4)
    beta = np.arctan2(d4, a3)

    z_planar = zw - float(dh_params[0][1])

    r2 = rho**2 + z_planar**2

    c = (r2 - L1**2 - L2**2) / (2.0 * L1 * L2)

    if c < -1.0 - 1e-9 or c > 1.0 + 1e-9:
        return None

    c = np.clip(c, -1.0, 1.0)

    gamma = np.arccos(c)

    def planar_solutions(rho_s):
        q23_candidates = []

        for signed_gamma in [gamma, -gamma]:

            target_angle = np.arctan2(z_planar, rho_s)

            link1_angle = (
                target_angle
                - np.arctan2(
                    L2 * np.sin(signed_gamma),
                    L1 + L2 * np.cos(signed_gamma),
                )
            )

            q2 = np.pi / 2.0 - link1_angle

            q3 = signed_gamma + beta + np.pi / 2.0

            q23_candidates.append((q2, q3))
        return q23_candidates

    candidates = []

    for q1, rho_s in q1_branches:

        for q2, q3 in planar_solutions(rho_s):

            T03 = FK_dh(
                dh_params,
                np.array([q1, q2, q3, 0.0, 0.0, 0.0]),
                3,
            )

            R03 = T03[:3, :3]

            R36 = R03.T @ R06

            c5 = np.clip(R36[2, 2], -1.0, 1.0)
            q5_abs = np.arccos(c5)

            q5_candidates = [q5_abs]

            if q5_abs > 1e-8:
                q5_candidates.append(-q5_abs)

            for q5 in q5_candidates:

                s5 = np.sin(q5)

                if abs(s5) < 1e-8:
                    q4 = 0.0

                    q6 = np.arctan2(
                        -R36[0, 1],
                        R36[0, 0],
                    )

                else:
                    q4 = np.arctan2(
                        -R36[1, 2] / s5,
                        -R36[0, 2] / s5,
                    )

                    q6 = np.arctan2(
                        -R36[2, 1] / s5,
                        R36[2, 0] / s5,
                    )

                q_candidate = np.array([
                    q1,
                    q2,
                    q3,
                    q4,
                    q5,
                    q6,
                ])

                q_candidate = q_candidate.copy()

                for j in [0, 3, 5]:
                    q_candidate[j] = (
                        Q_DEFAULT[j]
                        + ((q_candidate[j] - Q_DEFAULT[j] + np.pi)
                           % (2.0 * np.pi))
                        - np.pi
                    )

                for j in [1, 2]:
                    for k in (0, -1, 1):
                        shifted = q_candidate[j] + 2.0 * np.pi * k
                        if (JOINT_LIMITS[j, 0] - 1e-9 <= shifted
                                <= JOINT_LIMITS[j, 1] + 1e-9):
                            q_candidate[j] = shifted
                            break

                if np.all(q_candidate >= JOINT_LIMITS[:, 0] - 1e-9) and \
                   np.all(q_candidate <= JOINT_LIMITS[:, 1] + 1e-9):

                    candidates.append(q_candidate)

    if not candidates:
        return None

    q_center = Q_DEFAULT if q_ref is None else np.asarray(q_ref, dtype=float)

    def wrapped_distance(q):
        dq = q - q_center

        for j in [0, 3, 5]:
            dq[j] = (
                (dq[j] + np.pi) % (2.0 * np.pi)
                - np.pi
            )

        return np.linalg.norm(dq)

    best = np.array(min(candidates, key=wrapped_distance), dtype=float)
    if q_ref is not None:
        for j in [0, 3, 5]:
            shifted = q_center[j] + ((best[j] - q_center[j] + np.pi) % (2.0 * np.pi)) - np.pi
            if JOINT_LIMITS[j, 0] - 1e-9 <= shifted <= JOINT_LIMITS[j, 1] + 1e-9:
                best[j] = shifted
    return best


# ======================================================================
# ======================================================================

# Claude
def _lm_solve(dh_params, pose, q_start, limits, w_rot,
              max_iterations=150, tolerance=1e-3):
    """
    One bounded Levenberg-Marquardt run from a single seed.
    Returns q on convergence, else None. Damping adapts: it grows when a
    step is rejected and shrinks when accepted, instead of giving up.
    """
    q = np.clip(q_start, limits[:, 0], limits[:, 1])
    lam = 1e-2
    fd_step = 1e-6

    r = pose_residual(dh_params, q, pose, w_rot)
    err = np.linalg.norm(r)

    for _ in range(max_iterations):
        if err < tolerance:
            return q

        J = np.zeros((6, 6))
        for j in range(6):
            qp, qm = q.copy(), q.copy()
            qp[j] += fd_step
            qm[j] -= fd_step
            J[:, j] = (
                pose_residual(dh_params, qp, pose, w_rot)
                - pose_residual(dh_params, qm, pose, w_rot)
            ) / (2.0 * fd_step)

        JTJ = J.T @ J
        g = J.T @ r

        accepted = False
        for _ in range(12):
            A = JTJ + lam * (np.diag(np.diag(JTJ)) + 1e-9 * np.eye(6))
            try:
                dq = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue

            q_new = np.clip(q + dq, limits[:, 0], limits[:, 1])
            r_new = pose_residual(dh_params, q_new, pose, w_rot)
            err_new = np.linalg.norm(r_new)

            if err_new < err:
                q, r, err = q_new, r_new, err_new
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                break
            lam *= 10.0

        if not accepted:
            return None

    return q if err < tolerance else None


def IK_numerical(dh_params, pose, q0=None, joint_limits=None, w_rot=200.0,
                 n_restarts=40, seed=0):
    """
    Numerical IK: bounded Levenberg-Marquardt with multi-start.

    Tries q0 first (default: Q_DEFAULT), then the geometric solution (if
    any) as a seed, then random seeds inside the joint limits. Returns the
    first converged solution, or None if every start fails.

    pose: [x, y, z, roll, pitch, yaw]  (mm, rad)
    """
    q_init = Q_DEFAULT.copy() if q0 is None else np.asarray(q0, float).ravel().copy()
    if q_init.size != 6:
        raise ValueError("q0 must contain 6 joint angles")

    limits = JOINT_LIMITS if joint_limits is None else np.asarray(joint_limits, float)
    if limits.shape != (6, 2):
        raise ValueError("joint_limits must have shape (6, 2)")

    pose = np.asarray(pose, dtype=float).ravel()
    if pose.size != 6:
        raise ValueError("pose must contain [x, y, z, roll, pitch, yaw]")

    q = _lm_solve(dh_params, pose, q_init, limits, w_rot)
    if q is not None:
        return q

    try:
        q_geo = IK_geometric(dh_params, pose)
    except Exception:
        q_geo = None
    if q_geo is not None:
        q = _lm_solve(dh_params, pose, np.asarray(q_geo, float), limits, w_rot)
        if q is not None:
            return q

    rng = np.random.default_rng(seed)
    for _ in range(n_restarts):
        q_seed = rng.uniform(limits[:, 0], limits[:, 1])
        q = _lm_solve(dh_params, pose, q_seed, limits, w_rot)
        if q is not None:
            return q

    return None


# ======================================================================
# Standalone test
# ======================================================================


if __name__ == "__main__":

    q = Q_DEFAULT

    T = FK_dh(DH_STD, q, 6)

    pose = get_pose_from_T(T)

    q_ik = IK_geometric(DH_STD, pose)

    print("\nQ_DEFAULT:")
    print(np.degrees(q))

    print("\nTarget pose:")
    print(pose)

    print("\nIK:")
    print(np.degrees(q_ik))

    print("\nFK(IK):")
    print(get_pose_from_T(FK_dh(DH_STD, q_ik, 6)))

    unreachable_pose = [600.0, 0.0, 0.0, np.pi, 0.0, 0.0]

    q_bad = IK_geometric(DH_STD, unreachable_pose)

    print("\nUnreachable test:")