"""
State machine for the arm lab runtime shell.
"""
import time

import numpy as np

from kinematics import DH_STD, IK_geometric, Q_DEFAULT

from PyQt5.QtCore import QThread, pyqtSignal

# Claude
WAYPOINT_TOLERANCE_RAD = 0.05
WAYPOINT_TIMEOUT_S = 5.0

PP_FLANGE_ABOVE_TCP_MM = 85.0
PP_FINGER_BELOW_FLANGE_MM = 100.0
PP_TRAVEL_MARGIN_MM = 40.0
PP_MIN_LIFT_MM = 60.0
PP_MIN_TCP_Z_MM = 32.0
PP_Z_OFFSET_MM = 0.0
PP_DEFAULT_BLOCK_MM = 38.0
PP_SNAP_FRACTION = 0.75
PP_TABLE_SNAP_MM = 15.0
PP_VERTICAL_PICK_LEVELS = (1, 2, 3, 4)
PP_VERT_STEP_MM = 20.0
PP_PREGRASP_ABOVE_MM = 70.0
PP_PLACE_GAP_MM = 20.0
PP_MOVE_TIMEOUT_S = 10.0
PP_STACK_HEIGHT_MM = 114.0
PP_SAFE_CLEARANCE_MM = 50.0
PP_CARRY_BELOW_FLANGE_MM = 104.0

SORT_LEVEL = 2
SORT_DRY_RUN = False
SORT_LARGE_ZONE_XY = (250.0, -220.0)
SORT_SMALL_ZONE_XY = (250.0, -100.0)
SORT_LEVEL1_SPACING_MM = 70.0
SORT_LEVEL1_STACK_XY = (5.0, -253.0)
SORT_LEVEL1_HOME_DEG = (180.0, 9.9, 31.8, 0.0, 21.9, 0.0)
SORT_LEVEL2_SMALL_STACK_XY = (-3.0, 342.0)
SORT_ZONE_CLEAR_MM = 60.0
SORT_TIME_LIMIT_S = 180.0
SORT_RAINBOW = ("red", "orange", "yellow", "green", "blue", "violet")
SORT_SMALL_USE_DETECTED_YAW = True
SORT_SCAN_FRAMES = 5
SORT_SCAN_TIMEOUT_S = 6.0
SORT_SCAN_KEEP_FRACTION = 0.6
SORT_CLUSTER_MM = 15.0
SORT_SETTLE_S = 0.4
SORT_UNSTACK_XY = {"large": (-1.0, -346.0), "small": (-2.0, 191.0)}
SORT_UNSTACK_FREE_MM = 45.0
SORT_UNSTACK_GRASP_UP_MM = 0.0
SORT_PLACE_GAP_MM = 17.0
SORT_MAX_UNSTACK_ROUNDS = 2

SKY_TOWER_XY = (250.0, -50.0)
SKY_TIME_LIMIT_S = 600.0
SKY_TOWER_CLEAR_MM = 60.0
SKY_POLL_S = 2.0
SKY_MAX_BLOCKS = 15

SKY_SIDE_FROM_TOWER_N = 10
SKY_SIDE_YAW_DEG = 0.0
SKY_SIDE_LIFT_MM = 60.0
SKY_SIDE_PLACE_GAP_MM = 5.0
SKY_PLACE_GAP_MM = 15.0
SKY_SIDE_PRE_MM = 60.0
SKY_SIDE_TURN_MAX_Z_MM = 520.0
SKY_SIDE_TURN_XY = (300.0, 200.0)
SKY_SIDE_TURN_XY_RIGHT = (300.0, -300.0)
SKY_TOWER_RECOUNT_MIN_DIFF = 2
SKY_SIDE_TOWER_DX_MM = 2.0
SKY_SIDE_TURN_Z_MM = 125.0
SKY_SIDE_TURN_STEP_DEG = 15
SKY_SIDE_PATH_STEP_MM = 80.0

LINE_SOURCE_MIN_X_MM = 50.0
LINE_X_MM = 0.0
LINE_START_Y_MM = 140.0
LINE_PITCH_MM = {"large": 50.0, "small": 40.0}
LINE_TIME_LIMIT_S = 600.0
LINE_PLACE_YAW_DEG = 90.0
LINE_MAX_PASSES = 6

E3_TIME_LIMIT_S = 600.0
E3_PART1_MAX_S = 330.0
E3_TOWER_A_XY = (170.0, -110.0)
E3_TOWER_B_XY = (170.0, 110.0)
E3_TOWER_A = (("red", "large"), ("red", "small"), ("orange", "large"), ("orange", "small"),
              ("yellow", "large"), ("yellow", "small"))
E3_TOWER_B = (("green", "large"), ("green", "small"), ("blue", "large"), ("blue", "small"),
              ("violet", "large"), ("violet", "small"))
E3_LARGE_SLOTS = {"red": (-15.0, -155.0, 90.0), "orange": (-15.0, -230.0, 90.0), "yellow": (-15.0, -310.0, 90.0),
                  "green": (50.0, -155.0, 0.0), "blue": (50.0, -230.0, 0.0), "violet": (50.0, -310.0, 0.0)}
E3_PLACE_OFFSET_Y_MM = {("orange", "large"): 7.0, ("yellow", "large"): 7.0,
                        ("green", "small"): -11.0, ("blue", "small"): -10.0, ("violet", "small"): -7.0}
E3_SLOT_BUSY_MM = 50.0
E3_PLACE_GAP_MM = 15.0
E3_SLOT_MATCH_MM = 25.0


class StateMachine:

    # Claude
    def __init__(self, arm, camera):
        self.arm = arm
        self.camera = camera
        self.status_message = "Idle - waiting for input."
        self.current_state = "idle"
        self.next_state = "idle"

        self.waypoints = []
        self.gripper_open = True

        self._handlers = {
            "initial_pose":       self.initial_pose,
            "sleep_arm":          self.sleep_arm,
            "estop":              self.estop,
            "calibrate":          self.calibrate,
            "add_waypoint":       self.add_waypoint,
            "add_gripper_open":   self.add_gripper_open,
            "add_gripper_close":  self.add_gripper_close,
            "clear_waypoints":    self.clear_waypoints,
            "playback_waypoints": self.playback_waypoints,
            "direct_control":     self.direct_control,
            "pick_place":         self.pick_place,
            "sort_stack":         self.sort_stack,
        }
        self.sort_level = SORT_LEVEL
        self.sort_event = 1

    def set_next_state(self, state):
        self.next_state = state

    def set_gripper_state(self, is_open):
        self.gripper_open = is_open

    def _go_idle(self, message):
        self.status_message = message
        self.current_state = "idle"
        self.next_state = "idle"

    def run(self):
        self._handlers.get(self.next_state, self.idle)()

    def idle(self):
        if self.current_state != "idle":
            self.status_message = "Idle - waiting for input."
        self.current_state = "idle"

    # Claude
    def direct_control(self):
        if not self.arm.connected or not self.arm.initialized:
            self._go_idle("Direct control unavailable until the arm is initialized.")
            return
        if self.current_state != "direct_control":
            self.status_message = "Direct Control - use jog controls to move the arm."
        self.current_state = "direct_control"

    def estop(self):
        if self.current_state != "estop":
            self.arm.stop()
            self.status_message = "STOP active - clear the arm and click Go Home to recover."
            self.current_state = "estop"

    def initial_pose(self):
        if not self.arm.connected:
            self._go_idle("Arm offline - cannot initialize.")
            return
        self.status_message = "Initializing arm..."
        if not self.arm.initialize():
            self._go_idle("Failed to initialize arm.")
        else:
            self._go_idle("Arm initialized - at initial pose.")

    def sleep_arm(self):
        if not self.arm.connected:
            self._go_idle("Arm offline - cannot send Sleep.")
            return
        self.status_message = "Sleep: returning to home position, motors will shut off..."
        self.arm.sleep()
        self._go_idle("Sleep: home position reached, motors off.")
    # Claude
    def calibrate(self):
        _, message = self.camera.estimate_extrinsics_from_tags()
        self._go_idle(message)

    def add_waypoint(self):
        if not self.arm.connected or not self.arm.initialized:
            self._go_idle("Arm not initialized - cannot record waypoint.")
            return
        joints = self.arm.get_joint_angles()
        if joints is None:
            self._go_idle("Failed to read joint angles - waypoint not recorded.")
            return
        self.waypoints.append({
            "type": "move",
            "joints": list(joints),
            "gripper_open": self.gripper_open,
        })
        self._go_idle(f"Waypoint {len(self.waypoints)} recorded (move).")

    # Claude
    def _add_gripper_action(self, is_open):
        if not self.arm.connected:
            self._go_idle("Arm offline - cannot actuate gripper.")
            return
        if is_open:
            self.arm.open_gripper()
        else:
            self.arm.close_gripper()
        self.gripper_open = is_open
        self.waypoints.append({
            "type": "gripper",
            "gripper_open": is_open,
        })
        action = "open" if is_open else "close"
        self._go_idle(f"Waypoint {len(self.waypoints)} recorded (gripper {action}).")

    def add_gripper_open(self):
        self._add_gripper_action(True)

    def add_gripper_close(self):
        self._add_gripper_action(False)

    def clear_waypoints(self):
        self.waypoints = []
        self._go_idle("Waypoints cleared.")

    def _wait_until_reached(self, target_angles, timeout=WAYPOINT_TIMEOUT_S):
        start = time.time()
        while time.time() - start < timeout:
            current = self.arm.get_joint_angles()
            if current is not None and np.allclose(current, target_angles, atol=WAYPOINT_TOLERANCE_RAD):
                return True
            time.sleep(0.05)
        return False

    # Claude
    def playback_waypoints(self):
        if not self.waypoints:
            self._go_idle("No waypoints recorded - nothing to play back.")
            return
        if not self.arm.connected or not self.arm.initialized:
            self._go_idle("Arm not initialized - cannot play back.")
            return

        self.status_message = f"Playing back {len(self.waypoints)} steps..."
        for i, wp in enumerate(self.waypoints, start=1):
            if wp["type"] == "move":
                self.status_message = f"Step {i}/{len(self.waypoints)}: moving..."
                self.arm.set_joint_angles(wp["joints"])
                reached = self._wait_until_reached(wp["joints"])
                if not reached:
                    self.status_message = f"Step {i}: timed out waiting to reach target."

                if wp["gripper_open"]:
                    self.arm.open_gripper(wait=True)
                else:
                    self.arm.close_gripper(wait=True)

            elif wp["type"] == "gripper":
                action = "opening" if wp["gripper_open"] else "closing"
                self.status_message = f"Step {i}/{len(self.waypoints)}: {action} gripper..."
                if wp["gripper_open"]:
                    self.arm.open_gripper(wait=True)
                else:
                    self.arm.close_gripper(wait=True)

        self._go_idle("Playback complete.")

    def _pp_reset(self):
        self._pp_phase = "wait_pick"
        self._pp_plan = None
        self._pp_pick_lift = None
        self._pp_block_mm = PP_DEFAULT_BLOCK_MM
        self._pp_holding = False
        self._pp_scene_top = 0.0
    # Claude
    def _pp_read_click(self):
        """Returns the clicked pixel (u, v) once per click, or None."""
        if not self.camera.new_click:
            return None
        self.camera.new_click = False
        u, v = self.camera.last_click
        return int(u), int(v)

    def _pp_find_block(self, xy):
        """Detected block under a world (x, y), or None."""
        best, best_d = None, None
        for blk in getattr(self.camera, "blocks", []):
            d = float(np.hypot(blk.world_xyz[0] - xy[0], blk.world_xyz[1] - xy[1]))
            if d < PP_SNAP_FRACTION * blk.size_mm and (best_d is None or d < best_d):
                best, best_d = blk, d
        return best

    def _pp_tallest_top(self):
        """Highest top surface (mm) of any detected block, for travel height."""
        tops = [float(b.world_xyz[2]) for b in getattr(self.camera, "blocks", [])]
        return max(tops + [0.0])

    def _pp_safe_flange_z(self, *tops):
        """Standard operating height of the flange (mm).

        The lowest point under the flange (fingers, or the carried block) is
        PP_CARRY_BELOW_FLANGE_MM. That point must stay PP_SAFE_CLEARANCE_MM
        above the highest of: the tallest stack we expect, any block the
        camera sees now, any block it saw at the pick click (the arm may hide
        blocks later), and the extra heights passed in (click or stack top).
        """
        top = max([PP_STACK_HEIGHT_MM, self._pp_tallest_top(), self._pp_scene_top]
                  + [float(t) for t in tops])
        return top + PP_SAFE_CLEARANCE_MM + PP_CARRY_BELOW_FLANGE_MM
    # Claude
    def _pp_ik(self, x, y, z, yaw):
        """IK for a tool-down flange pose. Returns joints or None."""
        pose = [x, y, z, np.pi, 0.0, yaw]
        try:
            q = self.arm.get_ik(pose)
        except (TypeError, IndexError, ValueError):
            q = IK_geometric(DH_STD, pose)
        if q is None:
            return None
        return list(np.asarray(q, dtype=float))
    # Claude
    def _pp_vertical_steps(self, x, y, yaw, approach_z, flange_z, q_ref):
        """Joints for a straight vertical line, claw down, from the pre-grasp point to the grasp point.

        The first entry is the pre-grasp point (flange_z + PP_PREGRASP_ABOVE_MM, or the approach
        height if that is lower), the last is the grasp point. x, y and yaw never change, so the
        fingers go straight down between the neighbouring blocks. Each IK solution is the one
        closest to the one before. Returns a list of joints or None."""
        z_pre = min(approach_z, flange_z + PP_PREGRASP_ABOVE_MM)
        n = max(1, int(np.ceil((z_pre - flange_z) / PP_VERT_STEP_MM)))
        steps, q = [], q_ref
        for i in range(n + 1):
            q = IK_geometric(DH_STD, [x, y, z_pre + (flange_z - z_pre) * i / n, np.pi, 0.0, yaw], q)
            if q is None:
                return None
            steps.append(list(np.asarray(q, dtype=float)))
        return steps

    def _pp_plan_point(self, tcp_xyz, yaw_pref, travel_z, vertical=False, yaws=None):
        """Build (approach_joints, target_joints) for one tool point.

        tcp_xyz is where the fingertip centre (TCP) must end up. The flange
        goes 85 mm higher. The approach is the same x, y at travel height.
        Several yaw values are tried because a square block looks the same
        every 90 degrees and the gripper looks the same every 180 degrees.
        Returns None if no yaw works (point unreachable).
        vertical=True: returns (approach, target, steps) where steps is the straight vertical
        line from the pre-grasp point down to the target (see _pp_vertical_steps).
        yaws: optional list of yaw values (rad) to try instead of the default four.
        """
        x, y, z = tcp_xyz
        flange_z = z + PP_FLANGE_ABOVE_TCP_MM + PP_Z_OFFSET_MM
        approach_z = max(travel_z, flange_z + PP_MIN_LIFT_MM)
        for yaw in (yaws or (yaw_pref, yaw_pref + np.pi / 2, yaw_pref - np.pi / 2,
                              yaw_pref + np.pi)):
            q_app = self._pp_ik(x, y, approach_z, yaw)
            q_tgt = self._pp_ik(x, y, flange_z, yaw)
            if q_app is not None and q_tgt is not None:
                if not vertical:
                    return q_app, q_tgt
                steps = self._pp_vertical_steps(x, y, yaw, approach_z, flange_z, q_app)
                if steps is not None:
                    return q_app, q_tgt, steps
        return None

    def _sky_tcp_ik(self, center, pitch_deg, yaw, q_ref, held_mm):
        """IK so that the centre of the held block is at center (x, y, z in mm) with the
        claw tilted by pitch_deg (0 = pointing down, -90 = pointing horizontally along the
        yaw direction). The block centre is held_mm beyond the fingertip centre (the fingers
        grip above the block centre), and the flange is 85 mm behind the fingertip centre,
        both along the claw. Turning the claw with the block centre fixed keeps the block
        still. Of all the solutions, the one closest to q_ref is used, so the joints do not
        flip between two moves. Returns joints or None."""
        p = np.radians(pitch_deg)
        axis = np.array([-np.sin(p) * np.cos(yaw), -np.sin(p) * np.sin(yaw), -np.cos(p)])
        f = np.asarray(center, float) - (PP_FLANGE_ABOVE_TCP_MM + held_mm) * axis
        q = IK_geometric(DH_STD, [f[0], f[1], f[2] + PP_Z_OFFSET_MM, np.pi, p, yaw], q_ref)
        return None if q is None else list(np.asarray(q, dtype=float))
    # Claude
    def _sky_plan_side(self, n_in, size, q_start, held_mm, right_side=False):
        """Plan the side-place moves for one block (Event 4), all IK now.

        n_in: blocks already in the tower. q_start: joints at the end of the pick lift.
        held_mm: how far the block centre is below the fingertip centre when gripped.
        All points below are block centre points.
        Every part is a chain of short steps in a straight line (so the carried block never
        dips into the tower) and each IK solution is the one closest to the one before.
        Returns a dict or None if something is unreachable:
          go    moves before the slide-in (carry to the turn spot, turn the claw, raise,
                carry in a straight line)
          place (slide-in pose, final pose just above the tower)
          back  moves after the release (back to the pick spot, go down, turn the claw to point down)
        """
        yaw = np.radians(SKY_SIDE_YAW_DEG)
        tx, ty = SKY_TOWER_XY
        tx += SKY_SIDE_TOWER_DX_MM
        z_place = n_in * size + size / 2.0 + SKY_SIDE_PLACE_GAP_MM
        z_slide = z_place + SKY_SIDE_LIFT_MM
        px, py = SKY_SIDE_TURN_XY_RIGHT if right_side else SKY_SIDE_TURN_XY
        turn_z = SKY_SIDE_TURN_Z_MM
        turn = list(range(0, -90, -int(SKY_SIDE_TURN_STEP_DEG))) + [-90]
        state = {"q": q_start}

        def go_to(label, tcp, pitch):
            q = self._sky_tcp_ik(tcp, pitch, yaw, state["q"], held_mm)
            if q is not None:
                state["q"] = q
            return (label, q)

        # Claude
        def line(label, a, b, pitch):
            n = max(1, int(np.ceil(np.linalg.norm(np.subtract(b, a)) / SKY_SIDE_PATH_STEP_MM)))
            return [go_to(label, tuple(np.add(a, (np.subtract(b, a)) * (i / n))), pitch)
                    for i in range(1, n + 1)]

        here = (px, py, turn_z)
        path = [go_to("Turn: set yaw", here, 0)]
        path += [go_to(f"Turn {-pd} deg", here, pd) for pd in turn[1:]]
        z_mid = min(z_slide, SKY_SIDE_TURN_MAX_Z_MM)
        pre = (tx - SKY_SIDE_PRE_MM, ty)
        path += line("Side: raise", here, (px, py, z_mid), -90)
        path += line("Side: carry", (px, py, z_mid), (pre[0], pre[1], z_slide), -90)
        slide = go_to("Side: slide in", (tx, ty, z_slide), -90)[1]
        down = go_to("Side: down", (tx, ty, z_place), -90)[1]
        back = line("Side: back out", (tx, ty, z_place), (pre[0], pre[1], z_place), -90)
        back += line("Side: back up", (pre[0], pre[1], z_place), (pre[0], pre[1], z_slide), -90)
        back += line("Side: return", (pre[0], pre[1], z_slide), (px, py, z_mid), -90)
        back += line("Side: go down", (px, py, z_mid), here, -90)
        back += [go_to(f"Un-turn {-pd} deg", here, pd) for pd in reversed(turn[:-1])]
        if slide is None or down is None or any(q is None for _, q in path + back):
            return None
        return {"go": path, "place": (slide, down), "back": back}

    def _pp_move(self, joints):
        """Blocking move to joints. True if the arm got there."""
        self.arm.set_joint_angles(joints)
        return self._wait_until_reached(joints, timeout=PP_MOVE_TIMEOUT_S)

    def _pp_failed(self, text):
        """A move did not finish: stop the sequence safely, keep gripper as is."""
        self.status_message = text
        self._pp_phase = "wait_place" if self._pp_holding else "wait_pick"
        self._pp_plan = None
    # Claude
    def pick_place(self):
        if not self.arm.connected or not self.arm.initialized:
            self._go_idle("Pick & Place unavailable until the arm is initialized.")
            return
        if self.current_state != "pick_place":
            self._pp_reset()
            self.camera.new_click = False
            self.status_message = "Pick & Place - click a block in the video feed."
            self.current_state = "pick_place"
            return

        phase = self._pp_phase

        if phase in ("wait_pick", "wait_place"):
            click = self._pp_read_click()
            if click is None:
                return
            picking = phase == "wait_pick"
            if not self.camera.camera_calibrated:
                self.status_message = "Camera is not calibrated. Run Calibrate first."
                return
            world = self.camera.image_to_world(click[0], click[1])
            if world is None:
                self.status_message = "No valid depth at that pixel. Click somewhere else."
                return
            wx, wy, wz = float(world[0]), float(world[1]), float(world[2])
            travel_z = self._pp_safe_flange_z(wz)

            if picking:
                blk = self._pp_find_block(world[:2])
                if blk is not None:
                    wx, wy, wz = [float(c) for c in blk.world_xyz]
                    size = float(blk.size_mm)
                    yaw = float(np.radians(blk.angle_deg))
                    note = f"block {blk.angle_deg:.0f} deg, top z {wz:.0f}"
                else:
                    size, yaw = PP_DEFAULT_BLOCK_MM, 0.0
                    note = f"NO block found at click, yaw 0, z {wz:.0f}"
                grasp_z = max(wz - size / 2.0, PP_MIN_TCP_Z_MM)
                plan = self._pp_plan_point((wx, wy, grasp_z), yaw, travel_z)
                if plan is None:
                    self.status_message = (f"Cannot reach ({wx:.0f}, {wy:.0f}) mm. "
                                           "Click a better spot.")
                    return
                self._pp_block_mm = size
                self._pp_plan = plan
                self._pp_pick_lift = plan[0]
                self._pp_scene_top = self._pp_tallest_top()
                self._pp_phase = "pick_approach"
                self.status_message = (f"Picking at ({wx:.0f}, {wy:.0f}) mm, "
                                       f"{note}: moving above...")
            else:
                surface = 0.0 if wz < PP_TABLE_SNAP_MM else wz
                blk = self._pp_find_block(world[:2])
                yaw = 0.0
                note = "no block under click, yaw 0"
                if blk is not None:
                    wx, wy, surface = [float(c) for c in blk.world_xyz]
                    yaw = float(np.radians(blk.angle_deg))
                    note = f"stack {blk.angle_deg:.0f} deg, top z {surface:.0f}"
                place_z = surface + self._pp_block_mm / 2.0 + PP_PLACE_GAP_MM
                travel_z = self._pp_safe_flange_z(wz, surface)
                plan = self._pp_plan_point((wx, wy, place_z), yaw, travel_z)
                if plan is None:
                    self.status_message = (f"Cannot reach ({wx:.0f}, {wy:.0f}) mm. "
                                           "Click a better spot (still holding the block).")
                    return
                self._pp_plan = plan
                self._pp_phase = "place_approach"
                self.status_message = (f"Placing at ({wx:.0f}, {wy:.0f}) mm, "
                                       f"{note}: moving above...")
            return

        if phase == "pick_approach":
            self.arm.open_gripper(wait=True)
            self.gripper_open = True
            if not self._pp_move(self._pp_plan[0]):
                self._pp_failed("Pick: did not reach the approach pose. Click again.")
                return
            self._pp_phase = "pick_descend"
            self.status_message = "Pick: going straight down..."
        elif phase == "pick_descend":
            if not self._pp_move(self._pp_plan[1]):
                self._pp_failed("Pick: did not reach the block. Click again.")
                return
            self._pp_phase = "pick_close"
            self.status_message = "Pick: closing gripper..."
        elif phase == "pick_close":
            self.arm.close_gripper(wait=True)
            self.gripper_open = False
            self._pp_holding = True
            self._pp_phase = "pick_lift"
            self.status_message = "Pick: lifting the block..."
        elif phase == "pick_lift":
            if not self._pp_move(self._pp_pick_lift):
                self._pp_failed("Pick: lift did not finish. Click a place spot.")
                return
            self._pp_phase = "wait_place"
            self._pp_plan = None
            self.camera.new_click = False
            self.status_message = "Holding block - click where to place it."

        elif phase == "place_approach":
            if not self._pp_move(self._pp_plan[0]):
                self._pp_failed("Place: did not reach the approach pose. Click again.")
                return
            self._pp_phase = "place_descend"
            self.status_message = "Place: going straight down..."
        elif phase == "place_descend":
            if not self._pp_move(self._pp_plan[1]):
                self._pp_failed("Place: did not reach the spot. Click again.")
                return
            self._pp_phase = "place_open"
            self.status_message = "Place: opening gripper..."
        elif phase == "place_open":
            self.arm.open_gripper(wait=True)
            self.gripper_open = True
            self._pp_holding = False
            self._pp_phase = "place_lift"
            self.status_message = "Place: lifting clear..."
        elif phase == "place_lift":
            if not self._pp_move(self._pp_plan[0]):
                self._pp_failed("Place: lift did not finish. Click a block to pick.")
                return
            self._pp_phase = "wait_pick"
            self._pp_plan = None
            self.camera.new_click = False
            self.status_message = "Done. Click another block."
    # Claude
    def _ss_reset(self):
        self._ss_phase = "scan"
        self._ss_jobs = []
        self._ss_i = 0
        self._ss_stage = "sort"
        self._ss_unstack_rounds = 0
        self._ss_t0 = time.time()
        self._ss_placed = 0
        self._ss_last_drop_t = None
        self._ss_skipped = []
        self._ss_level = int(self.sort_level)
        self._e3 = int(self.sort_event) == 3
        self._e3_part = 1
        self._e3_a_n = 0
        self._e3_b_n = 0
        self._ss_event = 2 if self._e3 else int(self.sort_event)
        self.sort_event = 1
        self._line_passes = 0
        self._line_done = set()
        self._ss_tower_n = 0
        self._sky_first_scan = True

    def _ss_say(self, text):
        self.status_message = f"Sort 'n Stack ({time.time() - self._ss_t0:.0f} s): {text}"

    def _ss_stop(self, text):
        """Stop the whole run (nothing else is moved). The gripper stays as it is."""
        print(f"[Sort 'n Stack] STOPPED: {text}")
        self._go_idle(f"Sort 'n Stack stopped: {text}")

    def _ss_move(self, joints, what):
        """Blocking move. One retry. Stops the run if the arm still does not arrive."""
        for _ in range(2):
            if self._pp_move(joints):
                return True
        self._ss_stop(f"{what}: the arm did not reach the target (tried twice).")
        return False

    def _ss_home_joints(self):
        """Look and rest pose in radians (arm turned away, out of the camera view).
        Used for levels 1 to 3 and for Event 4."""
        return list(np.radians(SORT_LEVEL1_HOME_DEG))

    def _ss_open(self):
        if not self.gripper_open:
            self.arm.open_gripper(wait=True)
            self.gripper_open = True

    @staticmethod
    def _ss_rank(color):
        return SORT_RAINBOW.index(color) if color in SORT_RAINBOW else len(SORT_RAINBOW)

    @staticmethod
    def _ss_mean_angle_deg(angles):
        """Mean of angles that repeat every 90 degrees (square blocks)."""
        z = np.mean(np.exp(1j * np.radians(4.0 * np.asarray(angles, float))))
        return float(np.degrees(np.angle(z)) / 4.0)

    def _ss_grasp_yaw(self, blk):
        if blk["size_name"] == "small" and not SORT_SMALL_USE_DETECTED_YAW:
            return 0.0
        return float(np.radians(blk["angle"]))

    def _ss_read_blocks(self):
        cam = self.camera
        if hasattr(cam, "blocks_published"):
            return list(cam.blocks_published)
        return list(getattr(cam, "blocks", []))
    # Claude
    def _ss_scan(self):
        """Look at a few detector frames. Returns a list of block dicts, or None
        if the detector gave no new frames."""
        cam = self.camera
        last = getattr(cam, "detect_count", None)
        frames = []
        t_end = time.time() + SORT_SCAN_TIMEOUT_S
        while len(frames) < SORT_SCAN_FRAMES and time.time() < t_end:
            if last is not None:
                now = cam.detect_count
                if now == last:
                    time.sleep(0.03)
                    continue
                last = now
            else:
                time.sleep(0.15)
            frames.append(self._ss_read_blocks())
        if not frames:
            return None

        need = max(1, int(np.ceil(SORT_SCAN_KEEP_FRACTION * len(frames))))
        clusters = []
        for f_idx, blocks in enumerate(frames):
            for b in blocks:
                if b.world_xyz is None:
                    continue
                p = np.asarray(b.world_xyz, dtype=float)
                for c in clusters:
                    mean_xy = np.mean(c["xy"], axis=0)
                    if (c["color"] == b.color and c["size_name"] == b.size_name
                            and f_idx not in c["frames"]
                            and float(np.hypot(*(p[:2] - mean_xy))) < SORT_CLUSTER_MM):
                        c["frames"].add(f_idx)
                        c["xy"].append(p[:2])
                        c["z"].append(float(p[2]))
                        c["ang"].append(float(b.angle_deg))
                        c["lev"].append(int(b.levels))
                        break
                else:
                    clusters.append({"color": b.color, "size_name": b.size_name,
                                     "size": float(b.size_mm), "frames": {f_idx},
                                     "xy": [p[:2]], "z": [float(p[2])],
                                     "ang": [float(b.angle_deg)], "lev": [int(b.levels)]})
        out = []
        for c in clusters:
            if len(c["frames"]) < need:
                continue
            xy = np.median(np.asarray(c["xy"]), axis=0)
            levels = int(np.bincount(c["lev"]).argmax())
            out.append({"color": c["color"], "size_name": c["size_name"], "size": c["size"],
                        "x": float(xy[0]), "y": float(xy[1]), "top": float(np.median(c["z"])),
                        "angle": self._ss_mean_angle_deg(c["ang"]), "levels": levels})
        return out

    @staticmethod
    def _ss_dest_areas(level):
        """Boxes (cx, cy, half_x, half_y) where sorted blocks end up."""
        if level in (1, 2, 3):
            return []
        return [(cx, cy, SORT_ZONE_CLEAR_MM, SORT_ZONE_CLEAR_MM)
                for cx, cy in (SORT_LARGE_ZONE_XY, SORT_SMALL_ZONE_XY)]

    @staticmethod
    def _ss_in_areas(x, y, areas):
        return any(abs(x - cx) <= hx and abs(y - cy) <= hy for cx, cy, hx, hy in areas)

    def _ss_travel_z(self, blocks):
        """Flange height for all sideways moves, from the tallest thing we may meet."""
        tops = [PP_STACK_HEIGHT_MM] + [b["top"] for b in blocks]
        for name in ("large", "small"):
            group = [b for b in blocks if b["size_name"] == name]
            if group:
                tops.append(len(group) * group[0]["size"])
        return max(tops) + PP_SAFE_CLEARANCE_MM + PP_CARRY_BELOW_FLANGE_MM

    def _ss_order(self, blocks, level, start_xy):
        """Order of the picks. Level 2 and 3: rainbow order inside each size, and
        between the two sizes the nearer next block goes first. Level 1: nearest first."""
        queues = {"large": [], "small": []}
        for b in blocks:
            queues[b["size_name"]].append(b)
        for q in queues.values():
            q.sort(key=lambda b: self._ss_rank(b["color"]))
        order, pos = [], start_xy

        def dist(b):
            return float(np.hypot(b["x"] - pos[0], b["y"] - pos[1]))

        while queues["large"] or queues["small"]:
            heads = []
            for q in queues.values():
                if q:
                    heads.append(q[0] if level >= 2 else min(q, key=dist))
            nxt = min(heads, key=dist)
            queues[nxt["size_name"]].remove(nxt)
            order.append(nxt)
            pos = (nxt["x"], nxt["y"])
        return order

    # Claude
    def _ss_plan_jobs(self, ordered, level, travel_z, park_spots=None):
        """Give every block its drop spot and solve all the IK now.
        Returns the jobs that can be done. Unreachable blocks go to self._ss_skipped."""
        jobs = []
        stack_height = {"large": 0.0, "small": 0.0}
        row_index = {"large": 0, "small": 0}
        used_slots = set(self._line_done) if self._ss_event == 2 else set()
        for blk in ordered:
            slot_yaw_deg = LINE_PLACE_YAW_DEG
            size = blk["size"]
            grasp_z = max(blk["top"] - size / 2.0, PP_MIN_TCP_Z_MM)
            if park_spots is not None or (self._ss_event == 2 and blk["levels"] >= 2):
                grasp_z = max(blk["top"] - size, 0.0) + PP_MIN_TCP_Z_MM + SORT_UNSTACK_GRASP_UP_MM
            yaw = self._ss_grasp_yaw(blk)
            tz = travel_z
            side = (level == 4 and
                    self._ss_tower_n + row_index["large"] >= SKY_SIDE_FROM_TOWER_N)
            if level == 4 and not side:
                n_after = self._ss_tower_n + row_index["large"] + 1
                tz = max(travel_z, n_after * size + PP_SAFE_CLEARANCE_MM + PP_CARRY_BELOW_FLANGE_MM)
            pick = self._pp_plan_point((blk["x"], blk["y"], grasp_z), yaw, tz,
                                       vertical=level in PP_VERTICAL_PICK_LEVELS)
            tag = f"{blk['color']} {blk['size_name']} at ({blk['x']:.0f}, {blk['y']:.0f})"
            if pick is None:
                self._ss_skipped.append(f"{tag}: pick not reachable")
                continue

            if self._ss_event == 2:
                rank = self._ss_rank(blk["color"])
                line_sign = -1.0 if blk["size_name"] == "large" else 1.0
                if (rank, blk["size_name"]) in used_slots:
                    self._ss_skipped.append(f"{tag}: the {blk['color']} {blk['size_name']} slot is already used")
                    continue
                used_slots.add((rank, blk["size_name"]))
                slot = rank if blk["size_name"] == "small" else len(SORT_RAINBOW) - 1 - rank
                line_y = line_sign * (LINE_START_Y_MM + LINE_PITCH_MM[blk["size_name"]] * slot)
                dst = (LINE_X_MM, line_y, 0.0)
                where = f"{blk['size_name']} line, slot {slot + 1} ({blk['color']})"
                if self._e3:
                    sx, sy, slot_yaw_deg = self._e3_slot_xy(blk["color"], blk["size_name"])
                    dst = (sx, sy, 0.0)
                    where = f"parking spot ({sx:.0f}, {sy:.0f}), claw yaw {slot_yaw_deg:.0f}"
                    if any(o is not blk and float(np.hypot(o["x"] - sx, o["y"] - sy)) < E3_SLOT_BUSY_MM
                           for o in ordered):
                        self._ss_skipped.append(f"{tag}: its parking spot is busy, tried again next scan")
                        used_slots.discard((rank, blk["size_name"]))
                        continue
            elif park_spots is not None:
                spot = park_spots.get(id(blk))
                dst = (spot[0], spot[1], 0.0)
                where = f"park ({spot[0]:.0f}, {spot[1]:.0f})"
            else:
                zone = SORT_LARGE_ZONE_XY if blk["size_name"] == "large" else SORT_SMALL_ZONE_XY
                if level == 1:
                    sx, sy = SORT_LEVEL1_STACK_XY
                    dst = (sx, sy, sum(stack_height.values()))
                    where = f"stack, level {int(round(dst[2] / size)) + 1}"
                elif level == 4:
                    n_in = self._ss_tower_n + row_index["large"]
                    dst = (SKY_TOWER_XY[0], SKY_TOWER_XY[1], n_in * size)
                    where = f"tower, block {n_in + 1}"
                elif level >= 2:
                    sx, sy = (SORT_LEVEL1_STACK_XY if blk["size_name"] == "large"
                              else SORT_LEVEL2_SMALL_STACK_XY)
                    dst = (sx, sy, stack_height[blk["size_name"]])
                    where = (f"{blk['size_name']} stack, "
                             f"level {int(round(dst[2] / size)) + 1}")
                else:
                    dst = (zone[0], zone[1], stack_height[blk["size_name"]])
                    where = f"{blk['size_name']} stack, level {int(round(dst[2] / size)) + 1}"
            side_plan = None
            if side:
                side_plan = self._sky_plan_side(n_in, size, pick[0],
                                                max(grasp_z - (blk["top"] - size / 2.0), 0.0),
                                                right_side=blk["y"] < 0)
                place = side_plan["place"] if side_plan else None
                where += " (side-place)"
            else:
                gap = SKY_PLACE_GAP_MM if level == 4 else SORT_PLACE_GAP_MM
                place_z = dst[2] + size / 2.0 + gap
                line_yaws = None
                if self._ss_event == 2:
                    line_yaws = (np.radians(slot_yaw_deg), np.radians(slot_yaw_deg) - np.pi)
                place = self._pp_plan_point((dst[0], dst[1], place_z), 0.0, tz,
                                            vertical=self._ss_event == 2, yaws=line_yaws)
            if place is None:
                self._ss_skipped.append(f"{tag}: drop spot ({dst[0]:.0f}, {dst[1]:.0f}) "
                                        f"height {dst[2]:.0f} not reachable")
                continue
            stack_height[blk["size_name"]] += size
            row_index[blk["size_name"]] += 1
            jobs.append({"blk": blk, "yaw": yaw, "dst": dst, "where": where,
                         "pick_plan": pick, "place_plan": place, "side": side_plan})
        return jobs

    # Claude
    def _ss_print_plan(self, title, jobs):
        print(f"[Sort 'n Stack] {title}: {len(jobs)} blocks")
        for n, j in enumerate(jobs, start=1):
            b = j["blk"]
            print(f"   {n}. {b['color']:7s} {b['size_name']:5s} ({b['x']:6.1f}, {b['y']:6.1f}) "
                  f"top {b['top']:4.0f} yaw {np.degrees(j['yaw']):5.1f} deg  ->  {j['where']}")
        for text in self._ss_skipped:
            print(f"   SKIPPED {text}")

    def sort_stack(self):
        if not self.arm.connected or not self.arm.initialized:
            self._go_idle("Sort 'n Stack unavailable until the arm is initialized.")
            return
        if self.current_state != "sort_stack":
            if not self.camera.camera_calibrated:
                self._go_idle("Camera is not calibrated. Run Calibrate first.")
                return
            self._ss_reset()
            self.current_state = "sort_stack"
            self._ss_say(f"level {self._ss_level}, starting...")
            return
        getattr(self, "_ss_do_" + self._ss_phase)()

    # Claude
    def _ss_do_scan(self):
        if self._ss_event == 3:
            self._e3_scan()
            return
        if self._ss_event == 2:
            self._line_scan()
            return
        if self._ss_level == 4:
            self._sky_scan()
            return
        self._ss_say("looking at the table...")
        if not SORT_DRY_RUN:
            self._ss_open()
            if not self._ss_move(self._ss_home_joints(), "Look pose"):
                return
            time.sleep(SORT_SETTLE_S)
        blocks = self._ss_scan()
        if blocks is None:
            self._ss_stop("the detector gave no new frames (is the camera running?).")
            return

        level = self._ss_level
        areas = self._ss_dest_areas(level)
        already = [b for b in blocks if self._ss_in_areas(b["x"], b["y"], areas)]
        source = [b for b in blocks if b not in already]
        if already:
            print(f"[Sort 'n Stack] WARNING: {len(already)} block(s) are already inside the "
                  "sorting zones and are ignored. The zones should be empty at the start.")
        if level >= 3:
            unknown = [b for b in source if b["color"] not in SORT_RAINBOW]
            if unknown:
                print(f"[Sort 'n Stack] ignoring {len(unknown)} object(s) with no color "
                      "(distractors).")
            source = [b for b in source if b["color"] in SORT_RAINBOW]
        if not source:
            self._ss_finish("no blocks found on the table.")
            return

        start_xy = (0.0, 0.0)
        self._ss_skipped = []
        stacked = [b for b in source if b["levels"] >= 2]
        if (level >= 2 and stacked
                and self._ss_unstack_rounds < SORT_MAX_UNSTACK_ROUNDS):
            self._ss_unstack_rounds += 1
            self._ss_stage = "unstack"
            travel_z = self._ss_travel_z(source)
            spots, used = {}, set()
            ordered = []
            for b in stacked:
                spot = SORT_UNSTACK_XY[b["size_name"]]
                busy = any(o is not b and np.hypot(o["x"] - spot[0], o["y"] - spot[1])
                           < SORT_UNSTACK_FREE_MM for o in source)
                if busy or b["size_name"] in used:
                    self._ss_skipped.append(f"{b['color']} {b['size_name']} stack at "
                                            f"({b['x']:.0f}, {b['y']:.0f}): unstack spot is not free")
                    continue
                used.add(b["size_name"])
                spots[id(b)] = spot
                ordered.append(b)
            jobs = self._ss_plan_jobs(ordered, level, travel_z, park_spots=spots)
            title = f"unstack pass {self._ss_unstack_rounds}"
            if jobs:
                self._ss_jobs = jobs
                self._ss_print_plan(title, jobs)
                if SORT_DRY_RUN:
                    self._ss_finish("dry run, nothing moved (unstack plan printed).")
                    return
                self._ss_i = 0
                self._ss_phase = "pick_approach"
                return
        self._ss_stage = "sort"
        travel_z = self._ss_travel_z(source)
        ordered = self._ss_order(source, level, start_xy)
        jobs = self._ss_plan_jobs(ordered, level, travel_z)
        self._ss_print_plan("sort plan", jobs)
        if not jobs:
            self._ss_finish("no block could be planned. See the console for the reasons.")
            return
        if SORT_DRY_RUN:
            self._ss_finish(f"dry run, nothing moved ({len(jobs)} blocks planned).")
            return
        self._ss_jobs = jobs
        self._ss_i = 0
        self._ss_phase = "pick_approach"

    def _sky_scan(self):
        """Look at the table, then plan every free large block onto the tower."""
        if time.time() - self._ss_t0 > SKY_TIME_LIMIT_S:
            self._ss_finish(f"time is up. The tower has {self._ss_tower_n} blocks.")
            return
        if self._ss_tower_n >= SKY_MAX_BLOCKS:
            self._ss_finish(f"goal reached. The tower has {self._ss_tower_n} blocks.")
            return
        self._ss_say(f"tower has {self._ss_tower_n} blocks, looking at the table...")
        if not SORT_DRY_RUN:
            self._ss_open()
            if not self._ss_move(self._ss_home_joints(), "Look pose"):
                return
            time.sleep(SORT_SETTLE_S)
        blocks = self._ss_scan()
        if blocks is None:
            self._ss_stop("the detector gave no new frames (is the camera running?).")
            return

        tx, ty = SKY_TOWER_XY
        large = [b for b in blocks if b["size_name"] == "large"]
        near = [b for b in large if np.hypot(b["x"] - tx, b["y"] - ty) < SKY_TOWER_CLEAR_MM]
        seen_n = int(round(max(b["top"] for b in near) / near[0]["size"])) if near else 0
        if self._sky_first_scan:
            self._sky_first_scan = False
            if near:
                self._ss_tower_n = seen_n
                print(f"[Sort 'n Stack] a tower of {self._ss_tower_n} block(s) is already "
                      "at the tower spot. Adding to it.")
        elif (self._ss_tower_n < SKY_SIDE_FROM_TOWER_N
              and abs(seen_n - self._ss_tower_n) >= SKY_TOWER_RECOUNT_MIN_DIFF):
            print(f"[Sort 'n Stack] the camera sees a tower of {seen_n} block(s), our count was "
                  f"{self._ss_tower_n}. Using {seen_n}.")
            self._ss_tower_n = seen_n
        sources = [b for b in large if b not in near and b["levels"] == 1]
        sources.sort(key=lambda b: (b["y"] >= 0, float(np.hypot(b["x"] - tx, b["y"] - ty))))
        if not sources:
            self._ss_say(f"tower has {self._ss_tower_n} blocks, waiting for new blocks...")
            time.sleep(SKY_POLL_S)
            return

        self._ss_skipped = []
        base_travel_z = 38.0 + PP_SAFE_CLEARANCE_MM + PP_CARRY_BELOW_FLANGE_MM
        jobs = self._ss_plan_jobs(sources, 4, base_travel_z)
        self._ss_print_plan(f"tower plan (tower has {self._ss_tower_n})", jobs)
        if not jobs:
            if any("pick not reachable" in t for t in self._ss_skipped):
                self._ss_say("a block is out of reach, waiting (move it or add another)...")
                time.sleep(SKY_POLL_S)
                return
            self._ss_finish(f"no block can be added. The tower has {self._ss_tower_n} blocks "
                            "(height limit of the arm).")
            return
        if SORT_DRY_RUN:
            self._ss_finish(f"dry run, nothing moved ({len(jobs)} blocks planned).")
            return
        self._ss_jobs = jobs
        self._ss_i = 0
        self._ss_phase = "pick_approach"

    def _line_finish(self, reason):
        if self._e3 and self._e3_part == 1:
            print(f"[Sort 'n Stack] Event 3 part 1 done ({reason}). {self._ss_placed} blocks on the lines. Starting part 2.")
            self._e3_part = 2
            self._ss_event = 3
            self._ss_phase = "scan"
            return
        elapsed = (self._ss_last_drop_t or time.time()) - self._ss_t0
        self._ss_finish(f"{reason}. {self._ss_placed} blocks lined up in {elapsed:.0f} s.")

    def _line_scan(self):
        """Look at the table, then plan every free block into its slot on the large or small line.
        One pass places the blocks that can be seen (the top block of a stack). The next pass sees the
        blocks that were under them. It repeats until nothing is left, the time is up, or the scan limit."""
        if time.time() - self._ss_t0 > (E3_PART1_MAX_S if self._e3 else LINE_TIME_LIMIT_S):
            self._line_finish("time is up")
            return
        if self._line_passes >= LINE_MAX_PASSES:
            self._line_finish(f"stopped after {LINE_MAX_PASSES} scans (see the console)")
            return
        self._line_passes += 1
        self._ss_say(f"scan {self._line_passes}: looking at the table...")
        if not SORT_DRY_RUN:
            self._ss_open()
            if not self._ss_move(self._ss_home_joints(), "Look pose"):
                return
            time.sleep(SORT_SETTLE_S)
        blocks = self._ss_scan()
        if blocks is None:
            self._ss_stop("the detector gave no new frames (is the camera running?).")
            return
        def on_spot(b):
            if not self._e3:
                return b["x"] < LINE_SOURCE_MIN_X_MM
            sx, sy, _ = self._e3_slot_xy(b["color"], b["size_name"]) if b["color"] in SORT_RAINBOW else (1e9, 1e9, 0)
            return float(np.hypot(b["x"] - sx, b["y"] - sy)) <= E3_SLOT_MATCH_MM
        sources = [b for b in blocks if not on_spot(b) and b["color"] in SORT_RAINBOW
                   and (self._e3 or b["x"] >= LINE_SOURCE_MIN_X_MM)]
        if len(sources) < len(blocks):
            print(f"[Sort 'n Stack] ignoring {len(blocks) - len(sources)} object(s): no rainbow "
                  f"color (distractors), or already parked, or x < {LINE_SOURCE_MIN_X_MM:.0f}.")
        self._line_done = {(self._ss_rank(b["color"]), b["size_name"]) for b in blocks
                           if on_spot(b) and b["color"] in SORT_RAINBOW}
        if not sources:
            self._line_finish("no block left to line up")
            return
        sources.sort(key=lambda b: (b["levels"] < 2, b["x"]))
        self._ss_skipped = []
        travel_z = (max([PP_STACK_HEIGHT_MM] + [b["top"] for b in sources])
                    + PP_SAFE_CLEARANCE_MM + PP_CARRY_BELOW_FLANGE_MM)
        jobs = self._ss_plan_jobs(sources, self._ss_level, travel_z)
        self._ss_print_plan(f"line plan {self._line_passes}, level {self._ss_level}", jobs)
        if not jobs:
            self._line_finish("no more block can be lined up (see SKIPPED in the console)")
            return
        if SORT_DRY_RUN:
            self._ss_finish(f"dry run, nothing moved ({len(jobs)} blocks planned).")
            return
        self._ss_jobs = jobs
        self._ss_i = 0
        self._ss_phase = "pick_approach"

    @staticmethod
    def _e3_slot_xy(color, size_name):
        """Parking spot of a color and size: (x, y, claw yaw in degrees). Large: E3_LARGE_SLOTS.
        Small: the Event 2 small line."""
        if size_name == "large":
            return E3_LARGE_SLOTS[color]
        return LINE_X_MM, LINE_START_Y_MM + LINE_PITCH_MM["small"] * StateMachine._ss_rank(color), LINE_PLACE_YAW_DEG

    def _e3_finish(self, reason):
        elapsed = time.time() - self._ss_t0
        self._ss_finish(f"Event 3, {reason}. Tower A {self._e3_a_n}/6, tower B {self._e3_b_n}/6, "
                        f"{elapsed:.0f} s.")

    def _e3_scan(self):
        """Look at the lines, then plan both towers. A tower stops at the first block that is missing
        or cannot be reached, because a tower must grow from the bottom without a gap."""
        self._ss_say("Event 3 part 2: looking at the lines...")
        if not SORT_DRY_RUN:
            self._ss_open()
            if not self._ss_move(self._ss_home_joints(), "Look pose"):
                return
            time.sleep(SORT_SETTLE_S)
        blocks = self._ss_scan()
        if blocks is None:
            self._ss_stop("the detector gave no new frames (is the camera running?).")
            return
        on_lines = {}
        for b in blocks:
            if b["color"] not in SORT_RAINBOW or b["levels"] >= 2:
                continue
            sx, sy, _ = self._e3_slot_xy(b["color"], b["size_name"])
            if float(np.hypot(b["x"] - sx, b["y"] - sy)) > E3_SLOT_MATCH_MM:
                print(f"[Sort 'n Stack] ignoring {b['color']} {b['size_name']} at ({b['x']:.0f}, {b['y']:.0f}): "
                      f"not near its line slot ({sx:.0f}, {sy:.0f}).")
                continue
            on_lines[(b["color"], b["size_name"])] = b
        tower_yaws = (np.radians(LINE_PLACE_YAW_DEG), np.radians(LINE_PLACE_YAW_DEG) - np.pi)
        self._ss_skipped = []
        jobs = []
        heights = {"A": 0.0, "B": 0.0}
        for name, sequence, (tx, ty) in (("A", E3_TOWER_A, E3_TOWER_A_XY), ("B", E3_TOWER_B, E3_TOWER_B_XY)):
            other = "B" if name == "A" else "A"
            for n, (color, size_name) in enumerate(sequence, start=1):
                blk = on_lines.get((color, size_name))
                if blk is None:
                    self._ss_skipped.append(f"tower {name} stops at block {n}: no {color} {size_name} on its line")
                    break
                size = blk["size"]
                travel_z = (max(PP_DEFAULT_BLOCK_MM, heights[name] + size, heights[other])
                            + PP_SAFE_CLEARANCE_MM + PP_CARRY_BELOW_FLANGE_MM)
                grasp_z = max(blk["top"] - size / 2.0, PP_MIN_TCP_Z_MM)
                slot_yaw = np.radians(self._e3_slot_xy(color, size_name)[2])
                pick_yaws = (slot_yaw, slot_yaw - np.pi)
                pick = self._pp_plan_point((blk["x"], blk["y"], grasp_z), 0.0, travel_z, vertical=True, yaws=pick_yaws)
                place_y = ty + E3_PLACE_OFFSET_Y_MM.get((color, size_name), 0.0)
                place = self._pp_plan_point((tx, place_y, heights[name] + size / 2.0 + E3_PLACE_GAP_MM), 0.0,
                                            travel_z, vertical=True, yaws=tower_yaws)
                if pick is None or place is None:
                    self._ss_skipped.append(f"tower {name} stops at block {n}: {color} {size_name} "
                                            f"{'pick' if pick is None else 'place'} not reachable")
                    break
                jobs.append({"blk": blk, "yaw": float(slot_yaw), "dst": (tx, place_y, heights[name]),
                             "where": f"tower {name}, block {n}", "pick_plan": pick,
                             "place_plan": place, "side": None, "tower": name})
                heights[name] += size
        self._ss_print_plan("Event 3 tower plan", jobs)
        if not jobs:
            self._e3_finish("no block could be planned (see the console)")
            return
        if SORT_DRY_RUN:
            self._ss_finish(f"dry run, nothing moved ({len(jobs)} blocks planned).")
            return
        self._ss_jobs = jobs
        self._ss_i = 0
        self._ss_phase = "pick_approach"

    def _ss_label(self):
        j = self._ss_jobs[self._ss_i]
        b = j["blk"]
        return f"block {self._ss_i + 1}/{len(self._ss_jobs)} ({b['color']} {b['size_name']})"

    def _ss_next_job(self):
        if self._ss_level == 4 and self._ss_tower_n >= SKY_MAX_BLOCKS:
            self._ss_finish(f"goal reached. The tower has {self._ss_tower_n} blocks.")
            return
        self._ss_i += 1
        if self._ss_i < len(self._ss_jobs):
            self._ss_phase = "pick_approach"
        elif self._ss_event == 3:
            self._e3_finish("all planned blocks placed")
        elif self._ss_stage == "unstack" or self._ss_level == 4 or self._ss_event == 2:
            self._ss_phase = "scan"
        else:
            self._ss_phase = "finish"

    def _ss_do_pick_approach(self):
        if self._ss_level == 4 and time.time() - self._ss_t0 > SKY_TIME_LIMIT_S:
            self._ss_finish(f"time is up. The tower has {self._ss_tower_n} blocks.")
            return
        if self._ss_event == 2 and time.time() - self._ss_t0 > (E3_PART1_MAX_S if self._e3 else LINE_TIME_LIMIT_S):
            self._line_finish("time is up")
            return
        if self._ss_event == 3 and time.time() - self._ss_t0 > E3_TIME_LIMIT_S:
            self._e3_finish("time is up")
            return
        j = self._ss_jobs[self._ss_i]
        self._ss_say(f"{self._ss_label()}: moving above it...")
        self._ss_open()
        if not self._ss_move(j["pick_plan"][0], "Pick approach"):
            return
        if len(j["pick_plan"]) > 2 and not self._ss_move(j["pick_plan"][2][0], "Pre-grasp"):
            return
        self._ss_phase = "pick_descend"

    # Claude
    def _ss_do_pick_descend(self):
        j = self._ss_jobs[self._ss_i]
        self._ss_say(f"{self._ss_label()}: going down...")
        if len(j["pick_plan"]) > 2:
            for q in j["pick_plan"][2][1:]:
                if not self._ss_move(q, "Pick descend"):
                    return
        elif not self._ss_move(j["pick_plan"][1], "Pick descend"):
            return
        self._ss_phase = "pick_close"

    def _ss_do_pick_close(self):
        self._ss_say(f"{self._ss_label()}: closing gripper...")
        self.arm.close_gripper(wait=True)
        self.gripper_open = False
        self._ss_phase = "pick_lift"

    def _ss_do_pick_lift(self):
        j = self._ss_jobs[self._ss_i]
        self._ss_say(f"{self._ss_label()}: lifting...")
        up = list(reversed(j["pick_plan"][2][:-1])) if len(j["pick_plan"]) > 2 else []
        for q in up + [j["pick_plan"][0]]:
            if not self._ss_move(q, "Pick lift"):
                return
        self._ss_phase = "place_approach"

    def _ss_do_place_approach(self):
        j = self._ss_jobs[self._ss_i]
        self._ss_say(f"{self._ss_label()}: moving to {j['where']}...")
        if j.get("side"):
            for what, q in j["side"]["go"]:
                if not self._ss_move(q, what):
                    return
        if not self._ss_move(j["place_plan"][0], "Place approach"):
            return
        if len(j["place_plan"]) > 2 and not self._ss_move(j["place_plan"][2][0], "Place pre-point"):
            return
        self._ss_phase = "place_descend"

    def _ss_do_place_descend(self):
        j = self._ss_jobs[self._ss_i]
        self._ss_say(f"{self._ss_label()}: going down...")
        if len(j["place_plan"]) > 2:
            for q in j["place_plan"][2][1:]:
                if not self._ss_move(q, "Place descend"):
                    return
            self._ss_phase = "place_open"
        elif self._ss_move(j["place_plan"][1], "Place descend"):
            self._ss_phase = "place_open"

    def _ss_do_place_open(self):
        self._ss_say(f"{self._ss_label()}: releasing...")
        self.arm.open_gripper(wait=True)
        self.gripper_open = True
        if self._ss_level == 4:
            self._ss_tower_n += 1
        if self._ss_event == 3:
            if self._ss_jobs[self._ss_i]["tower"] == "A":
                self._e3_a_n += 1
            else:
                self._e3_b_n += 1
        if self._ss_stage == "sort":
            self._ss_placed += 1
            self._ss_last_drop_t = time.time()
        self._ss_phase = "place_lift"

    def _ss_do_place_lift(self):
        j = self._ss_jobs[self._ss_i]
        self._ss_say(f"{self._ss_label()}: lifting clear...")
        if j.get("side"):
            for what, q in j["side"]["back"]:
                if not self._ss_move(q, what):
                    return
            self._ss_next_job()
        elif len(j["place_plan"]) > 2:
            for q in list(reversed(j["place_plan"][2][:-1])) + [j["place_plan"][0]]:
                if not self._ss_move(q, "Place lift"):
                    return
            self._ss_next_job()
        elif self._ss_move(j["place_plan"][0], "Place lift"):
            self._ss_next_job()

    def _ss_do_finish(self):
        t_end = self._ss_last_drop_t or time.time()
        elapsed = t_end - self._ss_t0
        note = "" if elapsed <= SORT_TIME_LIMIT_S else " (OVER the time limit)"
        text = f"{self._ss_placed} blocks sorted in {elapsed:.0f} s{note}."
        if self._ss_skipped:
            text += f" Skipped {len(self._ss_skipped)} (see the console)."
        self._ss_finish(text)

    def _ss_finish(self, text):
        if not SORT_DRY_RUN and self.arm.connected:
            self._pp_move(self._ss_home_joints())
        print(f"[Sort 'n Stack] {text}")
        self._go_idle(f"Sort 'n Stack finished: {text}")


class StateMachineThread(QThread):
    updateStatusMessage = pyqtSignal(str)

    def __init__(self, state_machine, parent=None):
        QThread.__init__(self, parent=parent)
        self.sm = state_machine
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        while self._running:
            self.sm.run()
            self.updateStatusMessage.emit(self.sm.status_message)
            time.sleep(0.05)