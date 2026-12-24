# ArmLab: vision-guided block sorting and stacking

A 6-DOF UFactory Lite 6 arm that finds colored blocks with an overhead RGB-D camera, then sorts, lines up and stacks them on its own. Built for ROB 550 at the University of Michigan, Fall 2026.

![Calibrated workspace view with the board grid projected over the live image](docs/images/calibration_grid.png)

**[Read the full report (PDF)](docs/armlab_report.pdf)**

## Results

| What we measured | Result |
|---|---|
| Competition Events 1 to 3 | Completed at level 3, the hardest level |
| Competition Event 4 | 15-block tower within the 600 s limit |
| Block detector | All 26 test blocks found, with correct color and size |
| Detector position error | 1.22 mm mean, 0.50 mm median, 17.9 mm worst case near the board edge |
| Forward kinematics vs. vendor solver | Within 4.3 mm over 300 random configurations |
| Geometric IK round trip | 500 of 500 poses recovered |
| Board reachable with a top-down grasp | 94% (1779 of 1891 grid points) |

The detector test used large (38 mm) blocks only, so small-block accuracy was not measured separately.

## How it works

**Kinematics.** Forward kinematics is implemented twice, with Denavit-Hartenberg parameters and with the product of exponentials. Inverse kinematics is closed form, using the spherical wrist to split position from orientation. A bounded Levenberg-Marquardt solver serves as a cross-check.

**Vision.** Four AprilTags and `solvePnP` calibrate the Intel RealSense L515. A homography turns the angled image into a top-down view at 1 px per mm. The detector flattens the table plane, corrects the depth bias, and reports each block's color, size, angle, position and stack level.

**Control.** One phase-based state machine runs all four events. It solves the IK for every move before the arm starts, skips unreachable blocks, and can be stopped within one phase.

| Geometric IK | Reachable area for a 38 mm block |
|---|---|
| ![Wrist center and two-link triangle used by the geometric IK](docs/images/kinematics.png) | ![Reachability map of the board](docs/images/reachability.png) |

## Repository layout

| Path | Contents |
|---|---|
| `src/control_station.py` | Main GUI and entry point |
| `src/kinematics.py` | FK (DH and PoE), geometric IK and numerical IK |
| `src/camera.py` | Calibration, homography view and block detector |
| `src/state_machine.py` | Pick and place, plus the four competition events |
| `src/lite6arm.py`, `src/lite6arm_sim.py` | Real and simulated arm interfaces |
| `src/check_fk.py`, `src/test_ik_*.py` | Kinematics checks |
| `src/reachability_map.py`, `src/detector_*.py` | Evaluation scripts, with the recorded trials in `detector_trials.csv` |
| `src/mujoco_sim/` | MuJoCo simulation of the Lite 6 |
| `docs/` | Report and figures |

## Setup

```bash
conda env create -f src/mujoco_sim/environment_py310.yml
conda activate env550lab
pip install -e src/mujoco_sim --no-deps --config-settings editable_mode=compat
pip install pyrealsense2 matplotlib
```

The L515 is a discontinued camera, so check that your `pyrealsense2` version still supports it.

## Running

**With no hardware**, check the IK solvers against 500 random poses:

```bash
python src/test_ik_roundtrip.py
```

**On the real arm**, set `XARM_IP` in `src/lite6arm.py` to your arm's address, then:

```bash
python src/control_station.py
```

Press Calibrate with all four AprilTags in view, choose an event and level, and press START. The tower positions and placement offsets in `state_machine.py` were tuned for our station, so expect to retune them.

**With the simulated arm**, start `mujoco-sim` in one terminal and the GUI in another:

```bash
python src/control_station.py --sim
```

The gripper is not simulated, so this mode is for motion only.

## Known limits

- Placement offsets for the Event 3 towers are empirical and depend on the calibration.
- The gripper has no sensing, so the system cannot tell whether a grasp succeeded.
- Depth read at a clicked pixel gets less accurate as stacks get taller.

## Team and credits

Anbu Alex Alphonse, Arjun Prabhune, Kaipo Wei and Pranav Jha.

The project builds on the ROB 550 course starter code. `src/mujoco_sim/` is adapted from [ARC Bridge](https://github.com/ARCaD-Lab-UM/arc-bridge) and keeps its own license, as do the UFACTORY robot models inside it.
