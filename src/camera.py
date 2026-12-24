"""
Camera wrapper for the Intel RealSense L515.

Runtime behavior:
- use RealSense intrinsics directly
- provide live RGB/depth for the control station
- expose a student-facing extrinsic calibration entrypoint that uses
  AprilTags + solvePnP at runtime
"""
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs
from pupil_apriltags import Detector
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Claude
COLOR_W, COLOR_H = 1280, 720
DEPTH_W, DEPTH_H = 1024, 768
TAG_SIZE_MM = 25.0
WORKSPACE_MARGIN_LEFT_MM = 230.0
WORKSPACE_MARGIN_RIGHT_MM = 230.0
WORKSPACE_MARGIN_TOP_MM = 100.0
# Known workspace tag centers in millimeters in the robot/world frame.
# Students can adjust these for their physical station.
# TODO: student lab - adjust thest to match new workspace tag locations.
TAG_WORLD_POINTS = {
    1: (100.0,  300.0, 0.0),
    2: (100.0, -300.0, 0.0),
    3: (400.0, -300.0, 0.0),
    4: (400.0, 300.0, 0.0),
}

LARGE_BLOCK_MM = 38.0
SMALL_BLOCK_MM = 25.0
SIZE_SPLIT_MM = 0.5 * (LARGE_BLOCK_MM + SMALL_BLOCK_MM)
MAX_STACK_LEVELS = 200

HEIGHT_BAND_MM = (15.0, MAX_STACK_LEVELS * LARGE_BLOCK_MM + 20.0)

MIN_BLOCK_AREA_MM2 = 0.5 * SMALL_BLOCK_MM ** 2
MAX_BLOCK_AREA_MM2 = 2200.0
MAX_CONTOUR_AREA_MM2 = 8000.0
MAX_ASPECT_RATIO = 1.5
MIN_FILL_RATIO = 0.75
CHECK_TOUCHING_OTHER_HEIGHT = False

LEVEL_MIN_FRACTION = 0.15

TABLE_SAMPLE_INSET_PX = 40.0
TABLE_SAMPLE_HALF_WIN = 5
TABLE_PLANE_MAX_RESIDUAL_MM = 6.0

DEPTH_BIAS_ENABLED = True
BIAS_FIT_INSET_PX = 25.0

REFINE_TO_TOP_FACE = True
TOP_FACE_TOLERANCE_MM = 8.0

PLATEAU_BIN_MM = 8.0
PLATEAU_MIN_AREA_MM2 = 0.6 * SMALL_BLOCK_MM ** 2

DETECT_ROI_INSET_LEFT_MM = 75.0
DETECT_ROI_INSET_RIGHT_MM = 80.0
DETECT_ROI_INSET_TOP_MM = 51.0
DETECT_ROI_INSET_BOTTOM_MM = 44.0

DRAW_BLOCKS_ON_WORKSPACE = True

DETECTION_RATE_WINDOW = 60
DETECTION_RATE_MIN_FRAMES = 10
TRACK_MATCH_MM = 15.0
TRACK_DROP_FRAMES = 90
EXPECTED_BLOCK_COUNT = None

COLOR_HUE_RANGES = {
    "red":    [(0, 2), (170, 179)],
    "orange": [(3, 20)],
    "yellow": [(21, 35)],
    "green":  [(36, 85)],
    "blue":   [(86, 125)],
    "violet": [(126, 169)],
}
COLOR_MIN_SATURATION = 60
COLOR_MIN_VALUE = 5


@dataclass
class BlockDetection:
    """One detected block. Positions in mm in the world frame, angle in degrees."""
    color: str
    size_name: str
    size_mm: float
    side_mm: float
    angle_deg: float
    levels: int
    center_px: tuple
    world_xyz: object
    hsv: tuple
    area_mm2: float
    box: object
    contour: object
    track_id: int = -1
    detection_rate: object = None

# Claude
class Camera:
    """Holds live frame data and owns the RealSense pipeline."""

    def __init__(self):
        self.video_frame = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
        self.depth_frame_raw = np.zeros((COLOR_H, COLOR_W), dtype=np.uint16)
        self.depth_frame_rgb = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
        self.tag_image_frame = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
        self.workspace_frame = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
        self.workspace_depth_mm = None
        self.workspace_flat_mm = None
        self.workspace_height_mm = None
        self.table_plane = None
        self.table_plane_residual_mm = None
        self.depth_bias_coeffs = None
        self.depth_bias_surface = None
        self.block_mask = None
        self.blocks_published = []
        self.detect_count = 0
        self.rejected_blocks = []
        self.blocks_frame = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
        self._detector_error_shown = False
        self._tracks = {}
        self._next_track_id = 1
        self.detection_rate = None

        # Camera Calibration: extrinsic_matrix maps world-frame homogeneous points
        # to camera-frame homogeneous points; extrinsic_matrix_inv does the reverse.
        self.camera_calibrated = False
        self.intrinsic_matrix = np.eye(3, dtype=np.float64)
        self.extrinsic_matrix = np.eye(4, dtype=np.float64) # world to camera
        self.extrinsic_matrix_inv = np.eye(4, dtype=np.float64) # camera to world (cached inverse)
        # Workspace view: raw image pixel -> top-down workspace pixel.
        self.workspace_homography = None
        # Inverse lets mouse clicks in workspace view map back to raw image pixels.
        self.workspace_homography_inv = None

        # Click inspection state used by the GUI.
        self.last_click = np.array([0, 0], dtype=int)
        self.new_click = False

        # AprilTag state
        self.tag_world_points = dict(TAG_WORLD_POINTS)
        self.tag_detections = []
        self.tag_detect_interval = 6  # ~5 Hz at 30 FPS
        self.depth_scale_mm = 1.0   # raw depth units -> mm; overwritten once the pipeline starts
        self._pipeline_running = False
        self.camera_connected = False

        if len(rs.context().query_devices()) == 0:
            print("WARNING: No RealSense device found - running without video.")
            return

        try:
            self.pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, 30)
            cfg.enable_stream(rs.stream.depth, DEPTH_W, DEPTH_H, rs.format.z16, 30)
            profile = self.pipeline.start(cfg)
            self.align = rs.align(rs.stream.color)
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale_mm = depth_sensor.get_depth_scale() * 1000.0
            # L515 visual_preset: 0=Custom, 1=Default (deprecated), 2=No Ambient,
            # 3=Low Ambient, 4=Max Range, 5=Short Range.
            # Short Range lowers the firmware depth floor toward the 250 mm spec minimum.
            # Otherwise the depth cut off from 411 mm.
            if depth_sensor.supports(rs.option.visual_preset):
                try:
                    depth_sensor.set_option(rs.option.visual_preset, 5)
                except RuntimeError:
                    pass
            if depth_sensor.supports(rs.option.min_distance):
                depth_sensor.set_option(rs.option.min_distance, 0)

            intr = (
                profile.get_stream(rs.stream.color)
                .as_video_stream_profile()
                .intrinsics
            )
            self.intrinsic_matrix = np.array([
                [intr.fx, 0.0, intr.ppx],
                [0.0, intr.fy, intr.ppy],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)

            self.tag_detector = Detector(families="tagStandard41h12")

            self.spatial_filter = rs.spatial_filter()
            self.spatial_filter.set_option(rs.option.filter_magnitude, 2)
            self.spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.5)
            self.spatial_filter.set_option(rs.option.filter_smooth_delta, 20)

            self.temporal_filter = rs.temporal_filter()
            self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.1)
            self.temporal_filter.set_option(rs.option.filter_smooth_delta, 90)
            self.temporal_filter.set_option(rs.option.holes_fill, 3)

            self.hole_filling = rs.hole_filling_filter()
            self.hole_filling.set_option(rs.option.holes_fill, 2)

            self._pipeline_running = True
            self.camera_connected = True
        except RuntimeError as exc:
            print(
                f"WARNING: Camera unavailable ({exc})\n"
                "  -> Connect the L515 via USB 3.2 for video."
            )

    def stop(self):
        if not self._pipeline_running:
            return
        self.pipeline.stop()
        self._pipeline_running = False

    def colorize_depth_frame(self, depth_lo_mm=300.0, depth_hi_mm=1200.0):
        # Jet colormap (blue=near, red=far); pixels outside range masked black.
        depth_mm = self.depth_frame_raw.astype(np.float32) * self.depth_scale_mm
        in_range = (depth_mm >= depth_lo_mm) & (depth_mm <= depth_hi_mm)

        normalized = np.zeros(depth_mm.shape, dtype=np.uint8)
        normalized[in_range] = np.clip(
            (depth_mm[in_range] - depth_lo_mm) / (depth_hi_mm - depth_lo_mm) * 255.0,
            0, 255,
        ).astype(np.uint8)

        colorized = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        colorized = cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB)
        colorized[~in_range] = 0

        self.depth_frame_rgb = colorized

    def draw_tags_in_rgb_image(self):
        """
        Draw detected AprilTags on the RGB image.

        For each detection:
        - draw the tag outline
        - draw the tag center
        - draw the tag ID
        """
        image = self.video_frame.copy()

        for detection in self.tag_detections:
            tag_id = detection.tag_id
            center = detection.center
            corners = detection.corners

            center_pt = tuple(np.round(center).astype(int))
            corners_pts = np.round(corners).astype(int)

            for i in range(4):
                pt1 = tuple(corners_pts[i])
                pt2 = tuple(corners_pts[(i + 1) % 4])
                cv2.line(image, pt1, pt2, (0, 255, 0), 2)

            cv2.circle(image, center_pt, 5, (255, 0, 0), -1)

            text_pos = (center_pt[0] + 10, center_pt[1] - 10)
            cv2.putText(
                image,
                f"ID: {tag_id}",
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
        self.draw_projected_grid(image) 
        self.tag_image_frame = image

    def draw_projected_grid(self, image, x_range=(100, 400), y_range=(-300, 300), step=50.0, z=0.0):
        """Overlay projected board grid intersections on `image` (in place)."""

        xs = np.arange(x_range[0], x_range[1] + 1e-6, step)
        ys = np.arange(y_range[0], y_range[1] + 1e-6, step)
        grid = np.array([[x, y, z] for x in xs for y in ys], dtype=np.float64)

        h, w = image.shape[:2]
        for u, v in self.world_to_image(grid):
            if np.isnan(u) or not (0 <= u < w and 0 <= v < h):
                continue
            cv2.drawMarker(image, (int(round(u)), int(round(v))),
                        (255, 0, 255), cv2.MARKER_CROSS, 12, 1)

    def estimate_extrinsics_from_tags(self):
        """
        Estimate the camera extrinsic matrix using detected AprilTags.

        The resulting matrix maps points from the world frame to
        the camera frame:

            p_camera = extrinsic_matrix @ p_world

        Returns:
            ok:      True if calibration succeeds, otherwise False
            message: Status message for the GUI
        """

        if self.intrinsic_matrix is None:
            self.camera_calibrated = False
            return False, "Camera intrinsics are not available."

        if self.tag_detections is None or len(self.tag_detections) == 0:
            self.camera_calibrated = False
            return False, "No AprilTags detected."

        world_points = []
        image_points = []

        detected_tag_ids = []

        for detection in self.tag_detections:

            try:
                tag_id = int(detection.tag_id)

                if tag_id not in TAG_WORLD_POINTS:
                    continue

                corners = np.asarray(
                    detection.corners,
                    dtype=np.float32
                ).reshape(4, 2)

                tag_center_world = np.asarray(
                    TAG_WORLD_POINTS[tag_id],
                    dtype=np.float32
                ).reshape(3)

                half_size = TAG_SIZE_MM / 2.0

                tag_corners_world = np.array([
                    [
                        tag_center_world[0] - half_size,
                        tag_center_world[1] - half_size,
                        tag_center_world[2]
                    ],
                    [
                        tag_center_world[0] + half_size,
                        tag_center_world[1] - half_size,
                        tag_center_world[2]
                    ],
                    [
                        tag_center_world[0] + half_size,
                        tag_center_world[1] + half_size,
                        tag_center_world[2]
                    ],
                    [
                        tag_center_world[0] - half_size,
                        tag_center_world[1] + half_size,
                        tag_center_world[2]
                    ]
                ], dtype=np.float32)

                world_points.extend(tag_corners_world)
                image_points.extend(corners)

                detected_tag_ids.append(tag_id)

            except (AttributeError, TypeError, ValueError, IndexError):
                continue

        if len(world_points) < 4:
            self.camera_calibrated = False
            return (
                False,
                "At least one valid AprilTag with known world position "
                "is required."
            )

        world_points = np.asarray(world_points, dtype=np.float32)
        image_points = np.asarray(image_points, dtype=np.float32)

        camera_matrix = np.asarray(
            self.intrinsic_matrix,
            dtype=np.float64
        )

        if hasattr(self, "distortion_coefficients"):
            dist_coeffs = self.distortion_coefficients
        elif hasattr(self, "dist_coeffs"):
            dist_coeffs = self.dist_coeffs
        else:
            dist_coeffs = np.zeros((5, 1), dtype=np.float64)

        dist_coeffs = np.asarray(
            dist_coeffs,
            dtype=np.float64
        )

        try:
            success, rotation_vector, translation_vector = cv2.solvePnP(
                objectPoints=world_points,
                imagePoints=image_points,
                cameraMatrix=camera_matrix,
                distCoeffs=dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

        except cv2.error as error:
            self.camera_calibrated = False
            return False, f"solvePnP failed: {error}"

        if not success:
            self.camera_calibrated = False
            return False, "solvePnP could not estimate the camera pose."

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        translation_vector = translation_vector.reshape(3, 1)

        extrinsic_matrix = np.eye(4, dtype=np.float64)

        extrinsic_matrix[:3, :3] = rotation_matrix
        extrinsic_matrix[:3, 3] = translation_vector.reshape(3)

        self.extrinsic_matrix = extrinsic_matrix

        self.extrinsic_matrix_inv = np.linalg.inv(
            self.extrinsic_matrix
        )

        print("\nCalibrated extrinsic matrix:")
        print(self.extrinsic_matrix)

        print("\nInverse extrinsic matrix:")
        print(self.extrinsic_matrix_inv)

        camera_position_world = (
            self.extrinsic_matrix_inv[:3, 3]
        )

        camera_height = abs(float(camera_position_world[2]))

        if camera_height < 500.0 or camera_height > 2000.0:
            self.camera_calibrated = False

            return (
                False,
                "Estimated camera height is "
                f"{camera_height:.1f} mm, which is outside the expected range."
            )

        self.camera_calibrated = True
        self.depth_bias_coeffs = None
        self.depth_bias_surface = None

        return (
            True,
            "Calibration successful using "
            f"{len(detected_tag_ids)} tag(s). "
            f"Camera height: {camera_height:.1f} mm."
        )

    # Claude
    def depth_to_camera_point(self, x, y, depth_raw):
        """Convert an image pixel + raw depth unit to a camera-frame 3D point (mm)."""

        depth_mm = float(depth_raw) * self.depth_scale_mm

        if depth_mm <= 0.0:
            return None

        fx = self.intrinsic_matrix[0, 0]
        fy = self.intrinsic_matrix[1, 1]
        cx = self.intrinsic_matrix[0, 2]
        cy = self.intrinsic_matrix[1, 2]

        Z = depth_mm
        X = (float(x) - cx) * Z / fx
        Y = (float(y) - cy) * Z / fy

        return np.array([X, Y, Z], dtype=np.float64)

    def camera_to_world(self, camera_point):
        """Convert a camera-frame 3D point to a world-frame 3D point."""

        if camera_point is None:
            return None

        if not self.camera_calibrated:
            return None

        camera_point_h = np.append(
            np.asarray(camera_point, dtype=np.float64),
            1.0
        )

        world_point_h = self.extrinsic_matrix_inv @ camera_point_h

        return world_point_h[:3]

    # Claude
    def image_to_world(self, x, y):
        """Pixel (x, y) -> world-frame (X, Y, Z) in mm using live depth."""

        height, width = self.depth_frame_raw.shape[:2]

        if x < 0 or x >= width or y < 0 or y >= height:
            return None

        depth_raw = self.depth_frame_raw[int(y), int(x)]

        camera_point = self.depth_to_camera_point(
            x,
            y,
            depth_raw
        )

        if camera_point is None:
            return None

        world_point = self.camera_to_world(camera_point)

        return world_point

    def world_to_image(self, world_points):
        """World (X, Y, Z) in mm -> pixel (u, v). Accepts (3,) or (N,3).
        Returns (N,2); rows are NaN if the point is behind the camera."""
        pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        R = self.extrinsic_matrix[:3, :3]
        t = self.extrinsic_matrix[:3, 3]

        cam = pts @ R.T + t
        uv = np.full((len(pts), 2), np.nan)
        ok = cam[:, 2] > 1e-6
        proj = cam[ok] @ self.intrinsic_matrix.T
        uv[ok] = proj[:, :2] / proj[:, 2:3]
        return uv

    # Claude
    def workspace_pixel_to_image(self, x_px, y_px):
        """Map a workspace-view pixel back to the original image pixel."""
        if self.workspace_homography_inv is None:
            return None

        workspace_point = np.array(
            [float(x_px), float(y_px), 1.0],
            dtype=np.float64
        )

        image_point = self.workspace_homography_inv @ workspace_point

        if abs(image_point[2]) < 1e-12:
            return None

        image_point /= image_point[2]

        return np.array(
            [image_point[0], image_point[1]],
            dtype=np.float64
        )

    # Claude
    def check_board_plane(self, step_px=10):
        """
        Sample pixels across the visible board and measure estimated
        world-frame Z coordinate.

        Board ground truth:
            Z_true = 0 mm

        Returns:
            heatmap : RGB matplotlib heatmap
            z_values : sampled Z errors in mm
            stats : error statistics

        Also saves:
            board_plane_heatmap.png
        """

        if not self.camera_calibrated:
            return None, None, None

        if self.depth_frame_raw is None:
            return None, None, None

        if self.workspace_homography is None:
            print("BOARD PLANE CHECK: Workspace homography unavailable.")
            return None, None, None

        board_world = np.array([
            [100.0,  300.0, 0.0],
            [100.0, -300.0, 0.0],
            [400.0, -300.0, 0.0],
            [400.0,  300.0, 0.0],
        ], dtype=np.float64)

        board_image = self.world_to_image(board_world)

        if np.any(np.isnan(board_image)):
            return None, None, None

        h, w = self.depth_frame_raw.shape[:2]

        mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        polygon = np.round(
            board_image
        ).astype(np.int32)

        cv2.fillConvexPoly(
            mask,
            polygon,
            255
        )

        z_values = []

        workspace_x = []
        workspace_y = []

        R = self.extrinsic_matrix[:3, :3]
        t = self.extrinsic_matrix[:3, 3]

        camera_center_world = -R.T @ t

        K_inv = np.linalg.inv(
            self.intrinsic_matrix
        )

        BOARD_DEPTH_TOLERANCE_MM = 50.0

        for v in range(0, h, step_px):

            for u in range(0, w, step_px):

                if mask[v, u] == 0:
                    continue

                depth_raw = self.depth_frame_raw[v, u]

                if depth_raw <= 0:
                    continue

                measured_depth_mm = (
                    float(depth_raw)
                    * self.depth_scale_mm
                )

                pixel = np.array(
                    [float(u), float(v), 1.0],
                    dtype=np.float64
                )

                ray_camera = K_inv @ pixel

                ray_world = R.T @ ray_camera

                if abs(ray_world[2]) < 1e-9:
                    continue

                lam = (
                    -camera_center_world[2]
                    / ray_world[2]
                )

                if lam <= 0:
                    continue

                board_point_world = (
                    camera_center_world
                    + lam * ray_world
                )

                board_point_camera = (
                    R @ board_point_world + t
                )

                expected_board_depth_mm = float(
                    board_point_camera[2]
                )

                if expected_board_depth_mm <= 0:
                    continue

                depth_difference_mm = abs(
                    measured_depth_mm
                    - expected_board_depth_mm
                )

                if depth_difference_mm > BOARD_DEPTH_TOLERANCE_MM:
                    continue

                world = self.image_to_world(
                    u,
                    v
                )

                if world is None:
                    continue

                z = float(world[2])

                if not np.isfinite(z):
                    continue

                raw_point = np.array(
                    [[[float(u), float(v)]]],
                    dtype=np.float32
                )

                workspace_point = cv2.perspectiveTransform(
                    raw_point,
                    self.workspace_homography
                )

                wx = float(
                    workspace_point[0, 0, 0]
                )

                wy = float(
                    workspace_point[0, 0, 1]
                )

                workspace_x.append(wx)
                workspace_y.append(wy)
                z_values.append(z)

        if len(z_values) < 10:
            print(
                "BOARD PLANE CHECK: "
                "Not enough valid samples."
            )
            return None, None, None

        z_values = np.asarray(
            z_values,
            dtype=np.float64
        )

        workspace_x = np.asarray(
            workspace_x,
            dtype=np.float64
        )

        workspace_y = np.asarray(
            workspace_y,
            dtype=np.float64
        )

        max_abs = np.percentile(
            np.abs(z_values),
            98
        )

        max_abs = max(
            max_abs,
            1.0
        )

        stats = {
            "num_samples": len(z_values),

            "min_z_mm": float(
                np.min(z_values)
            ),

            "max_z_mm": float(
                np.max(z_values)
            ),

            "mean_z_mm": float(
                np.mean(z_values)
            ),

            "median_z_mm": float(
                np.median(z_values)
            ),

            "std_z_mm": float(
                np.std(z_values)
            ),

            "rmse_z_mm": float(
                np.sqrt(
                    np.mean(z_values ** 2)
                )
            ),

            "max_abs_z_mm": float(
                np.max(
                    np.abs(z_values)
                )
            ),

            "scale_mm": float(
                max_abs
            ),
        }

        fig, ax = plt.subplots(
            figsize=(10, 6),
            dpi=150
        )

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        contour = ax.tricontourf(
            workspace_x,
            workspace_y,
            z_values,
            levels=100,
            cmap="jet",
            vmin=-max_abs,
            vmax=max_abs
        )

        cbar = fig.colorbar(
            contour,
            ax=ax
        )

        cbar.set_label(
            "Estimated Z error (mm)"
        )

        board_x = [
            50,
            650,
            650,
            50,
            50
        ]

        board_y = [
            350,
            350,
            50,
            50,
            350
        ]

        ax.plot(
            board_x,
            board_y,
            "k-",
            linewidth=2
        )

        ax.set_xlabel(
            "Workspace X (pixel)"
        )

        ax.set_ylabel(
            "Workspace Y (pixel)"
        )

        ax.set_title(
            "Board Plane Calibration Error"
        )

        ax.set_xlim(
            0,
            700
        )

        ax.set_ylim(
            400,
            0
        )

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        ax.grid(False)

        output_filename = "board_plane_heatmap.png"

        plt.savefig(
            output_filename,
            dpi=200,
            facecolor="white",
            bbox_inches="tight"
        )

        print(
            f"\nBoard-plane heatmap saved to: "
            f"{output_filename}"
        )

        fig.canvas.draw()

        image = np.asarray(
            fig.canvas.buffer_rgba()
        )[:, :, :3].copy()

        plt.close(fig)

        return (
            image,
            z_values,
            stats
        )

    # Claude
    def _update_workspace_transform(self):
        """Build the homography used for the top-down workspace view."""

        if self.tag_detections is None or len(self.tag_detections) == 0:
            self.workspace_homography = None
            self.workspace_homography_inv = None
            return False

        image_points_by_id = {}

        for detection in self.tag_detections:
            try:
                tag_id = int(detection.tag_id)

                if tag_id not in TAG_WORLD_POINTS:
                    continue

                center = np.asarray(
                    detection.center,
                    dtype=np.float32
                ).reshape(2)

                image_points_by_id[tag_id] = center

            except (AttributeError, TypeError, ValueError):
                continue

        required_ids = [1, 2, 3, 4]

        if not all(tag_id in image_points_by_id for tag_id in required_ids):
            self.workspace_homography = None
            self.workspace_homography_inv = None
            return False

        source_points = np.array([
            image_points_by_id[1],
            image_points_by_id[2],
            image_points_by_id[3],
            image_points_by_id[4],
        ], dtype=np.float32)

        min_x = min(TAG_WORLD_POINTS[tag_id][0] for tag_id in required_ids)
        max_x = max(TAG_WORLD_POINTS[tag_id][0] for tag_id in required_ids)
        min_y = min(TAG_WORLD_POINTS[tag_id][1] for tag_id in required_ids)
        max_y = max(TAG_WORLD_POINTS[tag_id][1] for tag_id in required_ids)

        ml, mr, mt, mb = self._view_margins()
        workspace_width, workspace_height = self._workspace_size()

        destination_points = np.array([
            [ml, workspace_height - mb],

            [workspace_width - mr, workspace_height - mb],

            [workspace_width - mr, mt],

            [ml, mt],
        ], dtype=np.float32)

        self.workspace_homography = cv2.getPerspectiveTransform(
            source_points,
            destination_points
        )

        self.workspace_homography_inv = np.linalg.inv(
            self.workspace_homography
        )
    
        return True

    def update_workspace_frame(self):
        """Warp the RGB frame into the top-down workspace view."""

        transform_ok = self._update_workspace_transform()

        if not transform_ok or self.workspace_homography is None:
            self.workspace_frame = self.video_frame.copy()
            return

        min_x = min(TAG_WORLD_POINTS[tag_id][0] for tag_id in TAG_WORLD_POINTS)
        max_x = max(TAG_WORLD_POINTS[tag_id][0] for tag_id in TAG_WORLD_POINTS)
        min_y = min(TAG_WORLD_POINTS[tag_id][1] for tag_id in TAG_WORLD_POINTS)
        max_y = max(TAG_WORLD_POINTS[tag_id][1] for tag_id in TAG_WORLD_POINTS)

        workspace_width, workspace_height = self._workspace_size()

        self.workspace_frame = cv2.warpPerspective(
            self.video_frame,
            self.workspace_homography,
            (workspace_width, workspace_height)
        )
        self.draw_workspace_grid()

    @staticmethod
    def _view_margins():
        """(left, right, top, bottom) border of the Workspace view in px (1 px = 1 mm).
        The bottom is computed so that width : height is exactly 16 : 9."""
        xs = [p[0] for p in TAG_WORLD_POINTS.values()]
        ys = [p[1] for p in TAG_WORLD_POINTS.values()]
        ml, mr, mt = (WORKSPACE_MARGIN_LEFT_MM, WORKSPACE_MARGIN_RIGHT_MM,
                      WORKSPACE_MARGIN_TOP_MM)
        width = int(round((max(ys) - min(ys)) + ml + mr))
        height = int(round(width * 9.0 / 16.0))
        mb = height - (max(xs) - min(xs)) - mt
        if mb < 0:
            raise ValueError("Workspace view: left/right margins are too small for the "
                             "top margin (the bottom border would be negative).")
        return ml, mr, mt, mb

    # Claude
    def _workspace_size(self):
        """Size (width, height) in pixels of the top-down workspace view."""
        xs = [p[0] for p in TAG_WORLD_POINTS.values()]
        ys = [p[1] for p in TAG_WORLD_POINTS.values()]
        ml, mr, mt, mb = self._view_margins()
        width = int(round((max(ys) - min(ys)) + ml + mr))
        height = int(round((max(xs) - min(xs)) + mt + mb))
        return width, height

    def update_workspace_depth(self):
        """
        Block detection, step 1: depth in the top-down view.

        Warps the depth image with the same homography as the RGB image,
        so a pixel in workspace_frame and the same pixel in
        workspace_depth_mm look at the same spot on the table.

        Nearest-neighbor is used on purpose. Bilinear would mix a valid
        depth with a 0 (no reading), or mix the table with a block edge,
        and make depth values that do not exist anywhere in the real scene.

        Result: self.workspace_depth_mm, float32, in millimeters.
        A value of 0 means "no valid depth here".
        Returns True if the result was updated.
        """
        if self.workspace_homography is None:
            self.workspace_depth_mm = None
            return False

        if self.depth_frame_raw.shape[:2] != self.video_frame.shape[:2]:
            self.workspace_depth_mm = None
            return False

        workspace_width, workspace_height = self._workspace_size()

        warped_raw = cv2.warpPerspective(
            self.depth_frame_raw,
            self.workspace_homography,
            (workspace_width, workspace_height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        self.workspace_depth_mm = (
            warped_raw.astype(np.float32) * self.depth_scale_mm
        )
        return True

    # Claude
    def workspace_depth_preview(self):
        """Debug picture of workspace_depth_mm (RGB). Black = no depth.
        Colors are stretched over the valid range so small steps are visible."""
        depth = self.workspace_depth_mm
        if depth is None:
            return None
        valid = depth > 0
        out = np.zeros(depth.shape + (3,), dtype=np.uint8)
        if not np.any(valid):
            return out
        lo, hi = np.percentile(depth[valid], [2, 98])
        hi = max(hi, lo + 1.0)
        norm = np.clip((depth - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        color = cv2.cvtColor(
            cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
        )
        out[valid] = color[valid]
        return out

    def _workspace_scale(self):
        """Pixels per mm in the top-down view (same in x and y)."""
        width, _ = self._workspace_size()
        ys = [p[1] for p in TAG_WORLD_POINTS.values()]
        ml, mr, _, _ = self._view_margins()
        return (width - ml - mr) / (max(ys) - min(ys))

    # Claude
    def _workspace_pixel_to_world_xy(self, u, v):
        """Top-down pixel -> world (x, y) in mm, for points on the table plane.
        Works on numbers or numpy arrays."""
        scale = self._workspace_scale()
        _, height = self._workspace_size()
        xs = [p[0] for p in TAG_WORLD_POINTS.values()]
        ys = [p[1] for p in TAG_WORLD_POINTS.values()]
        ml, _, _, mb = self._view_margins()
        x = min(xs) + (height - mb - np.asarray(v, dtype=np.float64)) / scale
        y = max(ys) - (np.asarray(u, dtype=np.float64) - ml) / scale
        return x, y

    def _world_xy_to_workspace_pixel(self, x, y):
        """World (x, y) in mm -> top-down pixel (u, v). Inverse of the above."""
        scale = self._workspace_scale()
        _, height = self._workspace_size()
        xs = [p[0] for p in TAG_WORLD_POINTS.values()]
        ys = [p[1] for p in TAG_WORLD_POINTS.values()]
        ml, _, _, mb = self._view_margins()
        u = ml + (max(ys) - np.asarray(y, dtype=np.float64)) * scale
        v = height - mb - (np.asarray(x, dtype=np.float64) - min(xs)) * scale
        return u, v

    @staticmethod
    def _median_valid(depth, u, v, half):
        """Median of the valid (non-zero) values in a small window around (u, v).
        Returns None if the window has too few valid readings."""
        h, w = depth.shape[:2]
        cu, cv = int(round(u)), int(round(v))
        u0, u1 = max(cu - half, 0), min(cu + half + 1, w)
        v0, v1 = max(cv - half, 0), min(cv + half + 1, h)
        if u1 <= u0 or v1 <= v0:
            return None
        patch = depth[v0:v1, u0:u1]
        values = patch[patch > 0]
        if values.size < max(3, patch.size // 4):
            return None
        return float(np.median(values))

    # Claude
    def _table_sample_pixels(self):
        """Four spots on the bare table, near the board corners but not on the tags."""
        centers = []
        for x, y, _ in TAG_WORLD_POINTS.values():
            centers.append(self._world_xy_to_workspace_pixel(x, y))
        cu = float(np.mean([c[0] for c in centers]))
        cv = float(np.mean([c[1] for c in centers]))
        spots = []
        for u, v in centers:
            u = float(u) + np.sign(cu - u) * TABLE_SAMPLE_INSET_PX
            v = float(v) + np.sign(cv - v) * TABLE_SAMPLE_INSET_PX
            spots.append((u, v))
        return spots

    # Claude
    def flatten_workspace_depth(self, depth_mm=None):
        """
        Block detection, step 2: remove the table slope from the depth.

        The table is a plane, and in the top-down view the depth of a plane is
        z = a*u + b*v + c. We measure the depth at four spots on the table
        (median of a small window), fit that plane, and subtract it.

        Results:
          self.workspace_flat_mm   : depth minus the plane, re-centered on the
                                     mean corner depth (still in mm)
          self.workspace_height_mm : height above the table in mm.
                                     Positive means closer to the camera.
                                     NaN means no depth reading.
        Returns True on success. Returns False if a table spot has no depth.
        """
        if depth_mm is None:
            depth_mm = self.workspace_depth_mm
        if depth_mm is None:
            return False
        height_px, width_px = depth_mm.shape

        samples = []
        for u, v in self._table_sample_pixels():
            z = self._median_valid(depth_mm, u, v, TABLE_SAMPLE_HALF_WIN)
            if z is None:
                self.table_plane = None
                return False
            samples.append((u, v, z))
        samples = np.asarray(samples, dtype=np.float64)

        design = np.column_stack([samples[:, 0], samples[:, 1], np.ones(4)])
        coef, _, _, _ = np.linalg.lstsq(design, samples[:, 2], rcond=None)
        residual = samples[:, 2] - design @ coef
        self.table_plane_residual_mm = float(np.max(np.abs(residual)))
        mean_corner_depth = float(np.mean(samples[:, 2]))
        self.table_plane = (float(coef[0]), float(coef[1]), float(coef[2]), mean_corner_depth)

        us = np.arange(width_px, dtype=np.float32)[None, :]
        vs = np.arange(height_px, dtype=np.float32)[:, None]
        plane = coef[0] * us + coef[1] * vs + coef[2]

        valid = depth_mm > 0
        flat = np.where(valid, depth_mm - plane + mean_corner_depth, 0.0)
        self.workspace_flat_mm = flat.astype(np.float32)
        self.workspace_height_mm = np.where(
            valid, mean_corner_depth - flat, np.nan
        ).astype(np.float32)
        return True

    @staticmethod
    def _bias_terms(u, v, width, height):
        """Terms of a smooth surface (quadratic in u and v) for the bias fit."""
        un = (np.asarray(u, dtype=np.float64) - width / 2.0) / (width / 2.0)
        vn = (np.asarray(v, dtype=np.float64) - height / 2.0) / (height / 2.0)
        return np.stack([np.ones_like(un), un, vn, un * vn, un ** 2, vn ** 2], axis=-1)

    # Claude
    def fit_depth_bias(self, step_px=4):
        """
        Block detection, step 3: measure how wrong the depth is over the table.

        The extrinsics tell us the true depth of the table along every pixel's
        ray. The camera reports something a bit different, and the error grows
        toward the near edge. We fit the difference (measured minus true) with
        a smooth surface and keep it. Blocks and the arm are rejected as
        outliers, so the fit can run with objects on the board.

        Returns True if the surface was stored in self.depth_bias_surface.
        """
        if not self.camera_calibrated or self.workspace_depth_mm is None:
            return False
        depth = self.workspace_depth_mm
        height_px, width_px = depth.shape
        ml, mr, mt, mb = self._view_margins()

        us = np.arange(ml + BIAS_FIT_INSET_PX, width_px - mr - BIAS_FIT_INSET_PX + 1, step_px)
        vs = np.arange(mt + BIAS_FIT_INSET_PX, height_px - mb - BIAS_FIT_INSET_PX + 1, step_px)
        grid_u, grid_v = np.meshgrid(us, vs)
        measured = depth[grid_v.astype(int), grid_u.astype(int)].ravel().astype(np.float64)
        valid = measured > 0

        x, y = self._workspace_pixel_to_world_xy(grid_u, grid_v)
        rot = self.extrinsic_matrix[:3, :3]
        trans = self.extrinsic_matrix[:3, 3]
        expected = (rot[2, 0] * x + rot[2, 1] * y + trans[2]).ravel()

        diff = measured - expected
        terms = self._bias_terms(grid_u.ravel(), grid_v.ravel(), width_px, height_px)
        if np.count_nonzero(valid) < 200:
            return False

        keep = valid & (np.abs(diff - np.median(diff[valid])) < 25.0)
        coef = None
        for _ in range(5):
            if np.count_nonzero(keep) < 100:
                return False
            coef, _, _, _ = np.linalg.lstsq(terms[keep], diff[keep], rcond=None)
            residual = diff - terms @ coef
            sigma = 1.4826 * np.median(np.abs(residual[keep]))
            keep = valid & (np.abs(residual) < max(2.0, 3.0 * sigma))

        full_u, full_v = np.meshgrid(np.arange(width_px), np.arange(height_px))
        surface = self._bias_terms(full_u, full_v, width_px, height_px) @ coef
        self.depth_bias_coeffs = coef
        self.depth_bias_surface = surface.astype(np.float32)
        return True

    def apply_depth_bias(self, depth_mm):
        """Subtract the fitted bias from a depth image (zeros stay zero)."""
        surface = self.depth_bias_surface
        if surface is None or surface.shape != depth_mm.shape:
            return depth_mm
        return np.where(depth_mm > 0, depth_mm - surface, 0.0).astype(np.float32)

    def _roi_bounds(self, shape):
        """(u0, v0, u1, v1) of the board in the top-down view (the tag center rectangle)."""
        height_px, width_px = shape[:2]
        scale = self._workspace_scale()
        u0 = int(round(DETECT_ROI_INSET_LEFT_MM * scale))
        u1 = int(round(width_px - DETECT_ROI_INSET_RIGHT_MM * scale))
        v0 = int(round(DETECT_ROI_INSET_TOP_MM * scale))
        v1 = int(round(height_px - DETECT_ROI_INSET_BOTTOM_MM * scale))
        return u0, v0, u1, v1

    # Claude
    def _roi_mask(self, shape):
        """255 inside the board (the rectangle between the tag centers)."""
        u0, v0, u1, v1 = self._roi_bounds(shape)
        roi = np.zeros(shape, dtype=np.uint8)
        roi[max(v0, 0):v1 + 1, max(u0, 0):u1 + 1] = 255
        return roi

    def find_block_contours(self):
        """
        Block detection, step 4: keep pixels in the height band, clean them
        with a morphological open (removes specks), and find the outlines.
        Needs workspace_height_mm from step 2. Returns a list of contours.
        """
        height = self.workspace_height_mm
        if height is None:
            return []
        low, high = HEIGHT_BAND_MM
        with np.errstate(invalid="ignore"):
            band = (height >= low) & (height <= high)
        mask = band.astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, self._roi_mask(mask.shape))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        self.block_mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return list(contours)

    @staticmethod
    def _has_second_plateau(heights, top_height, scale):
        """True if, below the top face, there is another flat area (a second
        block top at a different height). A single block's side face is a
        smooth ramp of heights, so it never makes a big peak in the histogram."""
        lower = heights[heights < top_height - TOP_FACE_TOLERANCE_MM]
        if lower.size == 0:
            return False
        edges = np.arange(HEIGHT_BAND_MM[0] - 1.0, top_height + PLATEAU_BIN_MM, PLATEAU_BIN_MM)
        counts, _ = np.histogram(lower, bins=edges)
        return bool(counts.max() >= PLATEAU_MIN_AREA_MM2 * scale * scale)

    def _top_face_contour(self, contour, inside, top_height):
        """Outline of only the flat top of a block (the highest pixels).
        Falls back to the full contour if no clean top face is found."""
        if not REFINE_TO_TOP_FACE:
            return contour
        with np.errstate(invalid="ignore"):
            top = inside & (self.workspace_height_mm >= top_height - TOP_FACE_TOLERANCE_MM)
        top = cv2.morphologyEx(
            top.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        found, _ = cv2.findContours(top, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(found) == 0:
            return contour
        return max(found, key=cv2.contourArea)

    @staticmethod
    def _rect_angle_deg(box):
        """Yaw of a rotated rectangle in the WORLD frame, in [-45, 45) degrees.
        Top-down view: world x points up the image, world y points left."""
        edge = box[1] - box[0]
        angle = np.degrees(np.arctan2(-edge[0], -edge[1]))
        return float((angle + 45.0) % 90.0 - 45.0)

    # Claude
    @staticmethod
    def classify_color(hsv):
        """Name of the color for an OpenCV HSV triple, or "unknown"."""
        hue, sat, val = int(hsv[0]), int(hsv[1]), int(hsv[2])
        if sat < COLOR_MIN_SATURATION or val < COLOR_MIN_VALUE:
            return "unknown"
        for name, ranges in COLOR_HUE_RANGES.items():
            for low, high in ranges:
                if low <= hue <= high:
                    return name
        return "unknown"

    def _block_color(self, rgb_top, face_contour):
        """Median color of the block top (eroded so the edges are left out).
        Returns (color_name, hsv_tuple)."""
        shape = rgb_top.shape[:2]
        face = np.zeros(shape, dtype=np.uint8)
        cv2.drawContours(face, [face_contour], -1, 255, -1)
        core = cv2.erode(face, np.ones((3, 3), np.uint8), iterations=2)
        if np.count_nonzero(core) < 20:
            core = face
        median_rgb = np.median(rgb_top[core > 0], axis=0)
        pixel = np.uint8(np.round(median_rgb)).reshape(1, 1, 3)
        hsv = cv2.cvtColor(pixel, cv2.COLOR_RGB2HSV)[0, 0]
        return self.classify_color(hsv), (int(hsv[0]), int(hsv[1]), int(hsv[2]))

    def block_world_position(self, u_ws, v_ws):
        """
        Block detection, step 7: top-down pixel -> world (x, y, z) in mm.

        Send the pixel back through the inverse homography to the original
        image, read the ORIGINAL depth there (median of a small window), and
        use the same math as image_to_world. If a depth bias was fitted, it is
        removed first. Returns None if there is no valid depth.
        """
        if not self.camera_calibrated:
            return None
        raw_pixel = self.workspace_pixel_to_image(u_ws, v_ws)
        if raw_pixel is None:
            return None
        raw_u, raw_v = float(raw_pixel[0]), float(raw_pixel[1])
        height_px, width_px = self.depth_frame_raw.shape[:2]
        if not (0 <= raw_u < width_px and 0 <= raw_v < height_px):
            return None
        raw_depth = self._median_valid(self.depth_frame_raw, raw_u, raw_v, 2)
        if raw_depth is None:
            return None
        depth_mm = raw_depth * self.depth_scale_mm
        surface = self.depth_bias_surface
        if DEPTH_BIAS_ENABLED and surface is not None:
            iu, iv = int(round(u_ws)), int(round(v_ws))
            if 0 <= iv < surface.shape[0] and 0 <= iu < surface.shape[1]:
                depth_mm -= float(surface[iv, iu])
        camera_point = self.depth_to_camera_point(raw_u, raw_v, depth_mm / self.depth_scale_mm)
        return self.camera_to_world(camera_point)

    # Claude
    def _measure_contour(self, contour, rgb_top, scale):
        """Turn one contour into a BlockDetection (steps 5, 6, 7).
        Returns None for noise, ("rejected", reason, contour) for things that
        are not a single block, or ("ok", BlockDetection)."""
        mm2_per_px2 = 1.0 / (scale * scale)
        if cv2.contourArea(contour) * mm2_per_px2 < MIN_BLOCK_AREA_MM2:
            return None
        if cv2.contourArea(contour) * mm2_per_px2 > MAX_CONTOUR_AREA_MM2:
            return ("rejected", "too big", contour)

        height = self.workspace_height_mm
        filled = np.zeros(height.shape, dtype=np.uint8)
        cv2.drawContours(filled, [contour], -1, 255, -1)
        inside = (filled > 0) & np.isfinite(height)
        if np.count_nonzero(inside) < 10:
            return None
        heights = height[inside]

        top_height = float(np.percentile(heights, 90))
        face = self._top_face_contour(contour, inside, top_height)
        face_area = cv2.contourArea(face) * mm2_per_px2
        if face_area < MIN_BLOCK_AREA_MM2:
            return None
        if face_area > MAX_BLOCK_AREA_MM2:
            return ("rejected", "too big (merged or arm)", contour)
        if CHECK_TOUCHING_OTHER_HEIGHT and REFINE_TO_TOP_FACE and self._has_second_plateau(heights, top_height, scale):
            return ("rejected", "touching a block of other height", contour)

        rect = cv2.minAreaRect(face)
        (center_u, center_v), (rect_w, rect_h), _ = rect
        w_mm, h_mm = rect_w / scale, rect_h / scale
        if min(w_mm, h_mm) < 1.0:
            return None
        if max(w_mm, h_mm) / min(w_mm, h_mm) > MAX_ASPECT_RATIO:
            return ("rejected", "not square (merged?)", contour)
        fill = cv2.contourArea(face) / max(rect_w * rect_h, 1.0)
        if fill < MIN_FILL_RATIO:
            return ("rejected", f"not a block shape (fill {fill:.2f})", contour)
        side_mm = 0.5 * (w_mm + h_mm)
        large = side_mm >= SIZE_SPLIT_MM
        unit_mm = LARGE_BLOCK_MM if large else SMALL_BLOCK_MM
        box = cv2.boxPoints(rect)
        angle = self._rect_angle_deg(box)

        min_pixels = LEVEL_MIN_FRACTION * (unit_mm * scale) ** 2
        levels = 1
        for level in range(2, MAX_STACK_LEVELS + 1):
            if np.count_nonzero(heights >= (level - 0.5) * unit_mm) >= min_pixels:
                levels = level

        color, hsv = self._block_color(rgb_top, face)

        world = self.block_world_position(center_u, center_v)

        return ("ok", BlockDetection(
            color=color,
            size_name="large" if large else "small",
            size_mm=unit_mm,
            side_mm=float(side_mm),
            angle_deg=angle,
            levels=levels,
            center_px=(float(center_u), float(center_v)),
            world_xyz=world,
            hsv=hsv,
            area_mm2=float(face_area),
            box=box,
            contour=contour,
        ))

    def detect_blocks(self):
        """
        Run the whole block detector on the current frame.
        Call it after update_workspace_frame() and update_workspace_depth().

        Fills self.blocks (list of BlockDetection) and self.rejected_blocks
        (things found in the height band that are not one block), updates the
        detection rate, and draws the result on self.blocks_frame and on the
        Workspace view (self.workspace_frame).
        Returns True if the detector could run on this frame.
        """
        ok = self._run_detector()
        if self.workspace_homography is None:
            return False

        self._update_tracks(self.blocks if ok else [])

        width_px, height_px = self._workspace_size()
        expected_shape = (height_px, width_px, 3)
        targets = [self.blocks_frame]
        if DRAW_BLOCKS_ON_WORKSPACE:
            targets.append(self.workspace_frame)
        for image in targets:
            if image is not None and image.shape == expected_shape:
                self._draw_overlay(image)
        self.blocks_published = list(self.blocks) 
        self.detect_count += 1                       
        return ok


    def _run_detector(self):
        """Steps 1 to 7 on the current frame, without drawing and without the rate."""
        self.blocks = []
        self.rejected_blocks = []
        self.block_mask = None

        depth = self.workspace_depth_mm
        if depth is None or self.workspace_homography is None:
            return False

        if DEPTH_BIAS_ENABLED and self.camera_calibrated:
            if self.depth_bias_surface is None:
                self.fit_depth_bias()
            depth = self.apply_depth_bias(depth)

        width_px, height_px = self._workspace_size()
        rgb_top = cv2.warpPerspective(
            self.video_frame, self.workspace_homography, (width_px, height_px)
        )
        scale = self._workspace_scale()
        self.blocks_frame = rgb_top.copy()
        self._draw_table_samples(self.blocks_frame)

        if not self.flatten_workspace_depth(depth):
            self._table_problem("a table sample spot has no depth reading")
            return False
        if self.table_plane_residual_mm > TABLE_PLANE_MAX_RESIDUAL_MM:
            self._table_problem(
                f"table samples disagree by {self.table_plane_residual_mm:.0f} mm, "
                "is something on a cyan spot?")
            return False
        self._table_problem(None)

        contours = self.find_block_contours()

        blocks, rejected = [], []
        for contour in contours:
            result = self._measure_contour(contour, rgb_top, scale)
            if result is None:
                continue
            if result[0] == "ok":
                blocks.append(result[1])
            else:
                rejected.append((result[1], result[2]))
        self.blocks = blocks
        self.rejected_blocks = rejected
        return True

    def _draw_table_samples(self, image):
        """Mark the four spots used to measure the table (keep them clear!)."""
        for u, v in self._table_sample_pixels():
            cv2.circle(image, (int(round(u)), int(round(v))), 8, (0, 255, 255), 1)

    def _table_problem(self, message):
        """Tell the user why the detector gave no answer (None = all fine).
        Printed once per problem, and written on the Blocks and Workspace views."""
        if message is None:
            self._table_problem_text = None
            return
        if getattr(self, "_table_problem_text", None) != message:
            print(f"Block detector: {message}")
        self._table_problem_text = message
        for image in (self.blocks_frame, self.workspace_frame):
            if image is not None and image.shape == self.blocks_frame.shape:
                self._put_label(image, ["No blocks: " + message[:40], message[40:90]], 8, 80)

    @staticmethod
    def _put_label(image, lines, x, y_anchor):
        """Draw text lines just above y_anchor (below it if there is no room)."""
        height_px, width_px = image.shape[:2]
        line_h = 13
        y = y_anchor - 6 - (len(lines) - 1) * line_h
        if y < 12:
            y = y_anchor + 22
        x = int(min(max(x, 2), width_px - 130))
        for i, text in enumerate(lines):
            Camera._put_text(image, text, (x, y + i * line_h),
                             fg=(255, 255, 255), halo=(0, 0, 0))

    @staticmethod
    def _text_size(text, scale=0.4):
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        return width, height

    @staticmethod
    def _put_text(image, text, org, scale=0.4, fg=(0, 0, 0), halo=(255, 255, 255)):
        """Text with a one pixel outline (default: black text, white outline), so it
        reads on any background. The outline is the same thin text drawn shifted in
        8 directions. A thicker outline would be spaced differently in some OpenCV
        versions and would not line up with the text."""
        org = (int(org[0]), int(org[1]))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    cv2.putText(image, text, (org[0] + dx, org[1] + dy),
                                cv2.FONT_HERSHEY_SIMPLEX, scale, halo, 1, cv2.LINE_AA)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)

    def _block_label_lines(self, block):
        """The two text lines under a block:
        "red large 98%"  and  "(x, y, z, angle)" with x, y, z in mm and angle in degrees."""
        name = f"{block.color} {block.size_name}"
        if block.levels > 1:
            name += f" x{block.levels}"
        if block.detection_rate is not None:
            name += f"  {block.detection_rate:.0f}%"
        angle = int(round(block.angle_deg))
        if block.world_xyz is not None:
            wx, wy, wz = (int(round(float(v))) for v in block.world_xyz)
            position = f"({wx}, {wy}, {wz}, {angle})"
        else:
            position = f"(no depth, {angle})"
        return [name, position]

    def _draw_overlay(self, image):
        """
        Draw the detector result on a top-down RGB image:
          red rectangle     : the area where blocks are searched
          green box         : axis-aligned box around each block
          magenta rectangle : the rotated rectangle (size and angle)
          text under block  : color, size, detection rate, then (x, y, z, angle)
          gray outline      : something in the height band that is not one block
          top left          : number of blocks and the overall detection rate
        """
        height_px, width_px = image.shape[:2]
        u0, v0, u1, v1 = self._roi_bounds(image.shape)
        cv2.rectangle(image, (u0, v0), (u1, v1), (255, 0, 0), 1)

        for reason, contour in self.rejected_blocks:
            cv2.drawContours(image, [contour], -1, (160, 160, 160), 1)
            x, y, _, _ = cv2.boundingRect(contour)
            self._put_label(image, [reason], x, y)

        pad, line_h = 4, 13
        for block in self.blocks:
            box = np.round(block.box).astype(np.int32)
            x, y, box_w, box_h = cv2.boundingRect(box)
            cv2.rectangle(image, (x - pad, y - pad), (x + box_w + pad, y + box_h + pad),
                          (0, 255, 0), 1)
            cv2.polylines(image, [box], True, (255, 0, 255), 2)

            lines = self._block_label_lines(block)
            first_baseline = y + box_h + pad + 12
            if first_baseline + line_h * (len(lines) - 1) > height_px - 3:
                first_baseline = y - pad - 6 - line_h * (len(lines) - 1)
            center_x = x + box_w / 2.0
            for i, text in enumerate(lines):
                text_w, _ = self._text_size(text)
                text_x = min(max(center_x - text_w / 2.0, 2), width_px - text_w - 2)
                self._put_text(image, text, (text_x, first_baseline + i * line_h))

        found = f"Blocks found: {len(self.blocks)}"
        if EXPECTED_BLOCK_COUNT is not None:
            found += f" of {EXPECTED_BLOCK_COUNT}"
        if self.detection_rate is None:
            rate = "Detection rate: -- (collecting frames)"
        else:
            rate = (f"Detection rate: {self.detection_rate:.0f}% "
                    f"(last {DETECTION_RATE_WINDOW} frames)")
        self._put_text(image, found, (8, 16))
        self._put_text(image, rate, (8, 30))

    def reset_detection_rate(self):
        """Forget all tracked blocks. Call this when you start a new measurement."""
        self._tracks = {}
        self._next_track_id = 1
        self.detection_rate = None

    # Claude
    def _update_tracks(self, blocks):
        """
        Keep one record per block on the board and count the frames in which it
        was found. A detection within TRACK_MATCH_MM of a known block is that
        block. A known block with no detection gets a "missed" for this frame.

        Sets block.track_id and block.detection_rate on every detection, and
        self.detection_rate (mean over all known blocks with enough frames).

        Limits: a block that was never found has no record, so it is not
        counted (use EXPECTED_BLOCK_COUNT to see that). A block you take off
        the board is forgotten after TRACK_DROP_FRAMES missed frames in a row.
        """
        tracks = self._tracks
        positions = [self._workspace_pixel_to_world_xy(b.center_px[0], b.center_px[1])
                     for b in blocks]

        pairs = []
        for index, (bx, by) in enumerate(positions):
            for track_id, track in tracks.items():
                distance = float(np.hypot(bx - track["x"], by - track["y"]))
                if distance <= TRACK_MATCH_MM:
                    pairs.append((distance, index, track_id))
        pairs.sort()

        seen_blocks, seen_tracks = set(), set()
        for _, index, track_id in pairs:
            if index in seen_blocks or track_id in seen_tracks:
                continue
            seen_blocks.add(index)
            seen_tracks.add(track_id)
            track = tracks[track_id]
            track["x"], track["y"] = float(positions[index][0]), float(positions[index][1])
            track["history"].append(True)
            track["missed_in_row"] = 0
            blocks[index].track_id = track_id

        for index, block in enumerate(blocks):
            if index in seen_blocks:
                continue
            track_id = self._next_track_id
            self._next_track_id += 1
            tracks[track_id] = {
                "x": float(positions[index][0]), "y": float(positions[index][1]),
                "history": deque([True], maxlen=DETECTION_RATE_WINDOW),
                "missed_in_row": 0,
            }
            seen_tracks.add(track_id)
            block.track_id = track_id

        for track_id in list(tracks):
            if track_id in seen_tracks:
                continue
            track = tracks[track_id]
            track["history"].append(False)
            track["missed_in_row"] += 1
            if track["missed_in_row"] >= TRACK_DROP_FRAMES:
                del tracks[track_id]

        rates = []
        for track in tracks.values():
            history = track["history"]
            if len(history) >= DETECTION_RATE_MIN_FRAMES:
                track["rate"] = 100.0 * sum(history) / len(history)
                rates.append(track["rate"])
            else:
                track["rate"] = None
        for block in blocks:
            block.detection_rate = tracks[block.track_id]["rate"]
        self.detection_rate = float(np.mean(rates)) if rates else None

    @staticmethod
    def _array_preview(values, low, high):
        """Color picture of a float image. NaN and zero are black."""
        out = np.zeros(values.shape + (3,), dtype=np.uint8)
        with np.errstate(invalid="ignore"):
            valid = np.isfinite(values) & (values != 0)
        scaled = np.clip((np.nan_to_num(values) - low) / max(high - low, 1e-6) * 255.0, 0, 255)
        color = cv2.cvtColor(
            cv2.applyColorMap(scaled.astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
        )
        out[valid] = color[valid]
        return out

    def detector_debug_images(self):
        """Every intermediate picture of the detector, as {name: RGB image}.
        Most detector bugs are visible in one of these."""
        images = {}
        if self.workspace_depth_mm is not None:
            images["1 warped depth"] = self.workspace_depth_preview()
        if self.workspace_flat_mm is not None and self.table_plane is not None:
            mean_depth = self.table_plane[3]
            images["2 flattened depth"] = self._array_preview(
                self.workspace_flat_mm, mean_depth - 140.0, mean_depth + 20.0)
            images["3 height above table"] = self._array_preview(
                self.workspace_height_mm, -10.0, 60.0)
        if self.depth_bias_surface is not None:
            images["4 depth bias (mm)"] = self._array_preview(
                self.depth_bias_surface, 0.0, 15.0)
        if self.block_mask is not None:
            images["5 mask"] = cv2.cvtColor(self.block_mask, cv2.COLOR_GRAY2RGB)
        if self.blocks_frame is not None:
            images["6 result"] = self.blocks_frame
        return images

    @staticmethod
    def _view_world_ranges(step=50.0):
        """World x and y ranges (mm) that the whole Workspace view covers, on the grid step."""
        xs = [p[0] for p in TAG_WORLD_POINTS.values()]
        ys = [p[1] for p in TAG_WORLD_POINTS.values()]
        ml, mr, mt, mb = Camera._view_margins()
        x_lo = np.ceil((min(xs) - mb) / step) * step
        x_hi = np.floor((max(xs) + mt) / step) * step
        y_lo = np.ceil((min(ys) - mr) / step) * step
        y_hi = np.floor((max(ys) + ml) / step) * step
        return (x_lo, x_hi), (y_lo, y_hi)

    def draw_workspace_grid(self, x_range=None, y_range=None, step=50.0):
        """Overlay projected grid intersections on the top-down workspace view."""
        if not self.camera_calibrated or self.workspace_homography is None:
            return

        auto_x, auto_y = self._view_world_ranges(step)
        x_range = auto_x if x_range is None else x_range
        y_range = auto_y if y_range is None else y_range
        xs = np.arange(x_range[0], x_range[1] + 1e-6, step)
        ys = np.arange(y_range[0], y_range[1] + 1e-6, step)
        grid = np.array([[x, y, 0.0] for x in xs for y in ys], dtype=np.float64)

        uv = self.world_to_image(grid)
        uv = uv[~np.isnan(uv[:, 0])]
        if len(uv) == 0:
            return

        ws = cv2.perspectiveTransform(
            uv.reshape(-1, 1, 2).astype(np.float32),
            self.workspace_homography,
        ).reshape(-1, 2)

        u0, v0, u1, v1 = self._roi_bounds(self.workspace_frame.shape)
        for u, v in ws:
            if u0 <= u <= u1 and v0 <= v <= v1:
                cv2.drawMarker(self.workspace_frame, (int(round(u)), int(round(v))),
                            (255, 0, 255), cv2.MARKER_CROSS, 12, 1)

    def _to_qimage(self, frame):
        """Convert a NumPy RGB image into a Qt image for display."""
        try:
            h, w = frame.shape[:2]
            return QImage(frame.data, w, h, frame.strides[0], QImage.Format_RGB888).copy()
        except Exception:
            return None


class VideoThread(QThread):
    """Polls the RealSense pipeline at ~30 Hz and emits Qt signals for the GUI."""

    updateFrame = pyqtSignal(QImage, QImage, QImage, QImage)

    def __init__(self, camera, parent=None):
        QThread.__init__(self, parent=parent)
        self.camera = camera
        self._running = True
        self._frame_counter = 0

    def stop(self):
        self._running = False

    def run(self):
        if not self.camera.camera_connected:
            while self._running:
                time.sleep(0.5)
            return

        while self._running:
            start = time.time()

            try:
                frames = self.camera.pipeline.wait_for_frames(timeout_ms=100)
            except RuntimeError:
                if not self._running:
                    break
                continue

            aligned = self.camera.align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            depth_frame = self.camera.spatial_filter.process(depth_frame)
            depth_frame = self.camera.temporal_filter.process(depth_frame)
            depth_frame = self.camera.hole_filling.process(depth_frame)

            bgr = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data())

            self.camera.video_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.camera.depth_frame_raw = depth
            self.camera.colorize_depth_frame()

            if self._frame_counter % self.camera.tag_detect_interval == 0:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                self.camera.tag_detections = self.camera.tag_detector.detect(gray)
            self._frame_counter += 1

            self.camera.draw_tags_in_rgb_image()
            self.camera.update_workspace_frame()
            self.camera.update_workspace_depth()
            try:
                self.camera.detect_blocks()
            except Exception as exc:
                if not self.camera._detector_error_shown:
                    print(f"Block detector error: {exc!r}")
                    self.camera._detector_error_shown = True

            rgb_qt = self.camera._to_qimage(self.camera.video_frame)
            depth_qt = self.camera._to_qimage(self.camera.depth_frame_rgb)
            tag_qt   = self.camera._to_qimage(self.camera.tag_image_frame)
            workspace_qt = self.camera._to_qimage(self.camera.workspace_frame)

            if rgb_qt and depth_qt and tag_qt and workspace_qt:
                self.updateFrame.emit(rgb_qt, depth_qt, tag_qt, workspace_qt)

            elapsed = time.time() - start
            time.sleep(max(0.0, 1 / 30 - elapsed))


if __name__ == '__main__':
    import sys

    from PyQt5.QtCore import Qt, pyqtSlot
    from PyQt5.QtGui import QPixmap
    from PyQt5.QtWidgets import QApplication, QLabel

    app = QApplication(sys.argv)
    camera = Camera()
    print(f"Intrinsic matrix:\n{camera.intrinsic_matrix}")

    wins = {}
    for title in ("RGB", "Depth", "Tags", "Workspace"):
        label = QLabel(title)
        label.setWindowTitle(title)
        label.setAlignment(Qt.AlignCenter)
        label.resize(640, 360)
        label.show()
        wins[title] = label

    @pyqtSlot(QImage, QImage, QImage, QImage)
    def on_frame(rgb, depth, tags, workspace):
        for label, image in zip(wins.values(), (rgb, depth, tags, workspace)):
            label.setPixmap(
                QPixmap.fromImage(image).scaled(
                    label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

    from PyQt5.QtCore import QTimer
    blocks_label = QLabel("Blocks")
    blocks_label.setWindowTitle("Blocks")
    blocks_label.setAlignment(Qt.AlignCenter)
    blocks_label.resize(700, 400)
    blocks_label.show()

    def show_blocks():
        image = camera._to_qimage(camera.blocks_frame)
        if image is not None:
            blocks_label.setPixmap(QPixmap.fromImage(image))

    blocks_timer = QTimer()
    blocks_timer.timeout.connect(show_blocks)
    blocks_timer.start(100)

    thread = VideoThread(camera)
    thread.updateFrame.connect(on_frame)
    thread.start()

    result = app.exec_()
    thread.stop()
    thread.wait(500)
    camera.stop()
    sys.exit(result)