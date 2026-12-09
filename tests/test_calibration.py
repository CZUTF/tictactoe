"""Tests for calibration math, tilted table plane, shifted/rotated boards, and safety bounds."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from backend.calibration import (
    BoardMapper,
    WorkspaceSafetyError,
    build_o_strokes,
    build_win_line_strokes,
    build_x_strokes,
    compute_calibration,
)
from backend.config import ARUCO_CENTERS_MM, ARUCO_CORNERS_MM, CalibrationData, cell_center_mm


def _make_perspective_cam_project(h_table_to_img: np.ndarray):
    def project_xy(pts_xy_m: np.ndarray) -> np.ndarray:
        pts = pts_xy_m.reshape(-1, 1, 2).astype(np.float64)
        out = cv2.perspectiveTransform(pts, h_table_to_img)
        return out.reshape(-1, 2)
    return project_xy


def test_calibration_and_shifted_rotated_board_accuracy() -> None:
    # True tilted table plane: Z = 0.01*X - 0.02*Y + 0.05
    a_true, b_true, c_true = 0.01, -0.02, 0.05

    def table_z(x_m: float, y_m: float) -> float:
        return a_true * x_m + b_true * y_m + c_true

    # Initial calibration placement on table (meters)
    base_x, base_y = 0.25, -0.20
    cal_svg_to_table = np.array(
        [
            [0.001, 0.0, base_x],
            [0.0, 0.001, base_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Perspective camera homography mapping table XY (m) -> image pixels
    src_table = np.array([[0.15, -0.30], [0.55, -0.30], [0.55, 0.05], [0.15, 0.05]], dtype=np.float64)
    dst_img = np.array([[100.0, 70.0], [740.0, 85.0], [770.0, 420.0], [80.0, 405.0]], dtype=np.float64)
    h_table_to_img, _ = cv2.findHomography(src_table, dst_img, method=0)
    project = _make_perspective_cam_project(h_table_to_img)

    # Generate 16 undistorted pixel corners at calibration pose + 4 touch poses
    cal_aruco_corners_px: dict[int, np.ndarray] = {}
    touch_poses: dict[int, list[float]] = {}
    for mid in range(4):
        corners_mm = np.asarray(ARUCO_CORNERS_MM[mid], dtype=np.float64)
        corners_xy_m = cv2.perspectiveTransform(corners_mm.reshape(-1, 1, 2), cal_svg_to_table).reshape(-1, 2)
        cal_aruco_corners_px[mid] = project(corners_xy_m)

        cx_mm, cy_mm = ARUCO_CENTERS_MM[mid]
        tx_m = base_x + cx_mm * 0.001
        ty_m = base_y + cy_mm * 0.001
        tz_m = table_z(tx_m, ty_m)
        touch_poses[mid] = [tx_m, ty_m, tz_m, 2.221, -2.221, 0.0]

    res = compute_calibration(cal_aruco_corners_px, touch_poses)
    assert res["calibration_error_mm"] < 0.05
    assert res["table_plane_residual_mm"] < 0.05
    assert res["orientation_diff_deg"] < 0.01

    cal_data = CalibrationData(
        look_joints=[0.0, -1.5, 1.3, -1.3, -1.5, 0.0],
        look_tcp_pose=[0.35, -0.12, 0.45, 2.221, -2.221, 0.0],
        draw_orientation=res["draw_orientation"],
        homography_img_to_table_xy=res["homography_img_to_table_xy"],
        table_plane_abc=res["table_plane_abc"],
        workspace_bounds_xy=res["workspace_bounds_xy"],
    )

    # Now shift (+45 mm, -30 mm) AND rotate (+27 deg) the A5 paper on the table!
    ang = math.radians(27.0)
    cos_a, sin_a = math.cos(ang), math.sin(ang)
    rot_svg_to_table = np.array(
        [
            [0.001 * cos_a, -0.001 * sin_a, base_x + 0.045],
            [0.001 * sin_a, 0.001 * cos_a, base_y - 0.030],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    svg_16 = np.asarray([pt for mid in range(4) for pt in ARUCO_CORNERS_MM[mid]], dtype=np.float64)
    live_xy_16 = cv2.perspectiveTransform(svg_16.reshape(-1, 1, 2), rot_svg_to_table).reshape(-1, 2)
    live_img_16 = project(live_xy_16)
    h_svg_to_img_live, _ = cv2.findHomography(svg_16, live_img_16, method=0)

    mapper = BoardMapper(cal_data, h_svg_to_img_live)

    # Check every cell center A1..C3 matches exact 3D ground truth within < 0.2 mm
    for r in range(3):
        for c in range(3):
            sx, sy = cell_center_mm(r, c)
            gt_xy = cv2.perspectiveTransform(
                np.array([[[sx, sy]]], dtype=np.float64), rot_svg_to_table
            )[0, 0]
            gt_z = table_z(float(gt_xy[0]), float(gt_xy[1])) - 0.002  # with -2 mm pen offset
            px, py, pz = mapper.svg_mm_to_robot_xyz(sx, sy, z_offset_mm=-2.0)
            err_mm = math.sqrt((px - gt_xy[0]) ** 2 + (py - gt_xy[1]) ** 2 + (pz - gt_z) ** 2) * 1000.0
            assert err_mm < 0.2

    # Check workspace safety bounds reject far-away coordinates
    with pytest.raises(WorkspaceSafetyError):
        mapper.svg_mm_to_robot_xyz(1000.0, 1000.0, z_offset_mm=0.0)
    with pytest.raises(WorkspaceSafetyError):
        mapper.svg_mm_to_robot_xyz(105.0, 74.0, z_offset_mm=-50.0)


def test_stroke_builders() -> None:
    xs = build_x_strokes(1, 1, radius_mm=11.5)
    assert len(xs) == 2 and len(xs[0]) == 2 and len(xs[1]) == 2

    os = build_o_strokes(0, 2, radius_mm=11.5, segments=28, overlap_deg=12.0)
    assert len(os) == 1 and len(os[0]) >= 28

    ws = build_win_line_strokes((0, 4, 8), overshoot_mm=14.0)
    assert len(ws) == 1 and len(ws[0]) == 2
