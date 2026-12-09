"""Calibration math, table-plane fitting, homography mapping, and stroke trajectories."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from backend.config import (
    ARUCO_CENTERS_MM,
    ARUCO_CORNERS_MM,
    CalibrationData,
    cell_center_mm,
)
from backend.game_ai import idx_to_rc


class CalibrationError(ValueError):
    """Raised when calibration inputs are incomplete or geometrically invalid."""


class WorkspaceSafetyError(RuntimeError):
    """Raised when a target pose falls outside safe calibrated workspace bounds."""


def _rodrigues_angle_deg(rvec_a: list[float], rvec_b: list[float]) -> float:
    ra, _ = cv2.Rodrigues(np.asarray(rvec_a, dtype=np.float64))
    rb, _ = cv2.Rodrigues(np.asarray(rvec_b, dtype=np.float64))
    trace = float(np.trace(ra.T @ rb))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(cos_theta))


def compute_calibration(
    cal_aruco_corners_px: dict[int | str, Any],
    touch_poses: dict[int | str, list[float]],
) -> dict[str, Any]:
    """Compute planar homography, table plane Z(X,Y), and validation metrics.

    Args:
        cal_aruco_corners_px: Dict mapping marker ID (0..3) -> 4x2 undistorted pixel corners.
        touch_poses: Dict mapping marker ID (0..3) -> 6D UR TCP pose [X, Y, Z, Rx, Ry, Rz].

    Returns:
        Dictionary with homography, table plane coefficients, orientation, bounds, and errors.
    """
    corners_by_id: dict[int, np.ndarray] = {}
    touches_by_id: dict[int, np.ndarray] = {}

    for mid in (0, 1, 2, 3):
        c_raw = cal_aruco_corners_px.get(mid, cal_aruco_corners_px.get(str(mid)))
        t_raw = touch_poses.get(mid, touch_poses.get(str(mid)))
        if c_raw is None:
            raise CalibrationError(f"Chybí obrazové rohy ArUco markeru ID {mid}.")
        if t_raw is None or len(t_raw) != 6:
            raise CalibrationError(f"Chybí nebo je neplatná doteková pozice pro ID {mid}.")
        c_arr = np.asarray(c_raw, dtype=np.float64).reshape(4, 2)
        t_arr = np.asarray(t_raw, dtype=np.float64).reshape(6)
        corners_by_id[mid] = c_arr
        touches_by_id[mid] = t_arr

    # 1. Pairwise distance accuracy check against exact SVG distances (in mm)
    pair_errors_mm: dict[str, float] = {}
    for i in range(4):
        for j in range(i + 1, 4):
            svg_dist = math.hypot(
                ARUCO_CENTERS_MM[i][0] - ARUCO_CENTERS_MM[j][0],
                ARUCO_CENTERS_MM[i][1] - ARUCO_CENTERS_MM[j][1],
            )
            robot_dist_mm = float(np.linalg.norm(touches_by_id[i][:3] - touches_by_id[j][:3]) * 1000.0)
            pair_errors_mm[f"{i}-{j}"] = abs(robot_dist_mm - svg_dist)
    max_distance_error_mm = float(max(pair_errors_mm.values()))

    # 2. Orientation consistency across the 4 touch poses
    ref_rvec = touches_by_id[0][3:6].tolist()
    orientation_diffs = [
        _rodrigues_angle_deg(ref_rvec, touches_by_id[mid][3:6].tolist())
        for mid in (1, 2, 3)
    ]
    max_orientation_diff_deg = float(max(orientation_diffs))

    # 3. Least-squares table plane fit: Z = a*X + b*Y + c (meters)
    xy_ones = np.array(
        [[touches_by_id[mid][0], touches_by_id[mid][1], 1.0] for mid in range(4)],
        dtype=np.float64,
    )
    z_vals = np.array([touches_by_id[mid][2] for mid in range(4)], dtype=np.float64)
    abc, _, _, _ = np.linalg.lstsq(xy_ones, z_vals, rcond=None)
    residuals_mm = np.abs(xy_ones @ abc - z_vals) * 1000.0
    plane_residual_mm = float(np.max(residuals_mm))

    # 4. Homography H_svg_to_img_cal using all 16 ArUco corner points
    svg_16: list[tuple[float, float]] = []
    img_16: list[np.ndarray] = []
    for mid in range(4):
        svg_16.extend(ARUCO_CORNERS_MM[mid])
        img_16.append(corners_by_id[mid])
    svg_16_arr = np.asarray(svg_16, dtype=np.float64)
    img_16_arr = np.vstack(img_16)

    h_svg_to_img_cal, _ = cv2.findHomography(svg_16_arr, img_16_arr, method=0)
    if h_svg_to_img_cal is None or abs(np.linalg.det(h_svg_to_img_cal)) < 1e-12:
        raise CalibrationError("Nepodařilo se spočítat rovinnou homografii z obrazových rohů ArUco.")

    # 5. Homography H_svg_to_table_xy from 4 SVG centers -> 4 touched robot (X, Y)
    svg_centers = np.asarray([ARUCO_CENTERS_MM[mid] for mid in range(4)], dtype=np.float64)
    table_xy = np.asarray([touches_by_id[mid][:2] for mid in range(4)], dtype=np.float64)
    h_svg_to_table_xy, _ = cv2.findHomography(svg_centers, table_xy, method=0)
    if h_svg_to_table_xy is None or abs(np.linalg.det(h_svg_to_table_xy)) < 1e-14:
        raise CalibrationError("Dotekové body robota jsou kolineární nebo neplatné.")

    h_img_to_table_xy = h_svg_to_table_xy @ np.linalg.inv(h_svg_to_img_cal)
    if abs(h_img_to_table_xy[2, 2]) > 1e-12:
        h_img_to_table_xy = h_img_to_table_xy / h_img_to_table_xy[2, 2]

    # 6. Safe workspace bounds around calibrated touch area
    xs = [float(touches_by_id[mid][0]) for mid in range(4)]
    ys = [float(touches_by_id[mid][1]) for mid in range(4)]
    zs = [float(touches_by_id[mid][2]) for mid in range(4)]
    margin_xy_m = 0.25
    workspace_bounds_xy = {
        "x_min": min(xs) - margin_xy_m,
        "x_max": max(xs) + margin_xy_m,
        "y_min": min(ys) - margin_xy_m,
        "y_max": max(ys) + margin_xy_m,
        "z_min": min(zs) - 0.015,
        "z_max": max(zs) + 0.65,
    }

    return {
        "homography_img_to_table_xy": h_img_to_table_xy.tolist(),
        "table_plane_abc": [float(v) for v in abc],
        "draw_orientation": [float(v) for v in ref_rvec],
        "calibration_error_mm": max_distance_error_mm,
        "table_plane_residual_mm": plane_residual_mm,
        "orientation_diff_deg": max_orientation_diff_deg,
        "pair_errors_mm": pair_errors_mm,
        "workspace_bounds_xy": workspace_bounds_xy,
    }


class BoardMapper:
    """Maps live SVG board coordinates (mm) to safe 6D UR TCP poses."""

    def __init__(self, calibration: CalibrationData, h_svg_to_img_live: np.ndarray) -> None:
        if not calibration.is_calibrated:
            raise CalibrationError("Robot není zkalibrovaný.")
        h_img_to_table = np.asarray(calibration.homography_img_to_table_xy, dtype=np.float64)
        h_live = np.asarray(h_svg_to_img_live, dtype=np.float64)
        self.h_svg_to_table_xy = h_img_to_table @ h_live
        if abs(self.h_svg_to_table_xy[2, 2]) > 1e-12:
            self.h_svg_to_table_xy = self.h_svg_to_table_xy / self.h_svg_to_table_xy[2, 2]
        self.plane_abc = tuple(float(v) for v in calibration.table_plane_abc)  # type: ignore[arg-type]
        self.draw_orientation = [float(v) for v in calibration.draw_orientation]  # type: ignore[union-attr]
        self.bounds = dict(calibration.workspace_bounds_xy or {})

    def svg_mm_to_robot_xyz(
        self,
        x_mm: float,
        y_mm: float,
        z_offset_mm: float = 0.0,
        enforce_bounds: bool = True,
    ) -> tuple[float, float, float]:
        pt = np.array([x_mm, y_mm, 1.0], dtype=np.float64)
        mapped = self.h_svg_to_table_xy @ pt
        if abs(mapped[2]) < 1e-12:
            raise WorkspaceSafetyError("Homografie vrátila dělení nulou.")
        x_m = float(mapped[0] / mapped[2])
        y_m = float(mapped[1] / mapped[2])
        a, b, c = self.plane_abc
        z_m = float(a * x_m + b * y_m + c + (z_offset_mm / 1000.0))

        if enforce_bounds and self.bounds:
            if not (self.bounds["x_min"] <= x_m <= self.bounds["x_max"]):
                raise WorkspaceSafetyError(
                    f"Cílová souřadnice X={x_m:.3f} m je mimo bezpečný rozsah "
                    f"[{self.bounds['x_min']:.3f}, {self.bounds['x_max']:.3f}]."
                )
            if not (self.bounds["y_min"] <= y_m <= self.bounds["y_max"]):
                raise WorkspaceSafetyError(
                    f"Cílová souřadnice Y={y_m:.3f} m je mimo bezpečný rozsah "
                    f"[{self.bounds['y_min']:.3f}, {self.bounds['y_max']:.3f}]."
                )
            if not (self.bounds["z_min"] <= z_m <= self.bounds["z_max"]):
                raise WorkspaceSafetyError(
                    f"Cílová souřadnice Z={z_m:.3f} m je mimo bezpečný rozsah "
                    f"[{self.bounds['z_min']:.3f}, {self.bounds['z_max']:.3f}]."
                )
        return (x_m, y_m, z_m)

    def svg_mm_to_pose(
        self,
        x_mm: float,
        y_mm: float,
        z_offset_mm: float = 0.0,
        enforce_bounds: bool = True,
    ) -> list[float]:
        x_m, y_m, z_m = self.svg_mm_to_robot_xyz(
            x_mm, y_mm, z_offset_mm=z_offset_mm, enforce_bounds=enforce_bounds
        )
        return [x_m, y_m, z_m, *self.draw_orientation]


def build_x_strokes(row: int, col: int, radius_mm: float = 11.5) -> list[list[tuple[float, float]]]:
    """Return 2 diagonal strokes in SVG mm for drawing 'X' in cell (row, col)."""
    cx, cy = cell_center_mm(row, col)
    r = float(radius_mm)
    return [
        [(cx - r, cy - r), (cx + r, cy + r)],
        [(cx + r, cy - r), (cx - r, cy + r)],
    ]


def build_o_strokes(
    row: int,
    col: int,
    radius_mm: float = 11.5,
    segments: int = 28,
    overlap_deg: float = 12.0,
) -> list[list[tuple[float, float]]]:
    """Return 1 closed circular stroke in SVG mm for drawing 'O' in cell (row, col)."""
    cx, cy = cell_center_mm(row, col)
    r = float(radius_mm)
    pts: list[tuple[float, float]] = []
    total_deg = 360.0 + float(overlap_deg)
    steps = max(16, int(round(segments * total_deg / 360.0)))
    for i in range(steps + 1):
        theta = math.radians(-90.0 + (total_deg * i) / steps)
        pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
    return [pts]


def build_symbol_strokes(
    cell_idx: int,
    symbol: str,
    radius_mm: float = 11.5,
) -> list[list[tuple[float, float]]]:
    """Build SVG mm strokes for 'X' or 'O' at board cell index (0..8)."""
    row, col = idx_to_rc(cell_idx)
    if symbol == "X":
        return build_x_strokes(row, col, radius_mm=radius_mm)
    if symbol == "O":
        return build_o_strokes(row, col, radius_mm=radius_mm)
    raise ValueError(f"Neplatný symbol: {symbol!r}")


def build_win_line_strokes(
    win_line: tuple[int, int, int],
    overshoot_mm: float = 14.0,
) -> list[list[tuple[float, float]]]:
    """Build 1 strike-through stroke across the 3 winning cells."""
    r0, c0 = idx_to_rc(win_line[0])
    r2, c2 = idx_to_rc(win_line[2])
    x0, y0 = cell_center_mm(r0, c0)
    x2, y2 = cell_center_mm(r2, c2)
    dx = x2 - x0
    dy = y2 - y0
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return []
    ux, uy = dx / norm, dy / norm
    return [[(x0 - ux * overshoot_mm, y0 - uy * overshoot_mm), (x2 + ux * overshoot_mm, y2 + uy * overshoot_mm)]]


def build_dry_run_points_mm() -> list[tuple[str, tuple[float, float]]]:
    """Return labeled SVG mm points for safe hover verification (4 markers + B2)."""
    return [
        ("ID 0 (TL)", ARUCO_CENTERS_MM[0]),
        ("ID 1 (TR)", ARUCO_CENTERS_MM[1]),
        ("ID 2 (BR)", ARUCO_CENTERS_MM[2]),
        ("ID 3 (BL)", ARUCO_CENTERS_MM[3]),
        ("Střed B2", cell_center_mm(1, 1)),
    ]
