"""Board constants, configuration schemas, and persistent JSON store."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CALIBRATION_PATH = DATA_DIR / "calibration.json"
DEFAULT_REF_DEPTH_REL = "data/ref_depth.npy"

# Exact SVG board constants from podklady/piskvorky_3x3_A5_landscape_aruco.svg
BOARD_WIDTH_MM: float = 210.0
BOARD_HEIGHT_MM: float = 148.0
WARP_PX_PER_MM: float = 3.0
WARP_W: int = int(round(BOARD_WIDTH_MM * WARP_PX_PER_MM))   # 630
WARP_H: int = int(round(BOARD_HEIGHT_MM * WARP_PX_PER_MM))  # 444

ARUCO_DICT_NAME: str = "DICT_ARUCO_ORIGINAL"
MARKER_SIZE_MM: float = 20.0

ARUCO_TOP_LEFT_MM: dict[int, tuple[float, float]] = {
    0: (11.0, 11.0),
    1: (179.0, 11.0),
    2: (179.0, 117.0),
    3: (11.0, 117.0),
}

ARUCO_CENTERS_MM: dict[int, tuple[float, float]] = {
    mid: (x + MARKER_SIZE_MM / 2.0, y + MARKER_SIZE_MM / 2.0)
    for mid, (x, y) in ARUCO_TOP_LEFT_MM.items()
}

# Clockwise [TL, TR, BR, BL] matching OpenCV ArUco corner order
ARUCO_CORNERS_MM: dict[int, list[tuple[float, float]]] = {
    mid: [
        (x, y),
        (x + MARKER_SIZE_MM, y),
        (x + MARKER_SIZE_MM, y + MARKER_SIZE_MM),
        (x, y + MARKER_SIZE_MM),
    ]
    for mid, (x, y) in ARUCO_TOP_LEFT_MM.items()
}

GRID_X0_MM: float = 48.0
GRID_Y0_MM: float = 17.0
CELL_SIZE_MM: float = 38.0

CELL_LABELS: list[list[str]] = [
    ["A1", "B1", "C1"],
    ["A2", "B2", "C2"],
    ["A3", "B3", "C3"],
]
FLAT_CELL_LABELS: list[str] = ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"]


def cell_center_mm(row: int, col: int) -> tuple[float, float]:
    """Return the (x_mm, y_mm) center of cell (row, col) in SVG coordinates."""
    if not (0 <= row <= 2 and 0 <= col <= 2):
        raise ValueError(f"Invalid cell coordinates ({row}, {col})")
    x = GRID_X0_MM + (col + 0.5) * CELL_SIZE_MM
    y = GRID_Y0_MM + (row + 0.5) * CELL_SIZE_MM
    return (x, y)


def cell_bounds_mm(row: int, col: int) -> tuple[float, float, float, float]:
    """Return (x0, y0, x1, y1) in SVG mm for cell (row, col)."""
    if not (0 <= row <= 2 and 0 <= col <= 2):
        raise ValueError(f"Invalid cell coordinates ({row}, {col})")
    x0 = GRID_X0_MM + col * CELL_SIZE_MM
    y0 = GRID_Y0_MM + row * CELL_SIZE_MM
    return (x0, y0, x0 + CELL_SIZE_MM, y0 + CELL_SIZE_MM)


class AppSettings(BaseModel):
    ur_ip: str = "192.168.10.3"
    simulate_ur: bool = False
    simulate_camera: bool = False

    # Motion & drawing parameters
    pen_down_offset_mm: float = -2.0
    pen_up_clearance_mm: float = 25.0
    approach_height_mm: float = 100.0
    speed_scale: float = Field(default=1.0, ge=0.2, le=2.5)
    draw_winning_line: bool = True
    symbol_radius_mm: float = Field(default=11.5, ge=5.0, le=16.0)

    # Computer vision & safety parameters
    ink_delta_e_threshold: float = Field(default=28.0, ge=8.0, le=80.0)
    ink_fill_threshold: float = Field(default=0.025, ge=0.005, le=0.25)
    empty_fill_threshold: float = Field(default=0.012, ge=0.002, le=0.15)
    hand_height_mm: float = Field(default=35.0, ge=10.0, le=200.0)
    hand_min_area_px: int = Field(default=250, ge=20, le=10000)
    move_stability_sec: float = Field(default=1.5, ge=0.3, le=5.0)

    # Audio cues in browser
    sound_enabled: bool = True
    voice_enabled: bool = True


class CalibrationData(BaseModel):
    look_joints: list[float] | None = None
    look_tcp_pose: list[float] | None = None
    draw_orientation: list[float] | None = None
    cal_aruco_corners_px: dict[str, list[list[float]]] | None = None
    cal_touch_poses: dict[str, list[float]] = Field(default_factory=dict)
    homography_img_to_table_xy: list[list[float]] | None = None
    table_plane_abc: list[float] | None = None
    calibration_error_mm: float | None = None
    table_plane_residual_mm: float | None = None
    orientation_diff_deg: float | None = None
    workspace_bounds_xy: dict[str, float] | None = None
    ref_depth_path: str = DEFAULT_REF_DEPTH_REL

    @property
    def is_calibrated(self) -> bool:
        return (
            self.look_joints is not None
            and self.draw_orientation is not None
            and self.homography_img_to_table_xy is not None
            and self.table_plane_abc is not None
            and self.workspace_bounds_xy is not None
        )


class PersistedConfig(BaseModel):
    settings: AppSettings = Field(default_factory=AppSettings)
    calibration: CalibrationData = Field(default_factory=CalibrationData)


class ConfigStore:
    """Thread-safe JSON persistence for application settings and calibration."""

    def __init__(self, path: Path = CALIBRATION_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.data = PersistedConfig()
        self.load()

    def load(self) -> PersistedConfig:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.data = PersistedConfig.model_validate(raw)
            else:
                self.data = PersistedConfig()
                self.save()
            return self.data

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(".json.tmp")
            payload = self.data.model_dump(mode="json")
            tmp_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)

    def get_settings(self) -> AppSettings:
        with self._lock:
            return self.data.settings.model_copy(deep=True)

    def update_settings(self, updates: dict[str, Any]) -> AppSettings:
        with self._lock:
            current = self.data.settings.model_dump()
            current.update(updates)
            self.data.settings = AppSettings.model_validate(current)
            self.save()
            return self.data.settings.model_copy(deep=True)

    def get_calibration(self) -> CalibrationData:
        with self._lock:
            return self.data.calibration.model_copy(deep=True)

    def set_calibration(self, calibration: CalibrationData) -> CalibrationData:
        with self._lock:
            self.data.calibration = calibration.model_copy(deep=True)
            self.save()
            return self.data.calibration.model_copy(deep=True)

    def resolve_ref_depth_path(self) -> Path:
        with self._lock:
            p = Path(self.data.calibration.ref_depth_path)
            if not p.is_absolute():
                p = ROOT_DIR / p
            p.parent.mkdir(parents=True, exist_ok=True)
            return p
