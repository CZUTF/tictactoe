"""Intel RealSense D435i camera capture and synthetic MockCamera for testing."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np

from backend.config import (
    ARUCO_CORNERS_MM,
    ARUCO_TOP_LEFT_MM,
    BOARD_HEIGHT_MM,
    BOARD_WIDTH_MM,
    CELL_LABELS,
    CELL_SIZE_MM,
    GRID_X0_MM,
    GRID_Y0_MM,
    MARKER_SIZE_MM,
    cell_center_mm,
)


@dataclass
class CameraIntrinsics:
    width: int = 848
    height: int = 480
    fx: float = 615.0
    fy: float = 615.0
    cx: float = 424.0
    cy: float = 240.0
    coeffs: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.asarray(self.coeffs, dtype=np.float64)


@dataclass
class CameraFrame:
    color_bgr: np.ndarray
    depth_m: np.ndarray | None
    intrinsics: CameraIntrinsics
    timestamp: float


class BaseCamera(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def get_latest_frame(self) -> CameraFrame | None: ...
    def capture_median_depth(self, n_frames: int = 15) -> np.ndarray | None: ...
    def get_status(self) -> dict: ...


class RealSenseCamera:
    """Thread-safe Intel RealSense D435i RGB-D capture with USB 3.x / USB 2.1 fallback."""

    def __init__(self, width: int = 848, height: int = 480, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._lock = threading.Lock()
        self._latest_frame: CameraFrame | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._connected = False
        self._last_error: str | None = None
        self._measured_fps = 0.0
        self._usb_type: str | None = None
        self._intrinsics = CameraIntrinsics(width=width, height=height)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="realsense-d435i", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._lock:
            self._connected = False

    def get_latest_frame(self) -> CameraFrame | None:
        with self._lock:
            if self._latest_frame is None:
                return None
            return CameraFrame(
                color_bgr=self._latest_frame.color_bgr.copy(),
                depth_m=self._latest_frame.depth_m.copy() if self._latest_frame.depth_m is not None else None,
                intrinsics=self._latest_frame.intrinsics,
                timestamp=self._latest_frame.timestamp,
            )

    def get_status(self) -> dict:
        with self._lock:
            return {
                "connected": self._connected,
                "simulated": False,
                "fps": round(self._measured_fps, 1),
                "width": self.width,
                "height": self.height,
                "usb_type": self._usb_type,
                "last_error": self._last_error,
            }

    def capture_median_depth(self, n_frames: int = 15) -> np.ndarray | None:
        frames: list[np.ndarray] = []
        deadline = time.monotonic() + 3.0
        last_ts = -1.0
        while len(frames) < n_frames and time.monotonic() < deadline:
            fr = self.get_latest_frame()
            if fr is not None and fr.depth_m is not None and fr.timestamp > last_ts:
                last_ts = fr.timestamp
                frames.append(fr.depth_m)
            time.sleep(0.03)
        if not frames:
            return None
        stack = np.stack(frames, axis=0)
        valid = np.where(stack > 0.10, stack, np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(valid, axis=0)
        med = np.nan_to_num(med, nan=0.0).astype(np.float32)
        return med

    def _capture_loop(self) -> None:
        try:
            import pyrealsense2 as rs  # type: ignore
        except Exception as exc:
            with self._lock:
                self._connected = False
                self._last_error = f"pyrealsense2 není dostupné: {exc}"
            return

        while self._running:
            pipeline = None
            try:
                candidates: list[tuple[int, int, int]] = []
                for cand in ((self.width, self.height, self.fps), (640, 480, 15), (640, 480, 6)):
                    if cand not in candidates:
                        candidates.append(cand)

                profile = None
                last_exc: Exception | None = None
                for cw, ch, cfps in candidates:
                    try:
                        pipeline = rs.pipeline()
                        cfg = rs.config()
                        cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
                        cfg.enable_stream(rs.stream.depth, cw, ch, rs.format.z16, cfps)
                        profile = pipeline.start(cfg)
                        self.width, self.height, self.fps = cw, ch, cfps
                        break
                    except Exception as exc:
                        last_exc = exc
                        if pipeline is not None:
                            try:
                                pipeline.stop()
                            except Exception:
                                pass
                            pipeline = None
                if profile is None:
                    raise last_exc or RuntimeError("Nepodařilo se spustit RealSense pipeline.")

                dev = profile.get_device()
                if dev.supports(rs.camera_info.usb_type_descriptor):
                    self._usb_type = str(dev.get_info(rs.camera_info.usb_type_descriptor))
                else:
                    self._usb_type = None

                depth_sensor = dev.first_depth_sensor()
                depth_scale = float(depth_sensor.get_depth_scale())
                color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
                intr = color_stream.get_intrinsics()
                self._intrinsics = CameraIntrinsics(
                    width=intr.width,
                    height=intr.height,
                    fx=float(intr.fx),
                    fy=float(intr.fy),
                    cx=float(intr.ppx),
                    cy=float(intr.ppy),
                    coeffs=[float(c) for c in intr.coeffs[:5]],
                )
                align = rs.align(rs.stream.color)

                with self._lock:
                    self._connected = True
                    self._last_error = None

                fps_counter = 0
                fps_t0 = time.monotonic()

                while self._running:
                    frames = pipeline.wait_for_frames(timeout_ms=2000)
                    aligned = align.process(frames)
                    color_frame = aligned.get_color_frame()
                    depth_frame = aligned.get_depth_frame()
                    if not color_frame:
                        continue
                    color_bgr = np.asanyarray(color_frame.get_data()).copy()
                    depth_m = None
                    if depth_frame:
                        depth_raw = np.asanyarray(depth_frame.get_data())
                        depth_m = (depth_raw.astype(np.float32) * depth_scale)

                    now = time.monotonic()
                    fps_counter += 1
                    if now - fps_t0 >= 1.0:
                        measured = fps_counter / (now - fps_t0)
                        fps_counter = 0
                        fps_t0 = now
                    else:
                        measured = self._measured_fps

                    with self._lock:
                        self._latest_frame = CameraFrame(
                            color_bgr=color_bgr,
                            depth_m=depth_m,
                            intrinsics=self._intrinsics,
                            timestamp=now,
                        )
                        self._connected = True
                        self._measured_fps = measured
            except Exception as exc:
                with self._lock:
                    self._connected = False
                    self._last_error = str(exc)
                time.sleep(1.5)
            finally:
                if pipeline is not None:
                    try:
                        pipeline.stop()
                    except Exception:
                        pass


def render_synthetic_board_sheet(
    px_per_mm: float = 4.0,
    strokes: list[dict] | None = None,
) -> np.ndarray:
    """Render a crisp A5 board sheet from exact SVG dimensions and DICT_ARUCO_ORIGINAL markers."""
    w = int(round(BOARD_WIDTH_MM * px_per_mm))
    h = int(round(BOARD_HEIGHT_MM * px_per_mm))
    sheet = np.full((h, w, 3), 255, dtype=np.uint8)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    marker_px = int(round(MARKER_SIZE_MM * px_per_mm))

    for mid, (tx, ty) in ARUCO_TOP_LEFT_MM.items():
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, mid, marker_px)
        marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
        x0 = int(round(tx * px_per_mm))
        y0 = int(round(ty * px_per_mm))
        sheet[y0 : y0 + marker_px, x0 : x0 + marker_px] = marker_bgr

    def mm(v: float) -> int:
        return int(round(v * px_per_mm))

    # Outer subtle border
    cv2.rectangle(
        sheet,
        (mm(GRID_X0_MM), mm(GRID_Y0_MM)),
        (mm(GRID_X0_MM + 3 * CELL_SIZE_MM), mm(GRID_Y0_MM + 3 * CELL_SIZE_MM)),
        (225, 213, 203),
        1,
    )

    # Thick dark grid lines (#0f172a -> BGR (42, 23, 15))
    line_t = max(2, int(round(1.1 * px_per_mm)))
    for k in (1, 2):
        gx = mm(GRID_X0_MM + k * CELL_SIZE_MM)
        gy = mm(GRID_Y0_MM + k * CELL_SIZE_MM)
        cv2.line(sheet, (gx, mm(GRID_Y0_MM)), (gx, mm(GRID_Y0_MM + 3 * CELL_SIZE_MM)), (42, 23, 15), line_t)
        cv2.line(sheet, (mm(GRID_X0_MM), gy), (mm(GRID_X0_MM + 3 * CELL_SIZE_MM), gy), (42, 23, 15), line_t)

    # Crosshairs (+) and A1..C3 labels matching SVG
    for r in range(3):
        for c in range(3):
            cx, cy = cell_center_mm(r, c)
            cv2.line(sheet, (mm(cx - 2.2), mm(cy)), (mm(cx + 2.2), mm(cy)), (225, 213, 203), 1)
            cv2.line(sheet, (mm(cx), mm(cy - 2.2)), (mm(cx), mm(cy + 2.2)), (225, 213, 203), 1)
            label = CELL_LABELS[r][c]
            lx = mm(GRID_X0_MM + c * CELL_SIZE_MM + 2.0)
            ly = mm(GRID_Y0_MM + r * CELL_SIZE_MM + 4.4)
            cv2.putText(sheet, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (184, 163, 148), 1, cv2.LINE_AA)

    # Optional drawn marks (each stroke: {"pts_mm": [...], "color_bgr": (b,g,r), "thickness_mm": 1.6})
    if strokes:
        for st in strokes:
            pts = st["pts_mm"]
            color = tuple(int(v) for v in st.get("color_bgr", (30, 30, 30)))
            thick = max(2, int(round(st.get("thickness_mm", 1.8) * px_per_mm)))
            for i in range(len(pts) - 1):
                p0 = (mm(pts[i][0]), mm(pts[i][1]))
                p1 = (mm(pts[i + 1][0]), mm(pts[i + 1][1]))
                cv2.line(sheet, p0, p1, color, thick, cv2.LINE_AA)

    return sheet


class MockCamera:
    """Synthetic RealSense D435i camera projecting an A5 board onto a wooden table."""

    def __init__(self, width: int = 848, height: int = 480) -> None:
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._connected = False
        self._intrinsics = CameraIntrinsics(width=width, height=height)
        self._strokes: list[dict] = []
        self._hand_present = False
        self._shift_dx_px = 0.0
        self._shift_dy_px = 0.0
        self._angle_deg = 0.0
        self._table_depth_m = 0.44
        self._px_per_mm = 4.0

    def start(self) -> None:
        with self._lock:
            self._connected = True

    def stop(self) -> None:
        with self._lock:
            self._connected = False

    def get_status(self) -> dict:
        with self._lock:
            return {
                "connected": self._connected,
                "simulated": True,
                "fps": 30.0 if self._connected else 0.0,
                "width": self.width,
                "height": self.height,
                "last_error": None,
            }

    def clear_board(self) -> None:
        with self._lock:
            self._strokes.clear()
            self._hand_present = False

    def set_hand_present(self, present: bool) -> None:
        with self._lock:
            self._hand_present = bool(present)

    def shift_board(self, dx_px: float, dy_px: float, angle_deg: float) -> None:
        with self._lock:
            self._shift_dx_px = float(dx_px)
            self._shift_dy_px = float(dy_px)
            self._angle_deg = float(angle_deg)

    def add_symbol(
        self,
        cell_idx: int,
        symbol: str,
        color_bgr: tuple[int, int, int] = (30, 30, 30),
        messy: bool = False,
    ) -> None:
        row, col = divmod(cell_idx, 3)
        cx, cy = cell_center_mm(row, col)
        r = 10.5
        with self._lock:
            if symbol == "X":
                dx1 = 1.2 if messy else 0.0
                self._strokes.append(
                    {"pts_mm": [(cx - r, cy - r + dx1), (cx + r, cy + r - dx1)], "color_bgr": color_bgr}
                )
                self._strokes.append(
                    {"pts_mm": [(cx + r, cy - r), (cx - r + dx1, cy + r)], "color_bgr": color_bgr}
                )
            elif symbol == "O":
                pts = []
                max_deg = 335.0 if messy else 368.0
                for k in range(28):
                    a = math.radians(-90.0 + max_deg * k / 27.0)
                    rx = r * (1.08 if messy else 1.0)
                    ry = r * (0.90 if messy else 1.0)
                    pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
                self._strokes.append({"pts_mm": pts, "color_bgr": color_bgr})

    def add_win_line(self, win_line: tuple[int, int, int], color_bgr: tuple[int, int, int] = (30, 30, 210)) -> None:
        r0, c0 = divmod(win_line[0], 3)
        r2, c2 = divmod(win_line[2], 3)
        x0, y0 = cell_center_mm(r0, c0)
        x2, y2 = cell_center_mm(r2, c2)
        dx, dy = x2 - x0, y2 - y0
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            ux, uy = dx / norm, dy / norm
            with self._lock:
                self._strokes.append(
                    {
                        "pts_mm": [(x0 - ux * 14.0, y0 - uy * 14.0), (x2 + ux * 14.0, y2 + uy * 14.0)],
                        "color_bgr": color_bgr,
                        "thickness_mm": 2.4,
                    }
                )

    def get_sheet_to_image_homography(self) -> np.ndarray:
        """Return H_svg_mm -> camera_image_px for current mock board placement."""
        with self._lock:
            dx, dy, angle = self._shift_dx_px, self._shift_dy_px, self._angle_deg
        # Place board centered in 848x480 with realistic desk margin and mild perspective
        scale = 2.15
        rad = math.radians(angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        bcx, bcy = BOARD_WIDTH_MM / 2.0, BOARD_HEIGHT_MM / 2.0
        icx, icy = self.width / 2.0 + dx, self.height / 2.0 + dy

        src = np.array(
            [[0.0, 0.0], [BOARD_WIDTH_MM, 0.0], [BOARD_WIDTH_MM, BOARD_HEIGHT_MM], [0.0, BOARD_HEIGHT_MM]],
            dtype=np.float64,
        )
        dst = []
        for idx, (x, y) in enumerate(src):
            lx, ly = (x - bcx) * scale, (y - bcy) * scale
            rx = lx * cos_a - ly * sin_a
            ry = lx * sin_a + ly * cos_a
            # Mild trapezoid perspective
            persp = 1.0 + (0.04 if idx in (2, 3) else -0.02)
            dst.append([icx + rx * persp, icy + ry])
        dst_arr = np.asarray(dst, dtype=np.float64)
        h, _ = cv2.findHomography(src, dst_arr, method=0)
        return h

    def capture_median_depth(self, n_frames: int = 15) -> np.ndarray | None:
        return np.full((self.height, self.width), self._table_depth_m, dtype=np.float32)

    def get_latest_frame(self) -> CameraFrame | None:
        with self._lock:
            if not self._connected:
                return None
            strokes = list(self._strokes)
            hand = self._hand_present

        sheet = render_synthetic_board_sheet(px_per_mm=self._px_per_mm, strokes=strokes)
        h_svg_to_img = self.get_sheet_to_image_homography()
        s_sheet_to_svg = np.diag([1.0 / self._px_per_mm, 1.0 / self._px_per_mm, 1.0])
        h_sheet_to_img = h_svg_to_img @ s_sheet_to_svg

        # Warm wooden desk background
        bg = np.full((self.height, self.width, 3), (150, 175, 195), dtype=np.uint8)
        warped_sheet = cv2.warpPerspective(sheet, h_sheet_to_img, (self.width, self.height))
        sheet_mask = cv2.warpPerspective(
            np.full((sheet.shape[0], sheet.shape[1]), 255, dtype=np.uint8),
            h_sheet_to_img,
            (self.width, self.height),
        )
        fg = sheet_mask > 128
        bg[fg] = warped_sheet[fg]

        depth_m = np.full((self.height, self.width), self._table_depth_m, dtype=np.float32)
        if hand:
            cv2.circle(bg, (int(self.width * 0.52), int(self.height * 0.56)), 62, (140, 175, 225), -1)
            cv2.rectangle(bg, (int(self.width * 0.46), int(self.height * 0.56)), (int(self.width * 0.58), self.height), (135, 170, 220), -1)
            cv2.circle(depth_m, (int(self.width * 0.52), int(self.height * 0.56)), 62, 0.28, -1)
            cv2.rectangle(depth_m, (int(self.width * 0.46), int(self.height * 0.56)), (int(self.width * 0.58), self.height), 0.28, -1)

        return CameraFrame(
            color_bgr=bg,
            depth_m=depth_m,
            intrinsics=self._intrinsics,
            timestamp=time.monotonic(),
        )
