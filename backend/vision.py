"""Computer vision pipeline: ArUco detection, depth hand safety, ink detection, X/O classifier."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.camera import CameraFrame, CameraIntrinsics
from backend.config import (
    ARUCO_CORNERS_MM,
    BOARD_HEIGHT_MM,
    BOARD_WIDTH_MM,
    CELL_LABELS,
    CELL_SIZE_MM,
    GRID_X0_MM,
    GRID_Y0_MM,
    WARP_H,
    WARP_PX_PER_MM,
    WARP_W,
    AppSettings,
)


@dataclass
class VisionObservation:
    timestamp: float
    all_markers_visible: bool
    markers_found_ids: list[int]
    raw_corners_px: dict[int, np.ndarray] = field(default_factory=dict)
    undist_corners_px: dict[int, np.ndarray] = field(default_factory=dict)
    h_svg_to_img_raw: np.ndarray | None = None
    h_svg_to_img_undist: np.ndarray | None = None
    warped_bgr: np.ndarray | None = None
    warped_ink_mask: np.ndarray | None = None
    cell_fills: list[float] = field(default_factory=lambda: [0.0] * 9)
    cell_occupied: list[bool] = field(default_factory=lambda: [False] * 9)
    cell_ink_masks: list[np.ndarray | None] = field(default_factory=lambda: [None] * 9)
    hand_detected: bool = False
    hand_area_px: int = 0
    hand_mask: np.ndarray | None = None


def undistort_points_px(pts: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Undistort 2D pixel points while keeping coordinates in pixel space (P=K)."""
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    k = intrinsics.camera_matrix
    dist = intrinsics.dist_coeffs
    if np.allclose(dist, 0.0):
        return arr.reshape(-1, 2)
    undist = cv2.undistortPoints(arr, k, dist, P=k)
    return undist.reshape(-1, 2)


def classify_x_or_o(cell_ink_mask: np.ndarray | None) -> tuple[str, float, dict[str, float]]:
    """Classify a single binary ink mask (255=ink, 0=bg) as 'X' or 'O'.

    Works regardless of marker color, slight rotation, or imperfect hand-drawn shapes.
    Returns (symbol, confidence_0_to_1, feature_debug_dict).
    """
    if cell_ink_mask is None or cell_ink_mask.size == 0:
        return "X", 0.5, {"empty": 1.0}

    mask_u8 = (cell_ink_mask > 0).astype(np.uint8) * 255
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) < 12:
        return "X", 0.5, {"too_few_pixels": float(len(xs))}

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    crop = mask_u8[y0 : y1 + 1, x0 : x1 + 1]

    # Normalize into 64x64 canvas with 6 px border
    canvas_sz = 64
    inner_sz = 52
    scale = min(inner_sz / bw, inner_sz / bh)
    nw = max(4, int(round(bw * scale)))
    nh = max(4, int(round(bh * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((canvas_sz, canvas_sz), dtype=np.uint8)
    ox = (canvas_sz - nw) // 2
    oy = (canvas_sz - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = (resized > 127).astype(np.uint8) * 255

    # Compute ink centroid & radius on normalized 64x64 canvas
    c_ys, c_xs = np.where(canvas > 0)
    cx = float(c_xs.mean())
    cy = float(c_ys.mean())
    r_max = 0.5 * max(nw, nh)
    r_min = 0.5 * min(nw, nh)
    r_ref = max(6.0, 0.5 * (r_max + r_min))

    dist = np.hypot(c_xs - cx, c_ys - cy)
    mean_r = float(dist.mean()) if len(dist) > 0 else 1.0
    std_r = float(dist.std()) if len(dist) > 0 else 0.0
    radial_cv = std_r / max(1e-3, mean_r)

    # Grid-wide radial masks
    gy, gx = np.mgrid[0:canvas_sz, 0:canvas_sz]
    gd = np.hypot(gx - cx, gy - cy)
    center_zone = gd <= 0.30 * r_ref
    ring_zone = (gd >= 0.50 * r_ref) & (gd <= 1.08 * r_ref)
    ink_bool = canvas > 0
    center_ink_ratio = float(ink_bool[center_zone].mean()) if np.any(center_zone) else 0.0
    ring_ink_ratio = float(ink_bool[ring_zone].mean()) if np.any(ring_zone) else 0.0

    # Angular ray coverage around center (36 angles, r in [0.40, 1.25]*r_ref)
    hits = 0
    n_angles = 36
    radii = np.linspace(0.38 * r_ref, 1.28 * r_ref, 22)
    for k in range(n_angles):
        ang = 2.0 * math.pi * k / n_angles
        rx = np.clip(np.round(cx + radii * math.cos(ang)).astype(int), 0, canvas_sz - 1)
        ry = np.clip(np.round(cy + radii * math.sin(ang)).astype(int), 0, canvas_sz - 1)
        if np.any(ink_bool[ry, rx]):
            hits += 1
    angular_coverage = hits / float(n_angles)

    # Hole / enclosure check (mild close to bridge small hand-drawn gaps)
    closed = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    has_hole = 0.0
    best_hole_ratio = 0.0
    if hierarchy is not None and len(contours) > 0:
        hier = hierarchy[0]
        outer_areas = [cv2.contourArea(c) for c in contours]
        max_outer = max(outer_areas) if outer_areas else 0.0
        for idx, h_entry in enumerate(hier):
            parent_idx = int(h_entry[3])
            if parent_idx < 0:
                continue
            hole_area = cv2.contourArea(contours[idx])
            parent_area = max(1.0, cv2.contourArea(contours[parent_idx]))
            if hole_area >= 0.08 * max(max_outer, parent_area):
                m = cv2.moments(contours[idx])
                if m["m00"] > 1e-3:
                    hx = m["m10"] / m["m00"]
                    hy = m["m01"] / m["m00"]
                    if math.hypot(hx - cx, hy - cy) <= 0.42 * max(nw, nh):
                        has_hole = 1.0
                        best_hole_ratio = max(best_hole_ratio, hole_area / parent_area)

    # Combine normalized evidence into P(O) in [0, 1]
    # O typically: has_hole=1, center_ink_ratio < 0.08, angular_coverage > 0.78, radial_cv < 0.30
    # X typically: has_hole=0, center_ink_ratio > 0.18, angular_coverage < 0.62, radial_cv > 0.34
    hole_score = 1.0 if has_hole > 0.5 else 0.0
    center_score = float(np.clip(1.0 - (center_ink_ratio - 0.04) / 0.22, 0.0, 1.0))
    angular_score = float(np.clip((angular_coverage - 0.50) / 0.38, 0.0, 1.0))
    radial_score = float(np.clip((0.40 - radial_cv) / 0.20, 0.0, 1.0))
    ring_vs_center = float(np.clip((ring_ink_ratio - center_ink_ratio + 0.08) / 0.30, 0.0, 1.0))

    score_o = (
        0.34 * hole_score
        + 0.24 * center_score
        + 0.22 * angular_score
        + 0.12 * radial_score
        + 0.08 * ring_vs_center
    )
    score_o = float(np.clip(score_o, 0.0, 1.0))
    debug = {
        "has_hole": has_hole,
        "hole_ratio": round(best_hole_ratio, 3),
        "center_ink_ratio": round(center_ink_ratio, 3),
        "ring_ink_ratio": round(ring_ink_ratio, 3),
        "angular_coverage": round(angular_coverage, 3),
        "radial_cv": round(radial_cv, 3),
        "score_o": round(score_o, 3),
    }
    if score_o >= 0.5:
        return "O", score_o, debug
    return "X", 1.0 - score_o, debug


class BoardVision:
    """ArUco board detector, depth hand detector, and per-cell Lab ink detector."""

    def __init__(self) -> None:
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, params)
        self._last_watch_poly: np.ndarray | None = None

    def detect_board(
        self,
        frame: CameraFrame,
        ref_depth_m: np.ndarray | None,
        settings: AppSettings,
    ) -> VisionObservation:
        gray = cv2.cvtColor(frame.color_bgr, cv2.COLOR_BGR2GRAY)
        corners_list, ids_arr, _ = self.detector.detectMarkers(gray)

        raw_corners: dict[int, np.ndarray] = {}
        undist_corners: dict[int, np.ndarray] = {}
        if ids_arr is not None:
            for c_mat, mid_arr in zip(corners_list, ids_arr.flatten()):
                mid = int(mid_arr)
                if mid in (0, 1, 2, 3):
                    pts = np.asarray(c_mat, dtype=np.float64).reshape(4, 2)
                    raw_corners[mid] = pts
                    undist_corners[mid] = undistort_points_px(pts, frame.intrinsics)

        found_ids = sorted(raw_corners.keys())
        all_visible = len(found_ids) == 4

        h_svg_to_img_raw: np.ndarray | None = None
        h_svg_to_img_undist: np.ndarray | None = None
        warped_bgr: np.ndarray | None = None
        warped_ink_mask: np.ndarray | None = None
        cell_fills = [0.0] * 9
        cell_occupied = [False] * 9
        cell_ink_masks: list[np.ndarray | None] = [None] * 9

        h_img, w_img = frame.color_bgr.shape[:2]

        if all_visible:
            svg_16 = np.asarray([pt for mid in range(4) for pt in ARUCO_CORNERS_MM[mid]], dtype=np.float64)
            raw_16 = np.vstack([raw_corners[mid] for mid in range(4)])
            undist_16 = np.vstack([undist_corners[mid] for mid in range(4)])

            h_svg_to_img_raw, _ = cv2.findHomography(svg_16, raw_16, method=0)
            h_svg_to_img_undist, _ = cv2.findHomography(svg_16, undist_16, method=0)

            if h_svg_to_img_raw is not None:
                # Update board safety watch polygon (with ~25 mm margin)
                poly_svg = np.array(
                    [
                        [-25.0, -25.0],
                        [BOARD_WIDTH_MM + 25.0, -25.0],
                        [BOARD_WIDTH_MM + 25.0, BOARD_HEIGHT_MM + 25.0],
                        [-25.0, BOARD_HEIGHT_MM + 25.0],
                    ],
                    dtype=np.float64,
                ).reshape(-1, 1, 2)
                proj_poly = cv2.perspectiveTransform(poly_svg, h_svg_to_img_raw).reshape(-1, 2)
                self._last_watch_poly = np.round(proj_poly).astype(np.int32)

                # Warp board to canonical 630x444 (3 px / mm)
                s_mm_to_warp = np.diag([WARP_PX_PER_MM, WARP_PX_PER_MM, 1.0])
                h_raw_to_warp = s_mm_to_warp @ np.linalg.inv(h_svg_to_img_raw)
                warped_bgr = cv2.warpPerspective(frame.color_bgr, h_raw_to_warp, (WARP_W, WARP_H))
                warped_ink_mask = np.zeros((WARP_H, WARP_W), dtype=np.uint8)

                inset_px = 16
                for r in range(3):
                    for c in range(3):
                        idx = r * 3 + c
                        x0 = int(round((GRID_X0_MM + c * CELL_SIZE_MM) * WARP_PX_PER_MM)) + inset_px
                        y0 = int(round((GRID_Y0_MM + r * CELL_SIZE_MM) * WARP_PX_PER_MM)) + inset_px
                        x1 = int(round((GRID_X0_MM + (c + 1) * CELL_SIZE_MM) * WARP_PX_PER_MM)) - inset_px
                        y1 = int(round((GRID_Y0_MM + (r + 1) * CELL_SIZE_MM) * WARP_PX_PER_MM)) - inset_px
                        roi = warped_bgr[y0:y1, x0:x1]
                        ink_mask, fill_ratio = self._extract_cell_ink(
                            roi, delta_e_thresh=settings.ink_delta_e_threshold
                        )
                        warped_ink_mask[y0:y1, x0:x1] = ink_mask
                        cell_ink_masks[idx] = ink_mask
                        cell_fills[idx] = fill_ratio
                        cell_occupied[idx] = fill_ratio >= settings.ink_fill_threshold

        # Depth-based hand / obstruction check
        hand_detected, hand_area_px, hand_mask = self._detect_hand(
            frame=frame,
            ref_depth_m=ref_depth_m,
            raw_corners=raw_corners,
            w_img=w_img,
            h_img=h_img,
            settings=settings,
        )

        return VisionObservation(
            timestamp=frame.timestamp,
            all_markers_visible=all_visible,
            markers_found_ids=found_ids,
            raw_corners_px=raw_corners,
            undist_corners_px=undist_corners,
            h_svg_to_img_raw=h_svg_to_img_raw,
            h_svg_to_img_undist=h_svg_to_img_undist,
            warped_bgr=warped_bgr,
            warped_ink_mask=warped_ink_mask,
            cell_fills=cell_fills,
            cell_occupied=cell_occupied,
            cell_ink_masks=cell_ink_masks,
            hand_detected=hand_detected,
            hand_area_px=hand_area_px,
            hand_mask=hand_mask,
        )

    @staticmethod
    def _extract_cell_ink(roi_bgr: np.ndarray, delta_e_thresh: float) -> tuple[np.ndarray, float]:
        if roi_bgr.size == 0:
            return np.zeros((1, 1), dtype=np.uint8), 0.0
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_chan = lab[:, :, 0]
        # Estimate paper background from top 30% brightest pixels in the cell
        thresh_l = np.percentile(l_chan, 70.0)
        bg_pixels = lab[l_chan >= thresh_l]
        if len(bg_pixels) == 0:
            bg_lab = np.median(lab.reshape(-1, 3), axis=0)
        else:
            bg_lab = np.median(bg_pixels, axis=0)

        diff = lab - bg_lab.reshape(1, 1, 3)
        delta_e = np.sqrt(np.sum(diff * diff, axis=2))
        mask = (delta_e > float(delta_e_thresh)).astype(np.uint8) * 255
        # Ignore top-left cell label area (A1..C3) even under slight warp shift
        if mask.shape[0] > 10 and mask.shape[1] > 16:
            mask[0:10, 0:16] = 0

        # Clean isolated 1px speckles / light crosshair residuals
        kernel = np.ones((2, 2), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= 12:
                cleaned[labels == lbl] = 255

        fill_ratio = float(np.count_nonzero(cleaned)) / float(cleaned.size)
        return cleaned, fill_ratio

    def _detect_hand(
        self,
        frame: CameraFrame,
        ref_depth_m: np.ndarray | None,
        raw_corners: dict[int, np.ndarray],
        w_img: int,
        h_img: int,
        settings: AppSettings,
    ) -> tuple[bool, int, np.ndarray | None]:
        depth = frame.depth_m
        if depth is None or depth.shape[:2] != (h_img, w_img):
            return False, 0, None

        watch_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        if self._last_watch_poly is not None:
            cv2.fillPoly(watch_mask, [self._last_watch_poly], 255)
        else:
            x0, x1 = int(w_img * 0.12), int(w_img * 0.88)
            y0, y1 = int(h_img * 0.08), int(h_img * 0.92)
            watch_mask[y0:y1, x0:x1] = 255

        min_h_m = settings.hand_height_mm / 1000.0
        valid_cur = (depth > 0.15) & (depth < 2.0)

        if ref_depth_m is not None and ref_depth_m.shape == depth.shape:
            valid_ref = (ref_depth_m > 0.15) & (ref_depth_m < 2.0)
            delta = np.where(valid_cur & valid_ref, ref_depth_m - depth, 0.0)
        elif len(raw_corners) >= 3:
            sample_depths: list[float] = []
            for pts in raw_corners.values():
                cx = int(np.clip(np.mean(pts[:, 0]), 0, w_img - 1))
                cy = int(np.clip(np.mean(pts[:, 1]), 0, h_img - 1))
                patch = depth[max(0, cy - 4) : min(h_img, cy + 5), max(0, cx - 4) : min(w_img, cx + 5)]
                good = patch[(patch > 0.15) & (patch < 2.0)]
                if good.size > 0:
                    sample_depths.append(float(np.median(good)))
            if not sample_depths:
                return False, 0, None
            est_table = float(np.median(sample_depths))
            delta = np.where(valid_cur, est_table - depth, 0.0)
        else:
            return False, 0, None

        obs_mask = ((delta > min_h_m) & (watch_mask > 0)).astype(np.uint8) * 255
        obs_mask = cv2.morphologyEx(obs_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        area_px = int(np.count_nonzero(obs_mask))
        return (area_px >= settings.hand_min_area_px), area_px, obs_mask


def render_camera_overlay(
    frame: CameraFrame,
    obs: VisionObservation,
    board: list[str | None],
    winning_line: tuple[int, int, int] | None,
    status_badge: str,
) -> np.ndarray:
    """Draw ArUco boxes, projected 3x3 grid, recognized board symbols, and hand mask."""
    vis = frame.color_bgr.copy()

    # Hand mask red tint
    if obs.hand_detected and obs.hand_mask is not None:
        red = np.zeros_like(vis)
        red[:, :, 2] = 255
        m = obs.hand_mask > 0
        vis[m] = cv2.addWeighted(vis, 0.45, red, 0.55, 0)[m]

    # ArUco markers
    box_color = (40, 200, 70) if obs.all_markers_visible else (0, 175, 255)
    for mid, pts in obs.raw_corners_px.items():
        poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [poly], True, box_color, 2, cv2.LINE_AA)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        cv2.putText(vis, f"ID:{mid}", (cx - 18, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2, cv2.LINE_AA)

    # Projected 3x3 grid & game symbols
    if obs.h_svg_to_img_raw is not None:
        h_mat = obs.h_svg_to_img_raw

        def proj(pt_mm: tuple[float, float]) -> tuple[int, int]:
            arr = np.array([[[pt_mm[0], pt_mm[1]]]], dtype=np.float64)
            out = cv2.perspectiveTransform(arr, h_mat)[0, 0]
            return int(round(out[0])), int(round(out[1]))

        for k in range(4):
            gx = GRID_X0_MM + k * CELL_SIZE_MM
            gy = GRID_Y0_MM + k * CELL_SIZE_MM
            cv2.line(vis, proj((gx, GRID_Y0_MM)), proj((gx, GRID_Y0_MM + 3 * CELL_SIZE_MM)), (240, 160, 40), 1, cv2.LINE_AA)
            cv2.line(vis, proj((GRID_X0_MM, gy)), proj((GRID_X0_MM + 3 * CELL_SIZE_MM, gy)), (240, 160, 40), 1, cv2.LINE_AA)

        for idx, sym in enumerate(board):
            if sym is None:
                continue
            r, c = divmod(idx, 3)
            cx_mm = GRID_X0_MM + (c + 0.5) * CELL_SIZE_MM
            cy_mm = GRID_Y0_MM + (r + 0.5) * CELL_SIZE_MM
            p_center = proj((cx_mm, cy_mm))
            col = (240, 110, 40) if sym == "X" else (60, 180, 75)
            cv2.putText(vis, sym, (p_center[0] - 10, p_center[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)

        if winning_line is not None:
            r0, c0 = divmod(winning_line[0], 3)
            r2, c2 = divmod(winning_line[2], 3)
            p0 = proj((GRID_X0_MM + (c0 + 0.5) * CELL_SIZE_MM, GRID_Y0_MM + (r0 + 0.5) * CELL_SIZE_MM))
            p2 = proj((GRID_X0_MM + (c2 + 0.5) * CELL_SIZE_MM, GRID_Y0_MM + (r2 + 0.5) * CELL_SIZE_MM))
            cv2.line(vis, p0, p2, (40, 40, 240), 3, cv2.LINE_AA)

    # Top status badge
    cv2.rectangle(vis, (10, 10), (350, 44), (20, 25, 35), -1)
    cv2.putText(
        vis,
        f"ArUco: {len(obs.markers_found_ids)}/4 | {status_badge}",
        (20, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 245, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def render_warped_debug(obs: VisionObservation, settings: AppSettings) -> np.ndarray:
    """Render 630x444 warped board with cell ROIs and ink fill percentages."""
    if obs.warped_bgr is None:
        blank = np.full((WARP_H, WARP_W, 3), 35, dtype=np.uint8)
        cv2.putText(blank, "Cekam na vsechny 4 ArUco markery...", (115, WARP_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 210, 220), 2)
        return blank

    vis = obs.warped_bgr.copy()
    inset = 16
    for r in range(3):
        for c in range(3):
            idx = r * 3 + c
            x0 = int(round((GRID_X0_MM + c * CELL_SIZE_MM) * WARP_PX_PER_MM)) + inset
            y0 = int(round((GRID_Y0_MM + r * CELL_SIZE_MM) * WARP_PX_PER_MM)) + inset
            x1 = int(round((GRID_X0_MM + (c + 1) * CELL_SIZE_MM) * WARP_PX_PER_MM)) - inset
            y1 = int(round((GRID_Y0_MM + (r + 1) * CELL_SIZE_MM) * WARP_PX_PER_MM)) - inset
            occ = obs.cell_occupied[idx]
            col = (50, 200, 80) if occ else (180, 180, 180)
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2 if occ else 1)
            pct = obs.cell_fills[idx] * 100.0
            cv2.putText(
                vis,
                f"{CELL_LABELS[r][c]} {pct:.1f}%",
                (x0 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (20, 20, 200) if occ else (80, 90, 100),
                1,
                cv2.LINE_AA,
            )
    return vis


def render_masks_debug(frame: CameraFrame, obs: VisionObservation) -> np.ndarray:
    """Render side-by-side ink mask (warped) and depth hand mask."""
    if obs.warped_ink_mask is not None:
        ink_vis = cv2.cvtColor(obs.warped_ink_mask, cv2.COLOR_GRAY2BGR)
    else:
        ink_vis = np.zeros((WARP_H, WARP_W, 3), dtype=np.uint8)
    cv2.putText(ink_vis, "Maska inkoustu (Lab dE)", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 255), 2)

    if frame.depth_m is not None:
        d_clip = np.clip((0.70 - frame.depth_m) / 0.50, 0.0, 1.0)
        d_u8 = (d_clip * 255.0).astype(np.uint8)
        depth_vis = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
        if obs.hand_detected and obs.hand_mask is not None:
            depth_vis[obs.hand_mask > 0] = (0, 0, 255)
        depth_resized = cv2.resize(depth_vis, (WARP_W, WARP_H))
    else:
        depth_resized = np.zeros((WARP_H, WARP_W, 3), dtype=np.uint8)
    cv2.putText(
        depth_resized,
        f"Hloubka D435i (ruka={obs.hand_area_px} px)",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return np.vstack([ink_vis, depth_resized])
