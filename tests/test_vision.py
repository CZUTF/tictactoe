"""Computer vision tests: ArUco detection, colored ink detection, X/O classifier, depth hand guard."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from backend.camera import CameraFrame, CameraIntrinsics, MockCamera, render_synthetic_board_sheet
from backend.config import AppSettings, cell_center_mm
from backend.vision import BoardVision, classify_x_or_o


def _make_frame_from_sheet(sheet: np.ndarray, angle_deg: float = 0.0, depth_hand: bool = False) -> CameraFrame:
    h_img, w_img = 480, 848
    px_per_mm = 4.0
    sh_h, sh_w = sheet.shape[:2]
    bcx, bcy = sh_w / 2.0, sh_h / 2.0
    icx, icy = w_img / 2.0, h_img / 2.0

    scale = 2.15 / px_per_mm
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    src = np.array([[0, 0], [sh_w, 0], [sh_w, sh_h], [0, sh_h]], dtype=np.float64)
    dst = []
    for idx, (x, y) in enumerate(src):
        lx, ly = (x - bcx) * scale, (y - bcy) * scale
        rx = lx * cos_a - ly * sin_a
        ry = lx * sin_a + ly * cos_a
        persp = 1.0 + (0.05 if idx in (2, 3) else -0.02)
        dst.append([icx + rx * persp, icy + ry])
    h_mat, _ = cv2.findHomography(src, np.asarray(dst, dtype=np.float64), method=0)

    bg = np.full((h_img, w_img, 3), (150, 175, 195), dtype=np.uint8)
    warped = cv2.warpPerspective(sheet, h_mat, (w_img, h_img))
    mask = cv2.warpPerspective(np.full((sh_h, sh_w), 255, dtype=np.uint8), h_mat, (w_img, h_img))
    bg[mask > 128] = warped[mask > 128]

    depth_m = np.full((h_img, w_img), 0.44, dtype=np.float32)
    if depth_hand:
        cv2.circle(depth_m, (424, 240), 55, 0.30, -1)

    return CameraFrame(
        color_bgr=bg,
        depth_m=depth_m,
        intrinsics=CameraIntrinsics(width=w_img, height=h_img),
        timestamp=1.0,
    )


def test_blank_board_has_zero_false_positives() -> None:
    vision = BoardVision()
    settings = AppSettings()
    for angle in (0.0, 18.0, -24.0):
        sheet = render_synthetic_board_sheet(px_per_mm=4.0, strokes=[])
        frame = _make_frame_from_sheet(sheet, angle_deg=angle)
        ref_depth = np.full((480, 848), 0.44, dtype=np.float32)
        obs = vision.detect_board(frame, ref_depth, settings)
        assert obs.all_markers_visible is True
        assert obs.markers_found_ids == [0, 1, 2, 3]
        assert obs.hand_detected is False
        assert not any(obs.cell_occupied), f"False ink on blank board at angle={angle}: {obs.cell_fills}"


@pytest.mark.parametrize(
    "color_bgr",
    [
        (25, 25, 25),     # black
        (200, 70, 25),    # blue
        (30, 30, 200),    # red
        (35, 160, 35),    # green
        (20, 130, 235),   # orange
    ],
)
def test_colored_markers_and_x_o_classification(color_bgr: tuple[int, int, int]) -> None:
    cam = MockCamera()
    cam.start()
    cam.shift_board(25.0, -14.0, 16.0)
    vision = BoardVision()
    settings = AppSettings()
    ref_depth = cam.capture_median_depth()

    # Test X in cell 4 (B2)
    cam.clear_board()
    cam.add_symbol(4, "X", color_bgr=color_bgr, messy=True)
    obs_x = vision.detect_board(cam.get_latest_frame(), ref_depth, settings)
    assert obs_x.cell_occupied[4] is True
    assert sum(obs_x.cell_occupied) == 1
    sym_x, conf_x, dbg_x = classify_x_or_o(obs_x.cell_ink_masks[4])
    assert sym_x == "X", f"Expected X, got {sym_x} ({dbg_x})"
    assert conf_x >= 0.55

    # Test O in cell 0 (A1)
    cam.clear_board()
    cam.add_symbol(0, "O", color_bgr=color_bgr, messy=True)
    obs_o = vision.detect_board(cam.get_latest_frame(), ref_depth, settings)
    assert obs_o.cell_occupied[0] is True
    assert sum(obs_o.cell_occupied) == 1
    sym_o, conf_o, dbg_o = classify_x_or_o(obs_o.cell_ink_masks[0])
    assert sym_o == "O", f"Expected O, got {sym_o} ({dbg_o})"
    assert conf_o >= 0.55


def test_hand_drawn_variants_classifier_suite() -> None:
    """Verify high accuracy across plus-like X, curved X, oval O, and slightly open O."""
    vision = BoardVision()
    settings = AppSettings()
    ref_depth = np.full((480, 848), 0.44, dtype=np.float32)

    cx, cy = cell_center_mm(1, 1)
    cases: list[tuple[str, list[dict]]] = [
        # Clean X
        ("X", [{"pts_mm": [(cx - 10, cy - 10), (cx + 10, cy + 10)]}, {"pts_mm": [(cx + 10, cy - 10), (cx - 10, cy + 10)]}]),
        # Asymmetric / tilted X
        ("X", [{"pts_mm": [(cx - 12, cy - 6), (cx + 11, cy + 9)]}, {"pts_mm": [(cx + 7, cy - 11), (cx - 8, cy + 11)]}]),
        # Plus-like X
        ("X", [{"pts_mm": [(cx - 11, cy), (cx + 11, cy)]}, {"pts_mm": [(cx, cy - 11), (cx, cy + 11)]}]),
        # Clean O
        ("O", [{"pts_mm": [(cx + 10 * math.cos(a), cy + 10 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 30)]}]),
        # Oval O
        ("O", [{"pts_mm": [(cx + 12 * math.cos(a), cy + 8 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 30)]}]),
        # Slightly unclosed hand-drawn O (~315 degrees)
        ("O", [{"pts_mm": [(cx + 10 * math.cos(a), cy + 10 * math.sin(a)) for a in np.linspace(0.3, 5.75, 26)]}]),
    ]

    correct = 0
    for expected, strokes in cases:
        sheet = render_synthetic_board_sheet(px_per_mm=4.0, strokes=strokes)
        frame = _make_frame_from_sheet(sheet, angle_deg=11.0)
        obs = vision.detect_board(frame, ref_depth, settings)
        assert obs.cell_occupied[4] is True
        pred, _, _ = classify_x_or_o(obs.cell_ink_masks[4])
        if pred == expected:
            correct += 1
    assert correct == len(cases)


def test_depth_hand_detection() -> None:
    vision = BoardVision()
    settings = AppSettings()
    sheet = render_synthetic_board_sheet(px_per_mm=4.0, strokes=[])
    ref_depth = np.full((480, 848), 0.44, dtype=np.float32)

    clear_frame = _make_frame_from_sheet(sheet, depth_hand=False)
    obs_clear = vision.detect_board(clear_frame, ref_depth, settings)
    assert obs_clear.hand_detected is False

    hand_frame = _make_frame_from_sheet(sheet, depth_hand=True)
    obs_hand = vision.detect_board(hand_frame, ref_depth, settings)
    assert obs_hand.hand_detected is True
    assert obs_hand.hand_area_px >= settings.hand_min_area_px
