"""In-process full-lifecycle integration test for GameEngine with simulated UR + camera."""

from __future__ import annotations

import time
from pathlib import Path

from backend.camera import MockCamera
from backend.config import ConfigStore
from backend.game_engine import GameEngine, GameState


def test_game_engine_full_lifecycle(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "calibration.json")
    store.update_settings(
        {
            "simulate_ur": True,
            "simulate_camera": True,
            "move_stability_sec": 0.3,
        }
    )
    engine = GameEngine(store=store)
    engine.start()
    try:
        # Wait for first camera observation & NOT_CALIBRATED state
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if engine.state == GameState.NOT_CALIBRATED and engine.get_jpeg("camera") is not None:
                break
            time.sleep(0.05)
        assert engine.state == GameState.NOT_CALIBRATED

        # Calibrate via mock autofill and start new game
        cal_res = engine.cal_mock_autofill()
        assert cal_res["ok"] and cal_res["computed"]
        engine.start_new_game()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if engine.state == GameState.READY_FOR_GAME:
                break
            time.sleep(0.05)
        assert engine.state == GameState.READY_FOR_GAME

        # Verify depth hand obstruction pauses move detection
        assert isinstance(engine.camera, MockCamera)
        engine.camera.set_hand_present(True)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if engine.state == GameState.HAND_DETECTED:
                break
            time.sleep(0.05)
        assert engine.state == GameState.HAND_DETECTED

        engine.camera.set_hand_present(False)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if engine.state == GameState.READY_FOR_GAME:
                break
            time.sleep(0.05)
        assert engine.state == GameState.READY_FOR_GAME

        # Human draws 'X' in A1 (idx 0) with blue marker
        engine.camera.add_symbol(0, "X", color_bgr=(200, 70, 25))
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if engine.state == GameState.WAITING_FOR_HUMAN and engine.board[4] == "O":
                break
            time.sleep(0.05)

        assert engine.state == GameState.WAITING_FOR_HUMAN
        assert engine.human_symbol == "X"
        assert engine.robot_symbol == "O"
        assert engine.board[0] == "X"
        assert engine.board[4] == "O"

        # Verify all 3 MJPEG buffers contain valid JPEG images
        for kind in ("camera", "board", "debug"):
            buf = engine.get_jpeg(kind)
            assert buf is not None and len(buf) > 500
            assert buf.startswith(b"\xff\xd8"), f"{kind} JPEG missing SOI header"
    finally:
        engine.stop()
