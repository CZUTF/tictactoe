"""Game state machine, robot motion orchestration, and calibration workflow."""

from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Any

import cv2
import numpy as np

from backend.calibration import (
    BoardMapper,
    CalibrationError,
    WorkspaceSafetyError,
    build_dry_run_points_mm,
    build_symbol_strokes,
    build_win_line_strokes,
    compute_calibration,
)
from backend.camera import BaseCamera, CameraFrame, MockCamera, RealSenseCamera
from backend.config import (
    CELL_LABELS,
    CalibrationData,
    ConfigStore,
)
from backend.game_ai import (
    check_winner,
    choose_best_move,
    idx_to_label,
    is_draw,
    other_symbol,
)
from backend.ur_client import BaseURClient, MockURRobotClient, RobotError, URRobotClient
from backend.vision import (
    BoardVision,
    VisionObservation,
    classify_x_or_o,
    render_camera_overlay,
    render_masks_debug,
    render_warped_debug,
)


class GameState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    NOT_CALIBRATED = "NOT_CALIBRATED"
    IDLE = "IDLE"
    NEED_CLEAN_BOARD = "NEED_CLEAN_BOARD"
    READY_FOR_GAME = "READY_FOR_GAME"
    WAITING_FOR_HUMAN = "WAITING_FOR_HUMAN"
    HAND_DETECTED = "HAND_DETECTED"
    CONFIRMING_MOVE = "CONFIRMING_MOVE"
    ROBOT_MOVING = "ROBOT_MOVING"
    GAME_OVER_ROBOT_WIN = "GAME_OVER_ROBOT_WIN"
    GAME_OVER_DRAW = "GAME_OVER_DRAW"
    GAME_OVER_HUMAN_WIN = "GAME_OVER_HUMAN_WIN"
    PAUSED_ERROR = "PAUSED_ERROR"


class GameEngine:
    """Thread-safe game engine connecting vision, Minimax AI, and UR robot motion."""

    def __init__(self, store: ConfigStore | None = None) -> None:
        self.store = store or ConfigStore()
        self.vision = BoardVision()

        self._lock = threading.RLock()
        self._running = False
        self._loop_thread: threading.Thread | None = None
        self._robot_thread: threading.Thread | None = None
        self._abort_event = threading.Event()

        self.robot: BaseURClient | None = None
        self.camera: BaseCamera | None = None
        self._ref_depth_m: np.ndarray | None = None

        # Live game state
        self.state: GameState = GameState.DISCONNECTED
        self.board: list[str | None] = [None] * 9
        self.human_symbol: str | None = None
        self.robot_symbol: str | None = None
        self.winning_line: tuple[int, int, int] | None = None
        self.error_message: str | None = None
        self.last_action_info: str = "Inicializováno."
        self.turn1_confidence: float | None = None
        self.turn1_debug: dict[str, float] | None = None
        self.stats = {"games_played": 0, "draws": 0, "robot_wins": 0, "human_wins": 0}

        # Stability timers
        self._candidate_cell: int | None = None
        self._candidate_since: float | None = None
        self._clean_since: float | None = None
        self._confirm_progress: float = 0.0

        # Sound / announcement event counter
        self._event_id: int = 0
        self._sound_event: str | None = None
        self._last_announced_state: GameState | None = None

        # Latest vision & JPEG frames
        self._latest_frame: CameraFrame | None = None
        self._latest_obs: VisionObservation | None = None
        self._jpeg_camera: bytes | None = None
        self._jpeg_board: bytes | None = None
        self._jpeg_debug: bytes | None = None

        self._load_ref_depth()

    def _load_ref_depth(self) -> None:
        p = self.store.resolve_ref_depth_path()
        if p.exists():
            try:
                self._ref_depth_m = np.load(p).astype(np.float32)
            except Exception:
                self._ref_depth_m = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.connect_hardware()
        self._loop_thread = threading.Thread(target=self._main_loop, name="game-engine-loop", daemon=True)
        self._loop_thread.start()

    def stop(self) -> None:
        self._running = False
        self._abort_event.set()
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2.0)
        if self._robot_thread is not None and self._robot_thread.is_alive():
            self._robot_thread.join(timeout=2.0)
        self.disconnect_hardware()

    def connect_hardware(self) -> None:
        settings = self.store.get_settings()
        with self._lock:
            self.disconnect_hardware()
            if settings.simulate_ur:
                self.robot = MockURRobotClient(ip=settings.ur_ip)
            else:
                self.robot = URRobotClient(ip=settings.ur_ip)

            if settings.simulate_camera:
                self.camera = MockCamera()
            else:
                self.camera = RealSenseCamera()

            self.robot.start()
            self.camera.start()
            self._recompute_idle_state()

    def disconnect_hardware(self) -> None:
        with self._lock:
            if self.robot is not None:
                try:
                    self.robot.stop()
                except Exception:
                    pass
                self.robot = None
            if self.camera is not None:
                try:
                    self.camera.stop()
                except Exception:
                    pass
                self.camera = None

    def _recompute_idle_state(self) -> None:
        cal = self.store.get_calibration()
        rob_ok = self.robot is not None and self.robot.get_state().connected
        cam_ok = self.camera is not None and self.camera.get_status().get("connected", False)
        if not (rob_ok and cam_ok):
            self.state = GameState.DISCONNECTED
        elif not cal.is_calibrated:
            self.state = GameState.NOT_CALIBRATED
        elif self.state in (GameState.DISCONNECTED, GameState.NOT_CALIBRATED):
            self.state = GameState.IDLE

    def _emit_sound(self, event_name: str) -> None:
        self._event_id += 1
        self._sound_event = event_name

    def _set_state(self, new_state: GameState, sound_event: str | None = None) -> None:
        if self.state != new_state:
            self.state = new_state
            if sound_event:
                self._emit_sound(sound_event)

    def _main_loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                self._step_once()
            except Exception as exc:
                with self._lock:
                    self.error_message = f"Chyba smyčky: {exc}"
                    self._set_state(GameState.PAUSED_ERROR, "error")
            dt = time.monotonic() - t0
            sleep_s = max(0.01, (1.0 / 15.0) - dt)
            time.sleep(sleep_s)

    def _step_once(self) -> None:
        settings = self.store.get_settings()
        cal = self.store.get_calibration()

        cam = self.camera
        rob = self.robot
        if cam is None or rob is None:
            with self._lock:
                self._set_state(GameState.DISCONNECTED)
            return

        frame = cam.get_latest_frame()
        rob_state = rob.get_state()
        cam_status = cam.get_status()

        if frame is not None:
            obs = self.vision.detect_board(frame, self._ref_depth_m, settings)
        else:
            obs = None

        with self._lock:
            self._latest_frame = frame
            self._latest_obs = obs

            if not rob_state.connected or not cam_status.get("connected", False):
                if self.state != GameState.ROBOT_MOVING:
                    self._set_state(GameState.DISCONNECTED)
            elif not cal.is_calibrated:
                if self.state not in (GameState.ROBOT_MOVING, GameState.PAUSED_ERROR):
                    self._set_state(GameState.NOT_CALIBRATED)
            else:
                if self.state in (GameState.DISCONNECTED, GameState.NOT_CALIBRATED):
                    self._set_state(GameState.IDLE)

            if obs is not None:
                self._process_game_logic(obs, settings, cal)

            badge = self._short_badge()

        # Encode MJPEG streams outside lock for low latency
        if frame is not None and obs is not None:
            with self._lock:
                board_copy = list(self.board)
                win_copy = self.winning_line
            cam_img = render_camera_overlay(frame, obs, board_copy, win_copy, badge)
            board_img = render_warped_debug(obs, settings)
            debug_img = render_masks_debug(frame, obs)

            ok1, buf1 = cv2.imencode(".jpg", cam_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            ok2, buf2 = cv2.imencode(".jpg", board_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            ok3, buf3 = cv2.imencode(".jpg", debug_img, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            with self._lock:
                if ok1:
                    self._jpeg_camera = buf1.tobytes()
                if ok2:
                    self._jpeg_board = buf2.tobytes()
                if ok3:
                    self._jpeg_debug = buf3.tobytes()

    def _short_badge(self) -> str:
        mapping = {
            GameState.DISCONNECTED: "Odpojeno",
            GameState.NOT_CALIBRATED: "Nutna kalibrace",
            GameState.IDLE: "Pripraven (klikni Nova hra)",
            GameState.NEED_CLEAN_BOARD: "Poloz cisty papir",
            GameState.READY_FOR_GAME: "Pripraven ke hre",
            GameState.WAITING_FOR_HUMAN: "Ceka na tah",
            GameState.HAND_DETECTED: "Ruka nad deskou",
            GameState.CONFIRMING_MOVE: "Rozpoznavam tah...",
            GameState.ROBOT_MOVING: "Robot tahne!",
            GameState.GAME_OVER_ROBOT_WIN: "Konec - Robot vyhral",
            GameState.GAME_OVER_DRAW: "Konec - Remiza",
            GameState.GAME_OVER_HUMAN_WIN: "Konec - Vyhra hrace",
            GameState.PAUSED_ERROR: "Pauza / Chyba",
        }
        return mapping.get(self.state, self.state.value)

    def _process_game_logic(
        self,
        obs: VisionObservation,
        settings: Any,
        cal: CalibrationData,
    ) -> None:
        now = time.monotonic()

        if self.state == GameState.NEED_CLEAN_BOARD:
            if obs.all_markers_visible and not obs.hand_detected:
                max_fill = max(obs.cell_fills) if obs.cell_fills else 1.0
                if max_fill < settings.empty_fill_threshold:
                    if self._clean_since is None:
                        self._clean_since = now
                    elif now - self._clean_since >= 0.45:
                        self._clean_since = None
                        self._candidate_cell = None
                        self._candidate_since = None
                        self._confirm_progress = 0.0
                        self._set_state(GameState.READY_FOR_GAME, "ready")
                        self.last_action_info = "Čistý papír připraven — dítě může začít!"
                else:
                    self._clean_since = None
            else:
                self._clean_since = None
            return

        if self.state not in (
            GameState.READY_FOR_GAME,
            GameState.WAITING_FOR_HUMAN,
            GameState.HAND_DETECTED,
            GameState.CONFIRMING_MOVE,
        ):
            return

        # Workspace safety guard
        if obs.hand_detected or not obs.all_markers_visible:
            self._candidate_cell = None
            self._candidate_since = None
            self._confirm_progress = 0.0
            if self.state != GameState.HAND_DETECTED:
                self._set_state(GameState.HAND_DETECTED)
            return

        # Workspace is clear and all 4 ArUco markers are visible
        new_cells = [i for i in range(9) if self.board[i] is None and obs.cell_occupied[i]]

        if len(new_cells) == 0:
            self._candidate_cell = None
            self._candidate_since = None
            self._confirm_progress = 0.0
            base_state = (
                GameState.READY_FOR_GAME
                if all(v is None for v in self.board)
                else GameState.WAITING_FOR_HUMAN
            )
            self._set_state(base_state)
            return

        if len(new_cells) > 1:
            labels = ", ".join(idx_to_label(i) for i in new_cells)
            self._candidate_cell = None
            self._candidate_since = None
            self._confirm_progress = 0.0
            self.error_message = (
                f"Rozpoznáno více nových tahů najednou ({labels}). "
                "Zkontroluj papír nebo práh detekce inkoustu a klikni na Pokračovat."
            )
            self._set_state(GameState.PAUSED_ERROR, "error")
            return

        cell_idx = new_cells[0]
        if self._candidate_cell != cell_idx:
            self._candidate_cell = cell_idx
            self._candidate_since = now
            self._confirm_progress = 0.0
            self._set_state(GameState.CONFIRMING_MOVE)
            return

        elapsed = now - (self._candidate_since or now)
        self._confirm_progress = float(min(1.0, elapsed / max(0.2, settings.move_stability_sec)))
        self._set_state(GameState.CONFIRMING_MOVE)

        if elapsed >= settings.move_stability_sec:
            self._commit_human_move(cell_idx, obs, settings, cal)

    def _commit_human_move(
        self,
        cell_idx: int,
        obs: VisionObservation,
        settings: Any,
        cal: CalibrationData,
    ) -> None:
        self._candidate_cell = None
        self._candidate_since = None
        self._confirm_progress = 0.0

        # Turn 1: classify X vs O automatically
        if self.human_symbol is None:
            sym, conf, debug = classify_x_or_o(obs.cell_ink_masks[cell_idx])
            self.human_symbol = sym
            self.robot_symbol = other_symbol(sym)
            self.turn1_confidence = round(conf, 3)
            self.turn1_debug = debug
            self.last_action_info = (
                f"Hráč zvolil {sym} na poli {idx_to_label(cell_idx)} "
                f"(jistota {conf*100:.0f} %), robot hraje {self.robot_symbol}."
            )
        else:
            self.last_action_info = f"Hráč zahrál {self.human_symbol} na {idx_to_label(cell_idx)}."

        self.board[cell_idx] = self.human_symbol

        winner, win_line = check_winner(self.board)
        if winner is not None:
            self.winning_line = win_line
            self.stats["games_played"] += 1
            self.stats["human_wins"] += 1
            self._set_state(GameState.GAME_OVER_HUMAN_WIN, "win")
            return

        if is_draw(self.board):
            self.stats["games_played"] += 1
            self.stats["draws"] += 1
            self._set_state(GameState.GAME_OVER_DRAW, "draw")
            return

        if obs.h_svg_to_img_undist is None:
            self.error_message = "Před tahem robota zmizely ArUco markery."
            self._set_state(GameState.PAUSED_ERROR, "error")
            return

        assert self.robot_symbol is not None
        ai_cell = choose_best_move(self.board, self.robot_symbol, randomize_ties=True)

        # Build strokes + check if AI move wins (for strike-through line)
        sim_board = list(self.board)
        sim_board[ai_cell] = self.robot_symbol
        ai_winner, ai_win_line = check_winner(sim_board)

        strokes_mm = build_symbol_strokes(
            ai_cell,
            self.robot_symbol,
            radius_mm=settings.symbol_radius_mm,
        )
        if ai_winner == self.robot_symbol and ai_win_line is not None and settings.draw_winning_line:
            strokes_mm.extend(build_win_line_strokes(ai_win_line))

        try:
            mapper = BoardMapper(cal, obs.h_svg_to_img_undist)
            approach_pose = mapper.svg_mm_to_pose(105.0, 74.0, z_offset_mm=settings.approach_height_mm)
            strokes_poses: list[tuple[list[float], list[list[float]], list[float]]] = []
            for stroke in strokes_mm:
                hover_start = mapper.svg_mm_to_pose(
                    stroke[0][0], stroke[0][1], z_offset_mm=settings.pen_up_clearance_mm
                )
                draw_pts = [
                    mapper.svg_mm_to_pose(px, py, z_offset_mm=settings.pen_down_offset_mm)
                    for px, py in stroke
                ]
                hover_end = mapper.svg_mm_to_pose(
                    stroke[-1][0], stroke[-1][1], z_offset_mm=settings.pen_up_clearance_mm
                )
                strokes_poses.append((hover_start, draw_pts, hover_end))
        except (CalibrationError, WorkspaceSafetyError) as exc:
            self.error_message = f"Bezpečnostní pojistka dráhy: {exc}"
            self._set_state(GameState.PAUSED_ERROR, "error")
            return

        assert cal.look_joints is not None
        look_joints = list(cal.look_joints)
        speed_scale = float(settings.speed_scale)
        self._set_state(GameState.ROBOT_MOVING, "move")
        self._abort_event.clear()

        def _worker() -> None:
            try:
                assert self.robot is not None
                self.robot.execute_drawing_job(
                    strokes_poses=strokes_poses,
                    approach_pose=approach_pose,
                    look_joints=look_joints,
                    speed_scale=speed_scale,
                    abort_event=self._abort_event,
                )
                time.sleep(0.25)
                # Update mock camera visual sheet if simulating camera
                if isinstance(self.camera, MockCamera):
                    assert self.robot_symbol is not None
                    self.camera.add_symbol(ai_cell, self.robot_symbol, color_bgr=(35, 45, 200))
                    if ai_winner == self.robot_symbol and ai_win_line is not None and settings.draw_winning_line:
                        self.camera.add_win_line(ai_win_line, color_bgr=(35, 45, 200))

                with self._lock:
                    self.board[ai_cell] = self.robot_symbol
                    self.last_action_info = f"Robot nakreslil {self.robot_symbol} na {idx_to_label(ai_cell)}."
                    if ai_winner == self.robot_symbol:
                        self.winning_line = ai_win_line
                        self.stats["games_played"] += 1
                        self.stats["robot_wins"] += 1
                        self._set_state(GameState.GAME_OVER_ROBOT_WIN, "robot_win")
                    elif is_draw(self.board):
                        self.stats["games_played"] += 1
                        self.stats["draws"] += 1
                        self._set_state(GameState.GAME_OVER_DRAW, "draw")
                    else:
                        self._set_state(GameState.WAITING_FOR_HUMAN, "your_turn")
            except Exception as exc:
                with self._lock:
                    self.error_message = f"Chyba při tahu robotu: {exc}"
                    self._set_state(GameState.PAUSED_ERROR, "error")

        self._robot_thread = threading.Thread(target=_worker, name="robot-draw-job", daemon=True)
        self._robot_thread.start()

    # -------------------- Public User / API Commands --------------------

    def start_new_game(self) -> dict[str, Any]:
        cal = self.store.get_calibration()
        if not cal.is_calibrated or cal.look_joints is None:
            raise CalibrationError("Nejprve dokonči kalibraci robota.")
        if self.robot is None or not self.robot.get_state().connected:
            raise RobotError("Robot není připojen.")
        if self.state == GameState.ROBOT_MOVING:
            raise RobotError("Robot právě provádí pohyb.")

        with self._lock:
            self.board = [None] * 9
            self.human_symbol = None
            self.robot_symbol = None
            self.winning_line = None
            self.error_message = None
            self.turn1_confidence = None
            self.turn1_debug = None
            self._candidate_cell = None
            self._candidate_since = None
            self._clean_since = None
            self._confirm_progress = 0.0
            self.last_action_info = "Najizdim do pohledové pozice..."

        self._abort_event.clear()
        self.robot.move_to_joints(cal.look_joints, abort_event=self._abort_event)

        with self._lock:
            self._set_state(GameState.NEED_CLEAN_BOARD)
            self.last_action_info = "Čekám na čistý papír A5..."
        return {"ok": True, "state": self.state.value}

    def emergency_stop(self) -> dict[str, Any]:
        self._abort_event.set()
        if self.robot is not None:
            self.robot.emergency_stop()
        with self._lock:
            self.error_message = "Nouzově zastaveno obsluhou (STOP)."
            self._set_state(GameState.PAUSED_ERROR, "error")
        return {"ok": True}

    def resume_from_pause(self) -> dict[str, Any]:
        with self._lock:
            if self.state != GameState.PAUSED_ERROR:
                return {"ok": True, "state": self.state.value}
            self.error_message = None
            self._candidate_cell = None
            self._candidate_since = None
            self._confirm_progress = 0.0
            if not self.store.get_calibration().is_calibrated:
                self._set_state(GameState.NOT_CALIBRATED)
            elif all(v is None for v in self.board):
                self._set_state(GameState.READY_FOR_GAME)
            else:
                self._set_state(GameState.WAITING_FOR_HUMAN)
            return {"ok": True, "state": self.state.value}

    def swap_symbols(self) -> dict[str, Any]:
        """Allow operator to correct Turn-1 X/O classification before Turn 2."""
        with self._lock:
            if self.human_symbol is None or self.robot_symbol is None:
                raise ValueError("Symboly ještě nebyly zvoleny.")
            non_empty = [i for i, v in enumerate(self.board) if v is not None]
            if len(non_empty) > 2:
                raise ValueError("Přepnutí symbolu je možné jen po prvním tahu.")
            new_h = other_symbol(self.human_symbol)
            new_r = other_symbol(self.robot_symbol)
            for i in range(9):
                if self.board[i] == self.human_symbol:
                    self.board[i] = new_h
                elif self.board[i] == self.robot_symbol:
                    self.board[i] = new_r
            self.human_symbol = new_h
            self.robot_symbol = new_r
            self.last_action_info = f"Symboly prohozeny: Hráč={new_h}, Robot={new_r}."
        return {"ok": True, "human_symbol": self.human_symbol, "robot_symbol": self.robot_symbol}

    def force_confirm_move(self) -> dict[str, Any]:
        settings = self.store.get_settings()
        cal = self.store.get_calibration()
        with self._lock:
            obs = self._latest_obs
            if obs is None or not obs.all_markers_visible:
                raise ValueError("Kamera nevidí všechny 4 ArUco markery.")
            if obs.hand_detected:
                raise ValueError("Nad deskou je detekována ruka — nelze potvrdit tah.")
            new_cells = [i for i in range(9) if self.board[i] is None and obs.cell_occupied[i]]
            if len(new_cells) != 1:
                raise ValueError(f"Musí být přesně 1 nové pole (aktuálně {len(new_cells)}).")
            self._commit_human_move(new_cells[0], obs, settings, cal)
        return {"ok": True}

    def move_to_look_pose(self) -> dict[str, Any]:
        cal = self.store.get_calibration()
        if cal.look_joints is None:
            raise CalibrationError("Pohledová pozice zatím není uložená.")
        if self.robot is None:
            raise RobotError("Robot není připojen.")
        self._abort_event.clear()
        self.robot.move_to_joints(cal.look_joints, abort_event=self._abort_event)
        return {"ok": True}

    def jog_robot(self, dx_mm: float, dy_mm: float, dz_mm: float, lock_orientation: bool = True) -> dict[str, Any]:
        if self.robot is None:
            raise RobotError("Robot není připojen.")
        if self.state == GameState.ROBOT_MOVING:
            raise RobotError("Robot právě vykonává úlohu.")
        cal = self.store.get_calibration()
        lock_ori = None
        if lock_orientation:
            touch0 = cal.cal_touch_poses.get("0")
            if touch0 and len(touch0) == 6:
                lock_ori = touch0[3:6]
        self.robot.jog_relative(dx_mm / 1000.0, dy_mm / 1000.0, dz_mm / 1000.0, lock_orientation=lock_ori)
        return {"ok": True}

    def unlock_robot(self) -> dict[str, Any]:
        if self.robot is None:
            raise RobotError("Robot není připojen.")
        msg = self.robot.unlock_protective_stop()
        return {"ok": True, "message": msg}

    # -------------------- Calibration Wizard --------------------

    def cal_save_look_pose(self) -> dict[str, Any]:
        if self.robot is None or self.camera is None:
            raise RobotError("Hardware není připojen.")
        rob_state = self.robot.get_state()
        if not rob_state.connected:
            raise RobotError("Robot UR není připojen.")

        # Average undistorted ArUco corners over up to 10 frames for rock-solid calibration
        accum: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: [], 3: []}
        deadline = time.monotonic() + 3.0
        last_ts = -1.0
        while len(accum[0]) < 10 and time.monotonic() < deadline:
            fr = self.camera.get_latest_frame()
            if fr is not None and fr.timestamp > last_ts:
                last_ts = fr.timestamp
                obs = self.vision.detect_board(fr, None, self.store.get_settings())
                if obs.all_markers_visible:
                    for mid in range(4):
                        accum[mid].append(obs.undist_corners_px[mid])
            time.sleep(0.03)

        if len(accum[0]) < 3:
            raise CalibrationError("Kamera nevidí stabilně všechny 4 ArUco markery (ID 0–3).")

        mean_corners = {
            str(mid): np.mean(np.stack(accum[mid], axis=0), axis=0).tolist()
            for mid in range(4)
        }

        ref_depth = self.camera.capture_median_depth(n_frames=15)
        if ref_depth is not None:
            ref_path = self.store.resolve_ref_depth_path()
            np.save(ref_path, ref_depth)
            self._ref_depth_m = ref_depth

        cal = self.store.get_calibration()
        cal.look_joints = list(rob_state.actual_q)
        cal.look_tcp_pose = list(rob_state.actual_tcp_pose)
        cal.cal_aruco_corners_px = mean_corners
        self.store.set_calibration(cal)

        # In mock mode, populate realistic default touch poses around camera FOV if empty? No, user or test saves them,
        # OR provide a helper in Mock mode if needed. Keep real flow clean!
        self.last_action_info = "Pohledová pozice, 4 ArUco markery i hloubková reference byly uloženy."
        return {"ok": True, "frames_averaged": len(accum[0]), "has_depth": ref_depth is not None}

    def cal_save_touch_point(self, marker_id: int) -> dict[str, Any]:
        if marker_id not in (0, 1, 2, 3):
            raise CalibrationError("ID markeru musí být 0, 1, 2 nebo 3.")
        if self.robot is None:
            raise RobotError("Robot není připojen.")
        rob_state = self.robot.get_state()
        if not rob_state.connected:
            raise RobotError("Robot UR není připojen.")

        cal = self.store.get_calibration()
        cal.cal_touch_poses[str(marker_id)] = list(rob_state.actual_tcp_pose)
        self.store.set_calibration(cal)

        if len(cal.cal_touch_poses) == 4 and cal.cal_aruco_corners_px is not None:
            return self.cal_compute()
        return {"ok": True, "saved_marker": marker_id, "computed": False}

    def cal_compute(self) -> dict[str, Any]:
        cal = self.store.get_calibration()
        if cal.cal_aruco_corners_px is None:
            raise CalibrationError("Nejprve ulož pohledovou pozici (Krok 1).")
        if len(cal.cal_touch_poses) < 4:
            raise CalibrationError("Nejprve ulož všechny 4 dotekové body ID 0–3 (Krok 2).")

        result = compute_calibration(cal.cal_aruco_corners_px, cal.cal_touch_poses)
        cal.homography_img_to_table_xy = result["homography_img_to_table_xy"]
        cal.table_plane_abc = result["table_plane_abc"]
        cal.draw_orientation = result["draw_orientation"]
        cal.calibration_error_mm = result["calibration_error_mm"]
        cal.table_plane_residual_mm = result["table_plane_residual_mm"]
        cal.orientation_diff_deg = result["orientation_diff_deg"]
        cal.workspace_bounds_xy = result["workspace_bounds_xy"]
        self.store.set_calibration(cal)

        with self._lock:
            if self.state == GameState.NOT_CALIBRATED:
                self._set_state(GameState.IDLE)
            self.last_action_info = (
                f"Kalibrace spočítána! Max odchylka rozměru: {result['calibration_error_mm']:.2f} mm, "
                f"rovinnost: {result['table_plane_residual_mm']:.2f} mm."
            )
        return {"ok": True, "computed": True, **result}

    def cal_dry_run(self) -> dict[str, Any]:
        cal = self.store.get_calibration()
        settings = self.store.get_settings()
        if not cal.is_calibrated or cal.look_joints is None:
            raise CalibrationError("Kalibrace není dokončena.")
        if self.robot is None or not self.robot.get_state().connected:
            raise RobotError("Robot není připojen.")
        if self.state == GameState.ROBOT_MOVING:
            raise RobotError("Robot právě provádí pohyb.")

        with self._lock:
            obs = self._latest_obs
            if obs is None or not obs.all_markers_visible or obs.h_svg_to_img_undist is None:
                raise CalibrationError("Kamera musí vidět všechny 4 ArUco markery pro suchý test.")
            h_live = obs.h_svg_to_img_undist.copy()

        mapper = BoardMapper(cal, h_live)
        approach_pose = mapper.svg_mm_to_pose(105.0, 74.0, z_offset_mm=settings.approach_height_mm)
        hover_poses = [
            mapper.svg_mm_to_pose(x_mm, y_mm, z_offset_mm=15.0)
            for _, (x_mm, y_mm) in build_dry_run_points_mm()
        ]

        look_joints = list(cal.look_joints)
        speed_scale = float(settings.speed_scale)
        with self._lock:
            self._set_state(GameState.ROBOT_MOVING)
            self.last_action_info = "Suchý test: robot najíždí 15 mm nad rohy a střed B2..."
        self._abort_event.clear()

        def _worker() -> None:
            try:
                assert self.robot is not None
                self.robot.execute_hover_tour(
                    hover_poses=hover_poses,
                    approach_pose=approach_pose,
                    look_joints=look_joints,
                    speed_scale=speed_scale,
                    abort_event=self._abort_event,
                )
                with self._lock:
                    self._set_state(GameState.IDLE)
                    self.last_action_info = "Suchý test úspěšně dokončen."
            except Exception as exc:
                with self._lock:
                    self.error_message = f"Chyba při suchém testu: {exc}"
                    self._set_state(GameState.PAUSED_ERROR, "error")

        self._robot_thread = threading.Thread(target=_worker, name="robot-dry-run", daemon=True)
        self._robot_thread.start()
        return {"ok": True}

    def cal_reset(self) -> dict[str, Any]:
        self.store.set_calibration(CalibrationData())
        with self._lock:
            self._set_state(GameState.NOT_CALIBRATED)
            self.last_action_info = "Kalibrace vymazána."
        return {"ok": True}

    def cal_mock_autofill(self) -> dict[str, Any]:
        """Helper for simulator mode: captures look pose and generates matching synthetic touch points."""
        if not isinstance(self.robot, MockURRobotClient):
            raise RobotError("Automatické vyplnění doteků je dostupné jen v režimu simulátoru UR.")
        self.cal_save_look_pose()
        # Table center around X=0.35, Y=-0.15, Z=0.05 in simulated robot coordinates
        svg_centers = [(21.0, 21.0), (189.0, 21.0), (189.0, 127.0), (21.0, 127.0)]
        cal = self.store.get_calibration()
        for mid, (sx, sy) in enumerate(svg_centers):
            rx = 0.245 + (sx / 1000.0)
            ry = -0.224 + (sy / 1000.0)
            rz = 0.050
            cal.cal_touch_poses[str(mid)] = [rx, ry, rz, 2.221, -2.221, 0.0]
        self.store.set_calibration(cal)
        return self.cal_compute()

    # -------------------- Snapshot & Streams --------------------

    def get_jpeg(self, kind: str) -> bytes | None:
        with self._lock:
            if kind == "camera":
                return self._jpeg_camera
            if kind == "board":
                return self._jpeg_board
            if kind == "debug":
                return self._jpeg_debug
            return None

    def get_snapshot(self) -> dict[str, Any]:
        settings = self.store.get_settings()
        cal = self.store.get_calibration()
        rob_state = self.robot.get_state().to_dict() if self.robot is not None else {"connected": False}
        cam_status = self.camera.get_status() if self.camera is not None else {"connected": False}

        with self._lock:
            obs = self._latest_obs
            title, subtitle, color = self._status_presentation()
            return {
                "state": self.state.value,
                "status_title": title,
                "status_subtitle": subtitle,
                "status_color": color,
                "board": list(self.board),
                "human_symbol": self.human_symbol,
                "robot_symbol": self.robot_symbol,
                "winning_line": list(self.winning_line) if self.winning_line is not None else None,
                "confirm_progress": round(self._confirm_progress, 3),
                "candidate_cell": self._candidate_cell,
                "hand_detected": obs.hand_detected if obs is not None else False,
                "hand_area_px": obs.hand_area_px if obs is not None else 0,
                "markers_found": list(obs.markers_found_ids) if obs is not None else [],
                "all_markers_visible": obs.all_markers_visible if obs is not None else False,
                "cell_fills": [round(float(x), 4) for x in obs.cell_fills] if obs is not None else [0.0] * 9,
                "cell_labels": [lbl for row in CELL_LABELS for lbl in row],
                "turn1_confidence": self.turn1_confidence,
                "turn1_debug": self.turn1_debug,
                "error_message": self.error_message,
                "last_action_info": self.last_action_info,
                "stats": dict(self.stats),
                "robot_state": rob_state,
                "camera_state": cam_status,
                "calibration": {
                    "is_calibrated": cal.is_calibrated,
                    "has_look_pose": cal.look_joints is not None,
                    "touch_saved_ids": sorted(int(k) for k in cal.cal_touch_poses.keys()),
                    "calibration_error_mm": (
                        round(cal.calibration_error_mm, 2) if cal.calibration_error_mm is not None else None
                    ),
                    "table_plane_residual_mm": (
                        round(cal.table_plane_residual_mm, 2) if cal.table_plane_residual_mm is not None else None
                    ),
                    "orientation_diff_deg": (
                        round(cal.orientation_diff_deg, 2) if cal.orientation_diff_deg is not None else None
                    ),
                    "look_joints": cal.look_joints,
                    "draw_orientation": cal.draw_orientation,
                },
                "settings": settings.model_dump(),
                "event_id": self._event_id,
                "sound_event": self._sound_event,
            }

    def _status_presentation(self) -> tuple[str, str, str]:
        hs = self.human_symbol or "X nebo O"
        rs = self.robot_symbol or "symbol"
        table = {
            GameState.DISCONNECTED: (
                "Odpojeno od hardwaru",
                "Zkontroluj připojení robota UR a kamery RealSense D435i v záložce Kalibrace.",
                "slate",
            ),
            GameState.NOT_CALIBRATED: (
                "Robot není zkalibrovaný",
                "Přejdi do záložky Kalibrace a nastavení a proveď jednorázovou kalibraci.",
                "amber",
            ),
            GameState.IDLE: (
                "Připraven spustit hru",
                "Polož čistý papír A5 na stůl a klikni na tlačítko Nová hra.",
                "blue",
            ),
            GameState.NEED_CLEAN_BOARD: (
                "Polož čistý papír A5",
                "Ujisti se, že jsou vidět všechny 4 rohové značky a pole jsou prázdná.",
                "blue",
            ),
            GameState.READY_FOR_GAME: (
                "Připraven ke hře!",
                "Jsi na tahu — nakresli libovolnou fixou X nebo O do volného políčka.",
                "green",
            ),
            GameState.WAITING_FOR_HUMAN: (
                f"Jsi na tahu ({hs})!",
                f"Nakresli svůj symbol {hs} do volného políčka a dej ruku pryč.",
                "green",
            ),
            GameState.HAND_DETECTED: (
                "Pozor, ruka nad deskou",
                "Až dokreslíš tah, oddal ruku i fixu z prostoru nad papírem.",
                "orange",
            ),
            GameState.CONFIRMING_MOVE: (
                "Vidím nový tah…",
                "Chvilku počkej a drž ruce mimo desku, potvrzuji tah.",
                "teal",
            ),
            GameState.ROBOT_MOVING: (
                f"Pozor, robot táhne ({rs})!",
                "Ruce pryč od stolu — robot právě kreslí svůj tah.",
                "indigo",
            ),
            GameState.GAME_OVER_ROBOT_WIN: (
                "Konec hry — Robot vyhrál!",
                "Vyměň papír za čistý a klikni na Nová hra.",
                "gold",
            ),
            GameState.GAME_OVER_DRAW: (
                "Konec hry — Remíza!",
                "Skvělá partie! Vyměň papír za čistý a klikni na Nová hra.",
                "sky",
            ),
            GameState.GAME_OVER_HUMAN_WIN: (
                "Konec hry — Vyhrál jsi!",
                "Vyměň papír za čistý a klikni na Nová hra.",
                "emerald",
            ),
            GameState.PAUSED_ERROR: (
                "Pozastaveno / Vyžaduje pozornost",
                self.error_message or "Zkontroluj stav robota a klikni na Pokračovat.",
                "red",
            ),
        }
        return table.get(self.state, (self.state.value, "", "slate"))
