"""FastAPI web server, WebSocket state broadcaster, MJPEG streams, and REST API."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.calibration import CalibrationError
from backend.camera import MockCamera
from backend.config import ROOT_DIR
from backend.game_engine import GameEngine
from backend.ur_client import RobotError

FRONTEND_DIR = ROOT_DIR / "frontend"

engine = GameEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    try:
        yield
    finally:
        engine.stop()


app = FastAPI(title="UR Piškvorky 3×3", lifespan=lifespan)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class JogRequest(BaseModel):
    dx_mm: float = 0.0
    dy_mm: float = 0.0
    dz_mm: float = 0.0
    lock_orientation: bool = True


class ConnectRequest(BaseModel):
    ur_ip: str | None = None
    simulate_ur: bool | None = None
    simulate_camera: bool | None = None


class SimMoveRequest(BaseModel):
    cell_idx: int
    symbol: str = "X"
    color: str = "black"
    messy: bool = False


class SimHandRequest(BaseModel):
    present: bool


class SimShiftRequest(BaseModel):
    dx_px: float = 0.0
    dy_px: float = 0.0
    angle_deg: float = 0.0


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    return engine.get_snapshot()


@app.websocket("/ws/state")
async def ws_state(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            snapshot = engine.get_snapshot()
            await websocket.send_json(snapshot)
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        return
    except Exception:
        return


async def _mjpeg_generator(kind: str):
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        jpeg = engine.get_jpeg(kind)
        if jpeg is not None:
            yield boundary + jpeg + b"\r\n"
        await asyncio.sleep(0.066)


@app.get("/api/video/{kind}")
async def video_stream(kind: str) -> StreamingResponse:
    if kind not in ("camera", "board", "debug"):
        raise HTTPException(status_code=404, detail="Neznámý stream")
    return StreamingResponse(
        _mjpeg_generator(kind),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def _handle_exc(exc: Exception) -> HTTPException:
    if isinstance(exc, (CalibrationError, RobotError, ValueError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


@app.post("/api/game/new")
async def api_new_game() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.start_new_game)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/game/stop")
async def api_stop_game() -> dict[str, Any]:
    return engine.emergency_stop()


@app.post("/api/game/resume")
async def api_resume_game() -> dict[str, Any]:
    return engine.resume_from_pause()


@app.post("/api/game/swap-symbols")
async def api_swap_symbols() -> dict[str, Any]:
    try:
        return engine.swap_symbols()
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/game/force-move")
async def api_force_move() -> dict[str, Any]:
    try:
        return engine.force_confirm_move()
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/robot/connect")
async def api_connect(req: ConnectRequest) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if req.ur_ip is not None:
        updates["ur_ip"] = req.ur_ip.strip()
    if req.simulate_ur is not None:
        updates["simulate_ur"] = req.simulate_ur
    if req.simulate_camera is not None:
        updates["simulate_camera"] = req.simulate_camera
    if updates:
        engine.store.update_settings(updates)
    await asyncio.to_thread(engine.connect_hardware)
    return {"ok": True}


@app.post("/api/robot/move-look")
async def api_move_look() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.move_to_look_pose)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/robot/jog")
async def api_jog(req: JogRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            engine.jog_robot,
            req.dx_mm,
            req.dy_mm,
            req.dz_mm,
            req.lock_orientation,
        )
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/robot/unlock")
async def api_unlock() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.unlock_robot)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/calibration/save-look")
async def api_cal_save_look() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.cal_save_look_pose)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/calibration/save-touch/{marker_id}")
async def api_cal_save_touch(marker_id: int) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.cal_save_touch_point, marker_id)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/calibration/compute")
async def api_cal_compute() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.cal_compute)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/calibration/dry-run")
async def api_cal_dry_run() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.cal_dry_run)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/calibration/reset")
async def api_cal_reset() -> dict[str, Any]:
    return engine.cal_reset()


@app.post("/api/calibration/mock-autofill")
async def api_cal_mock_autofill() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(engine.cal_mock_autofill)
    except Exception as exc:
        raise _handle_exc(exc) from exc


@app.post("/api/settings")
async def api_update_settings(updates: dict[str, Any]) -> dict[str, Any]:
    try:
        prev = engine.store.get_settings()
        new_settings = engine.store.update_settings(updates)
        if (
            prev.ur_ip != new_settings.ur_ip
            or prev.simulate_ur != new_settings.simulate_ur
            or prev.simulate_camera != new_settings.simulate_camera
        ):
            await asyncio.to_thread(engine.connect_hardware)
        return {"ok": True, "settings": new_settings.model_dump()}
    except Exception as exc:
        raise _handle_exc(exc) from exc


# -------------------- Mock Camera Testing Endpoints --------------------

COLOR_MAP_BGR: dict[str, tuple[int, int, int]] = {
    "black": (28, 28, 28),
    "blue": (195, 75, 25),
    "red": (35, 35, 200),
    "green": (40, 155, 35),
    "orange": (20, 125, 230),
}


@app.post("/api/sim/move")
async def api_sim_move(req: SimMoveRequest) -> dict[str, Any]:
    if not isinstance(engine.camera, MockCamera):
        raise HTTPException(status_code=400, detail="Simulační tahy jsou dostupné jen při zapnuté virtuální kameře.")
    if not (0 <= req.cell_idx <= 8):
        raise HTTPException(status_code=400, detail="Neplatný index pole.")
    bgr = COLOR_MAP_BGR.get(req.color, (28, 28, 28))
    engine.camera.add_symbol(req.cell_idx, req.symbol.upper(), color_bgr=bgr, messy=req.messy)
    return {"ok": True}


@app.post("/api/sim/hand")
async def api_sim_hand(req: SimHandRequest) -> dict[str, Any]:
    if not isinstance(engine.camera, MockCamera):
        raise HTTPException(status_code=400, detail="Simulace ruky je dostupná jen při zapnuté virtuální kameře.")
    engine.camera.set_hand_present(req.present)
    return {"ok": True}


@app.post("/api/sim/clear")
async def api_sim_clear() -> dict[str, Any]:
    if not isinstance(engine.camera, MockCamera):
        raise HTTPException(status_code=400, detail="Vyčištění papíru je dostupné jen při zapnuté virtuální kameře.")
    engine.camera.clear_board()
    return {"ok": True}


@app.post("/api/sim/shift-board")
async def api_sim_shift(req: SimShiftRequest) -> dict[str, Any]:
    if not isinstance(engine.camera, MockCamera):
        raise HTTPException(status_code=400, detail="Posun papíru je dostupný jen při zapnuté virtuální kameře.")
    engine.camera.shift_board(req.dx_px, req.dy_px, req.angle_deg)
    return {"ok": True}
