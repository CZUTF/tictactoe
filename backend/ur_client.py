"""Universal Robots CB3 (URSoftware 3.15.8) client + Mock UR simulator."""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

RTDE_PORT = 30004
SECONDARY_PORT = 30002
DASHBOARD_PORT = 29999

RTDE_REQUEST_PROTOCOL_VERSION = 86  # 'V'
RTDE_CONTROL_PACKAGE_SETUP_OUTPUTS = 79  # 'O'
RTDE_CONTROL_PACKAGE_START = 83  # 'S'
RTDE_DATA_PACKAGE = 85  # 'U'
RTDE_TEXT_MESSAGE = 77  # 'M'

RTDE_TYPE_STRUCT: dict[str, tuple[str, int]] = {
    "BOOL": ("?", 1),
    "UINT8": ("B", 1),
    "UINT32": ("I", 1),
    "UINT64": ("Q", 1),
    "INT32": ("i", 1),
    "DOUBLE": ("d", 1),
    "VECTOR3D": ("3d", 3),
    "VECTOR6D": ("6d", 6),
    "VECTOR6INT32": ("6i", 6),
    "VECTOR6UINT32": ("6I", 6),
}

ROBOT_MODE_NAMES: dict[int, str] = {
    -1: "NO_CONTROLLER",
    0: "DISCONNECTED",
    1: "CONFIRM_SAFETY",
    2: "BOOTING",
    3: "POWER_OFF",
    4: "POWER_ON",
    5: "IDLE",
    6: "BACKDRIVE",
    7: "RUNNING",
    8: "UPDATING_FIRMWARE",
}

SAFETY_MODE_NAMES: dict[int, str] = {
    1: "NORMAL",
    2: "REDUCED",
    3: "PROTECTIVE_STOP",
    4: "RECOVERY",
    5: "SAFEGUARD_STOP",
    6: "SYSTEM_EMERGENCY_STOP",
    7: "ROBOT_EMERGENCY_STOP",
    8: "VIOLATION",
    9: "FAULT",
}

RUNTIME_STATE_NAMES: dict[int, str] = {
    0: "STOPPING",
    1: "STOPPED",
    2: "PLAYING",
    3: "PAUSING",
    4: "PAUSED",
    5: "RESUMING",
}


class RobotError(RuntimeError):
    """Base error for UR communication or execution."""


class RobotSafetyError(RobotError):
    """Raised when the robot enters protective stop, emergency stop, or fault."""


@dataclass
class RobotState:
    connected: bool = False
    simulated: bool = False
    ip: str = "192.168.10.3"
    timestamp: float = 0.0
    actual_q: list[float] = field(default_factory=lambda: [0.0] * 6)
    actual_tcp_pose: list[float] = field(default_factory=lambda: [0.0] * 6)
    actual_tcp_speed: list[float] = field(default_factory=lambda: [0.0] * 6)
    robot_mode: int = 0
    safety_mode: int = 1
    runtime_state: int = 1
    last_error: str | None = None

    def to_dict(self) -> dict:
        return {
            "connected": self.connected,
            "simulated": self.simulated,
            "ip": self.ip,
            "timestamp": round(self.timestamp, 3),
            "actual_q": [round(float(v), 5) for v in self.actual_q],
            "actual_tcp_pose": [round(float(v), 5) for v in self.actual_tcp_pose],
            "actual_tcp_speed": [round(float(v), 5) for v in self.actual_tcp_speed],
            "robot_mode": self.robot_mode,
            "robot_mode_name": ROBOT_MODE_NAMES.get(self.robot_mode, str(self.robot_mode)),
            "safety_mode": self.safety_mode,
            "safety_mode_name": SAFETY_MODE_NAMES.get(self.safety_mode, str(self.safety_mode)),
            "runtime_state": self.runtime_state,
            "runtime_state_name": RUNTIME_STATE_NAMES.get(self.runtime_state, str(self.runtime_state)),
            "last_error": self.last_error,
        }


class BaseURClient(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def get_state(self) -> RobotState: ...
    def move_to_joints(self, joints: list[float], a: float = 0.6, v: float = 0.5, abort_event: threading.Event | None = None) -> None: ...
    def jog_relative(self, dx_m: float, dy_m: float, dz_m: float, lock_orientation: list[float] | None = None) -> None: ...
    def execute_drawing_job(
        self,
        strokes_poses: list[tuple[list[float], list[list[float]], list[float]]],
        approach_pose: list[float],
        look_joints: list[float],
        speed_scale: float,
        abort_event: threading.Event | None = None,
    ) -> None: ...
    def execute_hover_tour(
        self,
        hover_poses: list[list[float]],
        approach_pose: list[float],
        look_joints: list[float],
        speed_scale: float,
        abort_event: threading.Event | None = None,
    ) -> None: ...
    def emergency_stop(self) -> None: ...
    def unlock_protective_stop(self) -> str: ...


def _fmt_pose(p: list[float]) -> str:
    return "p[" + ", ".join(f"{float(v):.6f}" for v in p) + "]"


def _fmt_joints(q: list[float]) -> str:
    return "[" + ", ".join(f"{float(v):.6f}" for v in q) + "]"


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Spojení s robotem bylo uzavřeno.")
        buf.extend(chunk)
    return bytes(buf)


def _rtde_send(sock: socket.socket, pkg_type: int, payload: bytes = b"") -> None:
    size = 3 + len(payload)
    header = struct.pack(">HB", size, pkg_type)
    sock.sendall(header + payload)


def _rtde_recv(sock: socket.socket) -> tuple[int, bytes]:
    header = _recv_exact(sock, 3)
    size, pkg_type = struct.unpack(">HB", header)
    payload_len = max(0, size - 3)
    payload = _recv_exact(sock, payload_len) if payload_len > 0 else b""
    return pkg_type, payload


class URRobotClient:
    """Real Universal Robots CB3 (3.15.8) client using RTDE (30004), URScript (30002), Dashboard (29999)."""

    OUTPUT_FIELDS = [
        "timestamp",
        "actual_q",
        "actual_TCP_pose",
        "actual_TCP_speed",
        "robot_mode",
        "safety_mode",
        "runtime_state",
    ]

    def __init__(self, ip: str = "192.168.10.3") -> None:
        self.ip = ip
        self._state = RobotState(ip=ip, simulated=False)
        self._state_lock = threading.Lock()
        self._motion_lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._rtde_sock: socket.socket | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._rtde_loop, name="ur-rtde-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._rtde_sock is not None:
            try:
                self._rtde_sock.close()
            except OSError:
                pass
            self._rtde_sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._state_lock:
            self._state.connected = False

    def get_state(self) -> RobotState:
        with self._state_lock:
            return RobotState(
                connected=self._state.connected,
                simulated=False,
                ip=self._state.ip,
                timestamp=self._state.timestamp,
                actual_q=list(self._state.actual_q),
                actual_tcp_pose=list(self._state.actual_tcp_pose),
                actual_tcp_speed=list(self._state.actual_tcp_speed),
                robot_mode=self._state.robot_mode,
                safety_mode=self._state.safety_mode,
                runtime_state=self._state.runtime_state,
                last_error=self._state.last_error,
            )

    def _rtde_loop(self) -> None:
        while self._running:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(3.0)
                sock.connect((self.ip, RTDE_PORT))
                self._rtde_sock = sock

                # 1. Negotiate protocol v2
                _rtde_send(sock, RTDE_REQUEST_PROTOCOL_VERSION, struct.pack(">H", 2))
                ptype, payload = _rtde_recv(sock)
                if ptype != RTDE_REQUEST_PROTOCOL_VERSION or not payload or payload[0] != 1:
                    raise RobotError("UR RTDE odmítl protokol verze 2.")

                # 2. Setup output recipe at 25 Hz
                fields_csv = ",".join(self.OUTPUT_FIELDS).encode("ascii")
                _rtde_send(sock, RTDE_CONTROL_PACKAGE_SETUP_OUTPUTS, struct.pack(">d", 25.0) + fields_csv)
                ptype, payload = _rtde_recv(sock)
                if ptype != RTDE_CONTROL_PACKAGE_SETUP_OUTPUTS or len(payload) < 2:
                    raise RobotError("UR RTDE selhalo nastavení výstupních proměnných.")
                recipe_id = payload[0]
                type_names = payload[1:].decode("ascii").split(",")
                if len(type_names) != len(self.OUTPUT_FIELDS) or any(
                    t in ("NOT_FOUND", "IN_USE") for t in type_names
                ):
                    raise RobotError(f"Neplatná RTDE výstupní pole: {type_names}")

                fmt_parts = [">"]
                field_counts: list[int] = []
                for tname in type_names:
                    fmt, cnt = RTDE_TYPE_STRUCT[tname]
                    fmt_parts.append(fmt)
                    field_counts.append(cnt)
                unpacker = struct.Struct("".join(fmt_parts))

                # 3. Start streaming
                _rtde_send(sock, RTDE_CONTROL_PACKAGE_START)
                ptype, payload = _rtde_recv(sock)
                if ptype != RTDE_CONTROL_PACKAGE_START or not payload or payload[0] != 1:
                    raise RobotError("UR RTDE nepovolilo start streamu.")

                with self._state_lock:
                    self._state.connected = True
                    self._state.last_error = None

                while self._running:
                    ptype, payload = _rtde_recv(sock)
                    if ptype == RTDE_DATA_PACKAGE:
                        if not payload or payload[0] != recipe_id:
                            continue
                        values = unpacker.unpack(payload[1:])
                        idx = 0
                        parsed: dict[str, object] = {}
                        for name, cnt in zip(self.OUTPUT_FIELDS, field_counts):
                            if cnt == 1:
                                parsed[name] = values[idx]
                            else:
                                parsed[name] = list(values[idx : idx + cnt])
                            idx += cnt
                        with self._state_lock:
                            self._state.connected = True
                            self._state.timestamp = float(parsed["timestamp"])  # type: ignore[arg-type]
                            self._state.actual_q = list(parsed["actual_q"])  # type: ignore[arg-type]
                            self._state.actual_tcp_pose = list(parsed["actual_TCP_pose"])  # type: ignore[arg-type]
                            self._state.actual_tcp_speed = list(parsed["actual_TCP_speed"])  # type: ignore[arg-type]
                            self._state.robot_mode = int(parsed["robot_mode"])  # type: ignore[arg-type]
                            self._state.safety_mode = int(parsed["safety_mode"])  # type: ignore[arg-type]
                            self._state.runtime_state = int(parsed["runtime_state"])  # type: ignore[arg-type]
                    elif ptype == RTDE_TEXT_MESSAGE:
                        continue
            except Exception as exc:
                with self._state_lock:
                    self._state.connected = False
                    self._state.last_error = str(exc)
                time.sleep(1.5)
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                self._rtde_sock = None

    def dashboard_cmd(self, cmd: str) -> str:
        with socket.create_connection((self.ip, DASHBOARD_PORT), timeout=3.0) as sock:
            sock.settimeout(3.0)
            _ = sock.recv(1024)  # Banner
            sock.sendall((cmd.strip() + "\n").encode("utf-8"))
            resp = sock.recv(1024).decode("utf-8", errors="replace").strip()
            return resp

    def send_urscript(self, script: str) -> None:
        if not script.endswith("\n"):
            script += "\n"
        with socket.create_connection((self.ip, SECONDARY_PORT), timeout=3.0) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(script.encode("utf-8"))

    def _ensure_ready(self) -> RobotState:
        st = self.get_state()
        if not st.connected:
            raise RobotError(f"Robot UR ({self.ip}) není připojen.")
        if st.safety_mode >= 3:
            name = SAFETY_MODE_NAMES.get(st.safety_mode, str(st.safety_mode))
            raise RobotSafetyError(f"Robot je v bezpečnostním stavu: {name}.")
        if st.robot_mode != 7:
            mode_name = ROBOT_MODE_NAMES.get(st.robot_mode, str(st.robot_mode))
            raise RobotError(f"Robot není ve stavu RUNNING (aktuálně {mode_name}).")
        return st

    def _wait_for_motion_done(
        self,
        timeout_s: float = 45.0,
        abort_event: threading.Event | None = None,
    ) -> None:
        start_t = time.monotonic()
        saw_playing = False

        # Wait up to 0.6 s for PLAYING or finish immediately if ultra-short move already ran
        while time.monotonic() - start_t < 0.6:
            if abort_event is not None and abort_event.is_set():
                self.emergency_stop()
                raise RobotError("Pohyb robotu byl přerušen obsluhou (STOP).")
            st = self.get_state()
            if st.safety_mode >= 3:
                name = SAFETY_MODE_NAMES.get(st.safety_mode, str(st.safety_mode))
                raise RobotSafetyError(f"Bezpečnostní zastavení robotu: {name}")
            if st.runtime_state == 2:
                saw_playing = True
                break
            speed_mag = max(abs(v) for v in st.actual_tcp_speed)
            if speed_mag > 0.005:
                saw_playing = True
                break
            time.sleep(0.04)

        if not saw_playing:
            # Give a tiny grace period and check safety; ultra-short moves can finish < 40 ms
            time.sleep(0.08)
            st = self.get_state()
            if st.safety_mode >= 3:
                raise RobotSafetyError(
                    f"Bezpečnostní zastavení robotu: {SAFETY_MODE_NAMES.get(st.safety_mode, st.safety_mode)}"
                )
            if st.runtime_state != 2:
                return

        still_start = time.monotonic()
        while time.monotonic() - start_t < timeout_s:
            if abort_event is not None and abort_event.is_set():
                self.emergency_stop()
                raise RobotError("Pohyb robotu byl přerušen obsluhou (STOP).")
            st = self.get_state()
            if not st.connected:
                raise RobotError("Ztraceno spojení s robotem během pohybu.")
            if st.safety_mode >= 3:
                name = SAFETY_MODE_NAMES.get(st.safety_mode, str(st.safety_mode))
                raise RobotSafetyError(f"Bezpečnostní zastavení robotu: {name}")
            speed_mag = max(abs(v) for v in st.actual_tcp_speed)
            if st.runtime_state != 2 and speed_mag < 0.005:
                return
            if time.monotonic() - still_start > timeout_s:
                break
            time.sleep(0.04)
        raise RobotError("Vypršel časový limit pro dokončení pohybu robotu.")

    def move_to_joints(
        self,
        joints: list[float],
        a: float = 0.6,
        v: float = 0.5,
        abort_event: threading.Event | None = None,
    ) -> None:
        with self._motion_lock:
            self._ensure_ready()
            script = (
                "def ttt_movej():\n"
                f"  movej({_fmt_joints(joints)}, a={a:.3f}, v={v:.3f})\n"
                "end\n"
            )
            self.send_urscript(script)
            self._wait_for_motion_done(timeout_s=30.0, abort_event=abort_event)

    def jog_relative(
        self,
        dx_m: float,
        dy_m: float,
        dz_m: float,
        lock_orientation: list[float] | None = None,
    ) -> None:
        with self._motion_lock:
            st = self._ensure_ready()
            pose = list(st.actual_tcp_pose)
            pose[0] += float(dx_m)
            pose[1] += float(dy_m)
            pose[2] += float(dz_m)
            if lock_orientation is not None and len(lock_orientation) == 3:
                pose[3:6] = [float(v) for v in lock_orientation]
            script = (
                "def ttt_jog():\n"
                f"  movel({_fmt_pose(pose)}, a=0.200, v=0.060)\n"
                "end\n"
            )
            self.send_urscript(script)
            self._wait_for_motion_done(timeout_s=15.0)

    def execute_drawing_job(
        self,
        strokes_poses: list[tuple[list[float], list[list[float]], list[float]]],
        approach_pose: list[float],
        look_joints: list[float],
        speed_scale: float,
        abort_event: threading.Event | None = None,
    ) -> None:
        ja = round(0.60 * speed_scale, 3)
        jv = round(0.50 * speed_scale, 3)
        ta = round(0.30 * speed_scale, 3)
        tv = round(0.12 * speed_scale, 3)
        da = round(0.25 * speed_scale, 3)
        dv = round(0.07 * speed_scale, 3)

        lines = [
            "def ttt_draw():",
            f"  movej({_fmt_pose(approach_pose)}, a={ja:.3f}, v={jv:.3f})",
        ]
        for hover_start, draw_pts, hover_end in strokes_poses:
            lines.append(f"  movel({_fmt_pose(hover_start)}, a={ta:.3f}, v={tv:.3f})")
            if len(draw_pts) == 1:
                lines.append(f"  movel({_fmt_pose(draw_pts[0])}, a={da:.3f}, v={dv:.3f})")
            else:
                # First point exact, middle points dynamic safe blend radius (< 0.35 * segment length), last point exact
                lines.append(f"  movel({_fmt_pose(draw_pts[0])}, a={da:.3f}, v={dv:.3f})")
                for i in range(1, len(draw_pts) - 1):
                    d_prev = math.dist(draw_pts[i - 1][:3], draw_pts[i][:3])
                    d_next = math.dist(draw_pts[i][:3], draw_pts[i + 1][:3])
                    r = min(0.0012, 0.35 * min(d_prev, d_next))
                    if r >= 0.0003:
                        lines.append(f"  movel({_fmt_pose(draw_pts[i])}, a={da:.3f}, v={dv:.3f}, r={r:.5f})")
                    else:
                        lines.append(f"  movel({_fmt_pose(draw_pts[i])}, a={da:.3f}, v={dv:.3f})")
                lines.append(f"  movel({_fmt_pose(draw_pts[-1])}, a={da:.3f}, v={dv:.3f})")
            lines.append(f"  movel({_fmt_pose(hover_end)}, a={ta:.3f}, v={tv:.3f})")

        lines.append(f"  movel({_fmt_pose(approach_pose)}, a={ta:.3f}, v={tv:.3f})")
        lines.append(f"  movej({_fmt_joints(look_joints)}, a={ja:.3f}, v={jv:.3f})")
        lines.append("end")
        script = "\n".join(lines) + "\n"

        with self._motion_lock:
            self._ensure_ready()
            self.send_urscript(script)
            self._wait_for_motion_done(timeout_s=60.0, abort_event=abort_event)

    def execute_hover_tour(
        self,
        hover_poses: list[list[float]],
        approach_pose: list[float],
        look_joints: list[float],
        speed_scale: float,
        abort_event: threading.Event | None = None,
    ) -> None:
        ja = round(0.60 * speed_scale, 3)
        jv = round(0.50 * speed_scale, 3)
        ta = round(0.25 * speed_scale, 3)
        tv = round(0.10 * speed_scale, 3)

        lines = [
            "def ttt_dry_run():",
            f"  movej({_fmt_pose(approach_pose)}, a={ja:.3f}, v={jv:.3f})",
        ]
        for hp in hover_poses:
            lines.append(f"  movel({_fmt_pose(hp)}, a={ta:.3f}, v={tv:.3f})")
            lines.append("  sleep(0.5)")
        lines.append(f"  movel({_fmt_pose(approach_pose)}, a={ta:.3f}, v={tv:.3f})")
        lines.append(f"  movej({_fmt_joints(look_joints)}, a={ja:.3f}, v={jv:.3f})")
        lines.append("end")
        script = "\n".join(lines) + "\n"

        with self._motion_lock:
            self._ensure_ready()
            self.send_urscript(script)
            self._wait_for_motion_done(timeout_s=60.0, abort_event=abort_event)

    def emergency_stop(self) -> None:
        try:
            self.send_urscript("stopj(2.0)\n")
        except Exception:
            pass
        try:
            self.dashboard_cmd("stop")
        except Exception:
            pass

    def unlock_protective_stop(self) -> str:
        r1 = self.dashboard_cmd("close safety popup")
        r2 = self.dashboard_cmd("unlock protective stop")
        return f"{r1}; {r2}"


class MockURRobotClient:
    """In-memory UR simulator with smooth motion timing for testing without hardware."""

    DEFAULT_LOOK_JOINTS = [0.0, -1.5708, 1.35, -1.35, -1.5708, 0.0]
    DEFAULT_LOOK_POSE = [0.35, -0.15, 0.45, 2.221, -2.221, 0.0]

    def __init__(self, ip: str = "192.168.10.3") -> None:
        self.ip = ip
        self._lock = threading.Lock()
        self._state = RobotState(
            connected=False,
            simulated=True,
            ip=ip,
            actual_q=list(self.DEFAULT_LOOK_JOINTS),
            actual_tcp_pose=list(self.DEFAULT_LOOK_POSE),
            actual_tcp_speed=[0.0] * 6,
            robot_mode=7,
            safety_mode=1,
            runtime_state=1,
        )

    def start(self) -> None:
        with self._lock:
            self._state.connected = True
            self._state.timestamp = time.monotonic()

    def stop(self) -> None:
        with self._lock:
            self._state.connected = False
            self._state.runtime_state = 1
            self._state.actual_tcp_speed = [0.0] * 6

    def get_state(self) -> RobotState:
        with self._lock:
            self._state.timestamp = time.monotonic()
            return RobotState(
                connected=self._state.connected,
                simulated=True,
                ip=self._state.ip,
                timestamp=self._state.timestamp,
                actual_q=list(self._state.actual_q),
                actual_tcp_pose=list(self._state.actual_tcp_pose),
                actual_tcp_speed=list(self._state.actual_tcp_speed),
                robot_mode=self._state.robot_mode,
                safety_mode=self._state.safety_mode,
                runtime_state=self._state.runtime_state,
                last_error=self._state.last_error,
            )

    def _animate_pose(
        self,
        target_pose: list[float],
        duration_s: float,
        abort_event: threading.Event | None = None,
    ) -> None:
        with self._lock:
            start_pose = list(self._state.actual_tcp_pose)
            self._state.runtime_state = 2
        steps = max(2, int(duration_s / 0.03))
        for i in range(1, steps + 1):
            if abort_event is not None and abort_event.is_set():
                with self._lock:
                    self._state.runtime_state = 1
                    self._state.actual_tcp_speed = [0.0] * 6
                raise RobotError("Pohyb robotu byl přerušen obsluhou (STOP).")
            alpha = i / steps
            cur = [start_pose[k] + (target_pose[k] - start_pose[k]) * alpha for k in range(6)]
            vel = [(target_pose[k] - start_pose[k]) / max(duration_s, 0.05) for k in range(6)]
            with self._lock:
                self._state.actual_tcp_pose = cur
                self._state.actual_tcp_speed = vel
            time.sleep(duration_s / steps)
        with self._lock:
            self._state.actual_tcp_pose = list(target_pose)
            self._state.actual_tcp_speed = [0.0] * 6

    def move_to_joints(
        self,
        joints: list[float],
        a: float = 0.6,
        v: float = 0.5,
        abort_event: threading.Event | None = None,
    ) -> None:
        with self._lock:
            start_q = list(self._state.actual_q)
            self._state.runtime_state = 2
        steps = 8
        for i in range(1, steps + 1):
            if abort_event is not None and abort_event.is_set():
                with self._lock:
                    self._state.runtime_state = 1
                raise RobotError("Pohyb robotu byl přerušen obsluhou (STOP).")
            alpha = i / steps
            with self._lock:
                self._state.actual_q = [start_q[k] + (joints[k] - start_q[k]) * alpha for k in range(6)]
            time.sleep(0.03)
        with self._lock:
            self._state.actual_q = list(joints)
            self._state.runtime_state = 1

    def jog_relative(
        self,
        dx_m: float,
        dy_m: float,
        dz_m: float,
        lock_orientation: list[float] | None = None,
    ) -> None:
        with self._lock:
            target = list(self._state.actual_tcp_pose)
        target[0] += dx_m
        target[1] += dy_m
        target[2] += dz_m
        if lock_orientation is not None and len(lock_orientation) == 3:
            target[3:6] = list(lock_orientation)
        self._animate_pose(target, 0.12)
        with self._lock:
            self._state.runtime_state = 1

    def execute_drawing_job(
        self,
        strokes_poses: list[tuple[list[float], list[list[float]], list[float]]],
        approach_pose: list[float],
        look_joints: list[float],
        speed_scale: float,
        abort_event: threading.Event | None = None,
    ) -> None:
        scale = max(0.3, speed_scale)
        self._animate_pose(approach_pose, 0.25 / scale, abort_event)
        for hover_start, draw_pts, hover_end in strokes_poses:
            self._animate_pose(hover_start, 0.15 / scale, abort_event)
            for pt in draw_pts:
                dt = 0.04 if len(draw_pts) > 4 else 0.20
                self._animate_pose(pt, dt / scale, abort_event)
            self._animate_pose(hover_end, 0.12 / scale, abort_event)
        self._animate_pose(approach_pose, 0.18 / scale, abort_event)
        self.move_to_joints(look_joints, abort_event=abort_event)

    def execute_hover_tour(
        self,
        hover_poses: list[list[float]],
        approach_pose: list[float],
        look_joints: list[float],
        speed_scale: float,
        abort_event: threading.Event | None = None,
    ) -> None:
        scale = max(0.3, speed_scale)
        self._animate_pose(approach_pose, 0.25 / scale, abort_event)
        for hp in hover_poses:
            self._animate_pose(hp, 0.22 / scale, abort_event)
            time.sleep(0.25)
        self._animate_pose(approach_pose, 0.20 / scale, abort_event)
        self.move_to_joints(look_joints, abort_event=abort_event)

    def emergency_stop(self) -> None:
        with self._lock:
            self._state.runtime_state = 1
            self._state.actual_tcp_speed = [0.0] * 6

    def unlock_protective_stop(self) -> str:
        with self._lock:
            self._state.safety_mode = 1
        return "Mock: protective stop unlocked"
