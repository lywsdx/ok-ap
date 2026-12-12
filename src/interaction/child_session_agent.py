"""Project wrapper around ok-script's child-session agent.

Launched inside the Windows child session (and in the short-lived SYSTEM / UAC
launch helper stages) in place of ``ok/child_session/agent.py``.

Enhancements installed before starting ``ok.child_session.agent_server.run``:
- True Win32 ``SendInput(MOUSEEVENTF_MOVE)`` relative mouse movement with
  multi-step interpolation (so 3D camera turns work when the game locks the cursor)
- Smooth cursor drag (``smooth_drag``) executed locally inside the child session
- Full ``src.interaction.key_mapping`` key support (including numpad virtual keys)
- WGC QPC ``frame_timestamp`` propagation on every captured frame
- ``full_path`` / ``iconic`` / PID-aware foreground reporting in ``window_info``
- ``kill_game`` command scoped strictly to this child session
"""

from __future__ import annotations

import ctypes
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from functools import wraps
from typing import Any, Protocol, cast


class _PatchableHost(Protocol):
    agent_script: Callable[[], str]


class _PatchableAgentInput(Protocol):
    _key: Callable[..., Any]
    _front: Callable[..., Any]
    bring_to_front: Callable[..., bool]
    move_relative: Callable[..., Any]
    smooth_drag: Callable[..., Any]


class _PatchableAgent(Protocol):
    frame: Callable[..., Any]
    window_info: Callable[..., Any]
    handle: Callable[..., Any]
    restart: Callable[..., Any]
    serve: Callable[..., Any]


class _PatchableAgentServer(Protocol):
    _relaunch_elevated: Callable[..., bool]


def _parse_project_arg(argv: list[str]) -> str | None:
    for idx, arg in enumerate(argv):
        if arg == "--project" and idx + 1 < len(argv):
            return os.path.abspath(argv[idx + 1])
        if arg.startswith("--project="):
            return os.path.abspath(arg.split("=", 1)[1])
    return None


def _bootstrap(project_dir: str | None) -> None:
    if sys.stdout is None or sys.stderr is None:
        devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        sys.stdout = sys.stdout or devnull
        sys.stderr = sys.stderr or devnull
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    if project_dir:
        if project_dir not in sys.path:
            sys.path.insert(0, project_dir)
        os.chdir(project_dir)


def _send_relative_mouse_input(dx: int, dy: int) -> None:
    from pynput._util.win32 import INPUT, MOUSEINPUT, INPUT_union, SendInput

    inp = INPUT(
        type=INPUT.MOUSE,
        value=INPUT_union(
            mi=MOUSEINPUT(
                dx=int(dx),
                dy=int(dy),
                mouseData=0,
                dwFlags=MOUSEINPUT.MOVE,
            )
        ),
    )
    SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


FOREGROUND_KEEPALIVE_INTERVAL = 1.5
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


def _set_session_awake(awake: bool) -> None:
    """Prevent Windows from idling/locking the child session desktop while the agent runs."""
    flags = _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED if awake else _ES_CONTINUOUS
    with suppress(Exception):
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def _has_running_game_process(
    exe_names: list[str] | tuple[str, ...], session: int, extra_path: str | None = None
) -> bool:
    """Return True if a matching game executable is already running inside ``session``."""
    import psutil
    from ok.child_session import win_api

    targets = {name.lower() for name in (exe_names or ()) if name}
    if extra_path:
        base = os.path.basename(extra_path).lower()
        if base:
            targets.add(base)
    if not targets:
        return False
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info["name"] or "").lower()
            if name in targets and win_api.process_session_id(proc.info["pid"]) == session:
                return True
        except Exception:
            continue
    return False


def _keep_game_foreground_once(agent) -> bool:
    """Ensure the running game window stays snapped on-screen, restored, and foreground in this session."""
    import win32gui

    hwnd = agent.window.hwnd
    if not hwnd:
        return False
    input_lock = getattr(agent, "_input_lock", None)
    if input_lock is not None and not input_lock.acquire(blocking=False):
        return False
    try:
        _fit_window_on_screen(hwnd)
        iconic = bool(win32gui.IsIconic(hwnd))
        foreground = win32gui.GetForegroundWindow()
        if not iconic and agent.input._is_game(foreground, hwnd):
            return False
        ok = bool(agent.input.bring_to_front(hwnd))
        _fit_window_on_screen(hwnd)
        return ok
    except Exception as exc:
        agent.log(f"foreground keepalive check failed: {exc}")
        return False
    finally:
        if input_lock is not None:
            input_lock.release()


def _fit_window_on_screen(hwnd: int) -> bool:
    """Keep the game window borderless full-screen matching the child-session desktop (e.g. 1920x1080).

    Unity clamps ``-popupwindow -screen-fullscreen 0 -screen-height 1080`` on a 1920x1080 desktop
    to 1920x1050 (reserving 30px for an assumed titlebar), and may also restore host window
    coordinates that fall off-screen. Stripping window chrome (if any) and sizing to
    ``(0, 0, screen_w, screen_h)`` gives exact 1:1 1080p client pixels inside the child session.
    """
    if not hwnd:
        return False
    import win32con
    import win32gui

    try:
        if win32gui.IsIconic(hwnd):
            return False
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        _, _, client_w, client_h = win32gui.GetClientRect(hwnd)
        screen_w = int(ctypes.windll.user32.GetSystemMetrics(0))
        screen_h = int(ctypes.windll.user32.GetSystemMetrics(1))
        if screen_w <= 0 or screen_h <= 0:
            return False
        chrome_mask = (
            win32con.WS_CAPTION
            | win32con.WS_THICKFRAME
            | win32con.WS_MINIMIZEBOX
            | win32con.WS_MAXIMIZEBOX
            | win32con.WS_SYSMENU
        )
        style = int(win32gui.GetWindowLong(hwnd, win32con.GWL_STYLE))
        has_chrome = bool(style & chrome_mask)
        if (
            not has_chrome
            and (left, top, right, bottom) == (0, 0, screen_w, screen_h)
            and (client_w, client_h) == (screen_w, screen_h)
        ):
            return False
        flags = win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE
        if has_chrome:
            win32gui.SetWindowLong(hwnd, win32con.GWL_STYLE, (style & ~chrome_mask) | win32con.WS_POPUP)
            flags |= win32con.SWP_FRAMECHANGED
        win32gui.SetWindowPos(hwnd, 0, 0, 0, screen_w, screen_h, flags)
        return True
    except Exception:
        return False


def _init_sta_apartment() -> Callable[[], None]:
    """Initialize WinRT STA on the dedicated WGC thread to match ``ok.rotypes.roapi``.

    ``ok.rotypes.roapi`` calls ``RoInitialize(RO_INIT_SINGLETHREADED)`` at import time and
    caches STA activation factories with ``@lru_cache``. Running all WGC lifecycle calls on
    one persistent STA worker thread prevents ``RPC_E_CHANGED_MODE`` as well as cross-thread
    ``CO_E_OBJNOTCONNECTED (0x800401FD)`` / ``_ctypes.pyd`` crashes when client sockets close.
    """
    try:
        combase = ctypes.WinDLL("combase")
        hr = combase.RoInitialize(0)  # RO_INIT_SINGLETHREADED
        if hr in (0, 1):  # S_OK or S_FALSE
            return lambda: combase.RoUninitialize()
    except Exception:
        pass
    return lambda: None


class _WgcCaptureWorker:
    """Pins all WGC WinRT/D3D capture lifecycle calls onto one persistent STA thread."""

    def __init__(self, window, log=None, capture_factory=None):
        self._window = window
        self._log = log or (lambda *args: None)
        self._capture_factory = capture_factory
        self._queue: queue.Queue[tuple[str, queue.Queue]] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._capture = None
        self._capture_hwnd = 0

    def _ensure_started(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run,
                    name="ChildSessionWgcWorker",
                    daemon=True,
                )
                self._thread.start()

    def _create_capture(self):
        if self._capture_factory is not None:
            return self._capture_factory(self._window)
        from ok.device.capture_methods.windows_graphics import WindowsGraphicsCaptureMethod

        return WindowsGraphicsCaptureMethod(self._window)

    def _close_capture(self) -> None:
        capture = self._capture
        self._capture = None
        self._capture_hwnd = 0
        if capture is not None:
            with suppress(Exception):
                capture.close()

    def _capture_once(self):
        hwnd = self._window.hwnd
        if not hwnd:
            self._close_capture()
            return None, None
        if self._capture is None or self._capture_hwnd != hwnd:
            self._close_capture()
            _fit_window_on_screen(hwnd)
            self._capture = self._create_capture()
            self._capture_hwnd = hwnd
        frame = self._capture.do_get_frame_wait(2)
        ts = getattr(self._capture, "frame_timestamp", None) if frame is not None else None
        return frame, ts

    def _run(self) -> None:
        uninit = _init_sta_apartment()
        try:
            while True:
                op, reply_q = self._queue.get()
                if op == "close":
                    self._close_capture()
                    reply_q.put((None, None, None))
                    return
                if op == "frame":
                    try:
                        frame, ts = self._capture_once()
                        reply_q.put((frame, ts, None))
                    except Exception as first_err:
                        # A window resize or D3D device reset can invalidate the old session;
                        # rebuild cleanly once on this same STA thread before reporting failure.
                        self._log(f"wgc capture error, resetting session: {first_err!r}")
                        self._close_capture()
                        try:
                            frame, ts = self._capture_once()
                            reply_q.put((frame, ts, None))
                        except Exception as second_err:
                            reply_q.put((None, None, second_err))
        finally:
            self._close_capture()
            with suppress(Exception):
                uninit()

    def capture_frame(self):
        self._ensure_started()
        if self._closed:
            return None, None
        reply_q: queue.Queue[tuple[Any, Any, Exception | None]] = queue.Queue(maxsize=1)
        self._queue.put(("frame", reply_q))
        frame, ts, err = reply_q.get(timeout=10.0)
        if err is not None:
            raise err
        return frame, ts

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        if thread is not None and thread.is_alive():
            reply_q: queue.Queue = queue.Queue(maxsize=1)
            self._queue.put(("close", reply_q))
            with suppress(Exception):
                reply_q.get(timeout=5.0)
            thread.join(timeout=2.0)


def install_agent_enhancements() -> None:
    """Install OK-AzurPromilia enhancements onto ok-script's child-session agent."""
    from ok.child_session import agent_input, agent_server, host, win_api

    from src.interaction.game_interaction import keyboard_key
    from src.interaction.key_mapping import KEYS, normalize_key
    from src.patches.capture_timestamp_patch import install_capture_timestamp_patch

    install_capture_timestamp_patch()

    # Keep relaunch/restart pointing at this wrapper script.
    script_path = os.path.realpath(__file__)
    cast(_PatchableHost, host).agent_script = lambda: script_path

    # 1. Input enhancements: real SendInput(MOUSEEVENTF_MOVE), smooth_drag, full key_mapping VKs,
    #    and snapping off-screen borderless popup windows onto the child-session desktop.
    original_key = agent_input.Input._key
    original_front = agent_input.Input._front
    original_bring_to_front = agent_input.Input.bring_to_front

    @wraps(original_bring_to_front)
    def enhanced_bring_to_front(self, hwnd, point=None) -> bool:
        _fit_window_on_screen(hwnd)
        return original_bring_to_front(self, hwnd, point=point)

    @wraps(original_front)
    def enhanced_front(self, hwnd, x=-1, y=-1):
        _fit_window_on_screen(hwnd)
        return original_front(self, hwnd, x=x, y=y)

    def enhanced_key(self, key):
        if not isinstance(key, str):
            return key
        normalized = normalize_key(key)
        if normalized in KEYS:
            if len(normalized) == 1:
                return normalized
            return keyboard_key(normalized, use_vk=True)
        return original_key(self, key)

    def move_relative(self, hwnd, dx, dy, steps=1, delay=0.0):
        self._front(hwnd)
        dx_i, dy_i = int(dx), int(dy)
        steps_i = max(1, int(steps or 1))
        delay_f = max(0.0, float(delay or 0.0))
        if dx_i == 0 and dy_i == 0:
            return
        for i in range(1, steps_i + 1):
            step_dx = round(dx_i * i / steps_i) - round(dx_i * (i - 1) / steps_i)
            step_dy = round(dy_i * i / steps_i) - round(dy_i * (i - 1) / steps_i)
            if step_dx or step_dy:
                _send_relative_mouse_input(step_dx, step_dy)
            if delay_f > 0:
                time.sleep(delay_f)

    def smooth_drag(self, hwnd, from_x, from_y, to_x, to_y, duration=0.12):
        self._front(hwnd)
        sx, sy = self._screen(hwnd, from_x, from_y)
        ex, ey = self._screen(hwnd, to_x, to_y)
        distance = math.hypot(ex - sx, ey - sy)
        steps = max(2, int(distance / 5))
        sleep_time = max(0.0, float(duration or 0.0)) / steps
        for i in range(steps + 1):
            t = i / steps
            x = round(sx + (ex - sx) * t)
            y = round(sy + (ey - sy) * t)
            self.mouse.position = (x, y)
            if sleep_time > 0:
                time.sleep(sleep_time)

    input_cls = cast(_PatchableAgentInput, agent_input.Input)
    input_cls._key = enhanced_key
    input_cls._front = enhanced_front
    input_cls.bring_to_front = enhanced_bring_to_front
    input_cls.move_relative = move_relative
    input_cls.smooth_drag = smooth_drag

    # 2. Server enhancements: single-thread MTA WGC worker, window_info metadata,
    #    frame timestamps, smooth_drag, kill_game, restart.
    original_window_info = agent_server.Agent.window_info
    original_handle = agent_server.Agent.handle
    original_serve = agent_server.Agent.serve

    def _get_capture_worker(self) -> _WgcCaptureWorker:
        worker = getattr(self, "_wgc_worker", None)
        if worker is None:
            with self._capture_lock:
                worker = getattr(self, "_wgc_worker", None)
                if worker is None:
                    worker = _WgcCaptureWorker(self.window, log=self.log)
                    self._wgc_worker = worker
        return worker

    def capture_frame_with_ts(self):
        return _get_capture_worker(self).capture_frame()

    def enhanced_frame(self):
        frame, _ts = capture_frame_with_ts(self)
        return frame

    def _get_input_lock(self) -> threading.RLock:
        lock = getattr(self, "_input_lock", None)
        if lock is None:
            capture_lock = getattr(self, "_capture_lock", None)
            if capture_lock is not None:
                with capture_lock:
                    lock = getattr(self, "_input_lock", None)
                    if lock is None:
                        lock = threading.RLock()
                        self._input_lock = lock
            else:
                lock = threading.RLock()
                self._input_lock = lock
        return lock

    def _keep_game_foreground_loop(self) -> None:
        while not self.exit_event.is_set():
            _keep_game_foreground_once(self)
            self.exit_event.wait(FOREGROUND_KEEPALIVE_INTERVAL)

    @wraps(original_serve)
    def enhanced_serve(self):
        _get_input_lock(self)
        _set_session_awake(True)
        threading.Thread(
            target=_keep_game_foreground_loop,
            args=(self,),
            name="ChildSessionForegroundKeepalive",
            daemon=True,
        ).start()
        try:
            return original_serve(self)
        finally:
            _set_session_awake(False)
            worker = getattr(self, "_wgc_worker", None)
            if worker is not None:
                worker.close()

    @wraps(original_window_info)
    def enhanced_window_info(self):
        info = original_window_info(self)
        hwnd = info.get("hwnd")
        if hwnd:
            import psutil
            import win32gui
            import win32process

            try:
                iconic = bool(win32gui.IsIconic(hwnd))
                foreground = win32gui.GetForegroundWindow()
                info["iconic"] = iconic
                info["foreground"] = bool(not iconic and self.input._is_game(foreground, hwnd))
            except Exception:
                pass
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                info["full_path"] = psutil.Process(pid).exe()
            except Exception:
                pass
        return info

    def kill_game(self) -> int:
        import psutil
        import win32process

        killed = 0
        pids: set[int] = set()
        hwnd = self.window.hwnd
        if hwnd:
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid:
                    pids.add(pid)
            except Exception:
                pass
        exe_names = {name.lower() for name in (self.window.exe_names or ())}
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                pid = proc.info["pid"]
                name = (proc.info["name"] or "").lower()
                if (pid in pids or (exe_names and name in exe_names)) and win_api.process_session_id(
                    pid
                ) == self.session:
                    proc.kill()
                    killed += 1
            except Exception:
                continue
        self.window._hwnd = 0
        return killed

    def restart(self):
        flag = " --elevated" if self.elevated else ""
        command = (
            f'cmd.exe /c timeout /t 2 /nobreak >nul & start "" "{sys.executable}" "{host.agent_script()}" '
            f'--project "{self.project_dir}"{flag}'
        )
        subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW)
        self.log("restarting")
        self.exit_event.set()

    def relaunch_elevated(project_dir, log) -> bool:
        params = f'"{host.agent_script()}" --project "{project_dir}" --elevated'
        result = ctypes.windll.shell32.ShellExecuteW(None, "runas", sys.executable, params, project_dir, 0)
        if result > 32:
            log("relaunched elevated (UAC prompt in the child session)")
            return True
        log(f"elevated relaunch declined or failed ({result}); continuing without admin")
        return False

    @wraps(original_handle)
    def enhanced_handle(self, cmd, req):
        if cmd in ("hello", "ping"):
            reply, payload = original_handle(self, cmd, req)
            reply["ap_agent"] = True
            return reply, payload
        if cmd == "launch":
            path = req.get("path") or ""
            if _has_running_game_process(self.window.exe_names, self.session, extra_path=path):
                self.log(f"launch skipped: game process already running in session {self.session}")
                return {"ok": True, "already_running": True}, None
            return original_handle(self, cmd, req)
        if cmd == "process_list":
            # Names of the processes in this session, so the host can confirm that a
            # killed browser (or game) really exited, including windowless children.
            # ``complete`` is False when some entries could not be inspected, so the
            # host never reads an incomplete list as "everything exited".
            import psutil
            from ok.child_session import win_api

            names: list[str] = []
            complete = True
            targets = {name.lower() for name in (self.window.exe_names or ())}
            for proc in psutil.process_iter(["pid", "name"]):
                try:
                    session_id = win_api.process_session_id(proc.info["pid"])
                    if session_id is None:
                        name = proc.info["name"]
                        if (not name or name.lower() in targets) and proc.is_running():
                            complete = False
                        continue
                    if session_id == self.session:
                        name = proc.info["name"]
                        if name is None:
                            # psutil can substitute None for an unreadable attribute.
                            complete = False
                            continue
                        names.append(name.lower())
                except psutil.NoSuchProcess:
                    continue
                except Exception:
                    complete = False
                    continue
            return {"ok": True, "processes": names, "complete": complete}, None
        if cmd == "frame":
            hwnd = self.window.hwnd
            if not hwnd:
                return {"error": "game window not found in the child session"}, None
            import numpy as np

            if hasattr(self, "_wgc_worker") or "frame" not in getattr(self, "__dict__", {}):
                frame, ts = capture_frame_with_ts(self)
            else:
                # Allow unit tests that attach a direct ``agent.frame`` callable on the instance.
                frame = self.frame()
                ts = getattr(self._capture, "frame_timestamp", None) if self._capture is not None else None
            if frame is None:
                return {"ok": False, "w": 0, "h": 0}, None
            frame = np.ascontiguousarray(frame)
            reply = {"ok": True, "w": frame.shape[1], "h": frame.shape[0]}
            if ts is not None:
                reply["ts"] = ts
            return reply, frame.tobytes()
        if cmd == "move_relative":
            hwnd = self.window.hwnd
            if not hwnd:
                return {"error": "game window not found in the child session"}, None
            try:
                with _get_input_lock(self):
                    self.input.move_relative(
                        hwnd,
                        req["dx"],
                        req["dy"],
                        steps=req.get("steps", 1),
                        delay=req.get("delay", 0.0),
                    )
            except agent_input.NotInFront as exc:
                self.log(f"move_relative not sent: {exc}")
                return {"error": str(exc)}, None
            return {"ok": True}, None
        if cmd == "smooth_drag":
            hwnd = self.window.hwnd
            if not hwnd:
                return {"error": "game window not found in the child session"}, None
            try:
                with _get_input_lock(self):
                    self.input.smooth_drag(
                        hwnd,
                        req["from_x"],
                        req["from_y"],
                        req["to_x"],
                        req["to_y"],
                        req.get("duration", 0.12),
                    )
            except agent_input.NotInFront as exc:
                self.log(f"smooth_drag not sent: {exc}")
                return {"error": str(exc)}, None
            return {"ok": True}, None
        if cmd == "kill_game":
            return {"ok": True, "killed": kill_game(self)}, None
        if cmd in (
            "front",
            "click",
            "mouse_down",
            "mouse_up",
            "move",
            "scroll",
            "swipe",
            "key_down",
            "key_up",
            "send_key",
            "input_text",
        ):
            with _get_input_lock(self):
                return original_handle(self, cmd, req)
        return original_handle(self, cmd, req)

    agent_cls = cast(_PatchableAgent, agent_server.Agent)
    agent_cls.frame = enhanced_frame
    agent_cls.window_info = enhanced_window_info
    agent_cls.handle = enhanced_handle
    agent_cls.restart = restart
    agent_cls.serve = enhanced_serve
    cast(_PatchableAgentServer, agent_server)._relaunch_elevated = relaunch_elevated


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    _bootstrap(_parse_project_arg(args))

    from ok.child_session import agent as upstream_agent
    from ok.child_session import host

    script_path = os.path.realpath(__file__)
    cast(_PatchableHost, host).agent_script = lambda: script_path

    is_helper = "--launch-in-session" in args or "--launch-helper" in args
    if not is_helper:
        install_agent_enhancements()
    return upstream_agent.main(args)


if __name__ == "__main__":
    sys.exit(main())
