"""Official cloud game inside the Windows child session.

Runs the lobby in the child session's own Edge window instead of a Playwright
browser on the host desktop. The Child Session tab's RDP view shows that window;
frames and input come from the child-session agent, exactly like the local game
running there.

The Edge window is started in kiosk mode, so its client area is exactly the
1920x1080 desktop: frames match the task templates 1:1 and pointer coordinates
need no offset. If a kiosk window ever comes up at another size, frames are
resized and pointer coordinates are scaled back onto the frame geometry.

Mutual exclusion: starting the cloud game stops the local game in the child
session and blocks the auto-launch patch from starting it again. Both sides share
one lock so a queued auto-launch cannot switch the agent target back afterwards.

Selecting this device claims the whole child session: while it is active, other
Edge windows and the local game in that session are closed. The agent only offers
``kill_game`` by exe name and a window matcher without a profile/PID identity, so
that is the granularity available today; a dedicated child session is assumed.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from enum import Enum
from functools import wraps

import cv2
from ok.child_session.protocol import AgentError
from ok.device.capture_methods.child_session import ChildSessionCaptureMethod, ChildSessionWindow
from ok.util.logger import Logger

from src.interaction.child_session import (
    _SINGLE_RPC_KEY_MAX_DOWN_TIME,
    GameChildSessionInteraction,
    block_child_session_game_autolaunch,
    child_session_game_autolaunch_lock,
)

logger = Logger.get_logger(__name__)

URL = "https://azurpromilia.manjuu.com/cloudgame/play"

STATE_CONNECTING = "connecting"
STATE_CONNECTED = "connected"
STATE_CLEANUP_PENDING = "cleanup_pending"
STATE_DISCONNECTED = "disconnected"
BASE_RESOLUTION = (1920, 1080)

GAME_EXE_NAMES = ["azurpromilia.exe", "azurpromiliajp.exe"]
EDGE_EXE_NAMES = ["msedge.exe"]

GAME_SPEC = {"exe": ["AzurPromilia.exe", "AzurPromiliaJP.exe"], "hwnd_class": "UnityWndClass", "title": None}
EDGE_SPEC = {"exe": ["msedge.exe"], "hwnd_class": "Chrome_WidgetWin_1", "title": None}

LAUNCH_TIMEOUT = 45.0
EDGE_EXIT_TIMEOUT = 12.0
GAME_EXIT_TIMEOUT = 10.0
WINDOW_POLL = 0.5


class KillResult(Enum):
    FAILED = "failed"  # the agent call failed
    NONE = "none"  # the agent ran and found nothing to kill
    KILLED = "killed"  # processes were terminated


def edge_path() -> str | None:
    """Locate msedge.exe (the stream needs a real Edge build with WebRTC)."""
    found = shutil.which("msedge.exe")
    if found and os.path.exists(found):
        return found
    for root in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES")):
        if not root:
            continue
        candidate = os.path.join(root, "Microsoft", "Edge", "Application", "msedge.exe")
        if os.path.exists(candidate):
            return candidate
    return None


def launch_arguments(profile: str) -> str:
    # Kiosk: no title bar and no browser chrome, so the client area is exactly the
    # 1920x1080 desktop. Frames then match the task templates 1:1 and pointer
    # coordinates need no offset.
    # --mute-audio: the cloud stream's sound is not needed by the automation and
    # would otherwise be redirected into the host session over RDP.
    return " ".join(
        [
            f'--kiosk "{URL}"',
            f'--user-data-dir="{profile}"',
            "--mute-audio",
            "--no-first-run",
            "--no-default-browser-check",
            "--force-device-scale-factor=1",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-features=CalculateNativeWinOcclusion",
        ]
    )


class CloudChildSessionCapture(ChildSessionCaptureMethod):
    """Child-session WGC frames resized to the task pipeline's 1920x1080 space."""

    name = "Child Session Cloud"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Geometry of the frame most recently handed to the task pipeline.
        self.src_size = None

    def do_get_frame(self):
        frame = super().do_get_frame()
        if frame is None:
            return None
        height, width = frame.shape[:2]
        self.src_size = (width, height)
        if (width, height) != BASE_RESOLUTION:
            frame = cv2.resize(frame, BASE_RESOLUTION, interpolation=cv2.INTER_LINEAR)
        return frame


def _guarded(fn):
    """Run an input method only while teardown is not in progress, under the input lock."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self.input_lock:
            if self._destroying:
                return False
            return fn(self, *args, **kwargs)

    return wrapper


class CloudChildSessionInteraction(GameChildSessionInteraction):
    """Game-style 1920x1080 coordinates mapped onto the frame geometry in use."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._destroying = False

    def _scale_point(self, x, y):
        capture = self.capture
        source = getattr(capture, "src_size", None) if capture is not None else None
        if source is None:
            window = capture.hwnd_window if capture is not None else self.hwnd_window
            source = (getattr(window, "width", 0), getattr(window, "height", 0))
        width, height = int(source[0] or 0), int(source[1] or 0)
        if width <= 0 or height <= 0 or (width, height) == BASE_RESOLUTION:
            return int(x), int(y)
        return (round(x * width / BASE_RESOLUTION[0]), round(y * height / BASE_RESOLUTION[1]))

    def click(self, x=-1, y=-1, move_back=False, name=None, move=True, down_time=0.05, key="left"):
        if self._destroying:
            return False
        if x >= 0 and y >= 0:
            x, y = self._scale_point(x, y)
        return super().click(x, y, move_back=move_back, name=name, move=move, down_time=down_time, key=key)

    def mouse_down(self, x=-1, y=-1, name=None, key="left"):
        if self._destroying:
            return False
        if x >= 0 and y >= 0:
            x, y = self._scale_point(x, y)
        return super().mouse_down(x, y, name=name, key=key)

    @_guarded
    def mouse_up(self, key="left", name=None):
        return super().mouse_up(key=key, name=name)

    def move(self, x, y):
        if self._destroying:
            return False
        if x >= 0 and y >= 0:
            x, y = self._scale_point(x, y)
        return super().move(x, y)

    def scroll(self, x, y, scroll_amount):
        if self._destroying:
            return False
        if x >= 0 and y >= 0:
            x, y = self._scale_point(x, y)
        return super().scroll(x, y, scroll_amount)

    def swipe(self, from_x, from_y, to_x, to_y, duration, settle_time=0):
        if self._destroying:
            return False
        from_x, from_y = self._scale_point(from_x, from_y)
        to_x, to_y = self._scale_point(to_x, to_y)
        return super().swipe(from_x, from_y, to_x, to_y, duration, settle_time=settle_time)

    def smooth_drag(self, start, end, duration=0.12):
        if self._destroying:
            return False
        start = self._scale_point(*start)
        end = self._scale_point(*end)
        return super().smooth_drag(start, end, duration)

    click = _guarded(click)
    mouse_down = _guarded(mouse_down)
    move = _guarded(move)
    scroll = _guarded(scroll)
    swipe = _guarded(swipe)
    smooth_drag = _guarded(smooth_drag)
    move_relative = _guarded(GameChildSessionInteraction.move_relative)
    send_key_up = _guarded(GameChildSessionInteraction.send_key_up)
    input_text = _guarded(GameChildSessionInteraction.input_text)

    def send_key(self, key, down_time=0.02):
        # Short presses are one RPC chosen inside the parent; wrap them so the teardown
        # check and that RPC are atomic, and keep the parent's mapping/held-key logic.
        # Long holds stay lock-free here: the parent sleeps while nothing is held.
        if down_time <= _SINGLE_RPC_KEY_MAX_DOWN_TIME:
            with self.input_lock:
                if self._destroying:
                    return False
                return super().send_key(key, down_time)
        if self._destroying:
            return False
        return super().send_key(key, down_time)

    def send_key_down(self, *args, **kwargs):
        # No long hold here: check and send atomically under the input lock.
        with self.input_lock:
            if self._destroying:
                return False
            return super().send_key_down(*args, **kwargs)

    def release_inputs(self) -> bool:
        """Release held keys/buttons and confirm the agent acknowledged each release."""
        with self.input_lock:
            self._destroying = True
            client = self._client or getattr(self.capture, "client", None)
            if client is None:
                return True
            ok = True
            targets = {target for target, _ in self._pressed_keys.values()}
            for target in targets:
                ok = client.try_call("key_up", key=target) is not None and ok
            for button in list(self._held_buttons):
                ok = client.try_call("mouse_up", key=button) is not None and ok
            if ok:
                self._pressed_keys.clear()
                pending = getattr(self, "_pending_key_releases", None)
                if pending is not None:
                    pending.clear()
                self._held_buttons.clear()
            return ok


class ChildSessionCloud:
    """One Edge window with the cloud lobby running in the child session."""

    def __init__(self, client, profile_dir, exit_event: threading.Event):
        self.client = client
        self.profile = str(profile_dir)
        self.exit_event = exit_event
        self.window = None
        self.capture = None
        self.interaction = None
        self._state = STATE_DISCONNECTED
        self._edge_owned = False
        self._lock = threading.RLock()

    # --- agent calls -----------------------------------------------------------

    def _call(self, cmd, **kwargs):
        return self.client.try_call(cmd, **kwargs)

    def _configure(self, spec) -> bool:
        """Switch the agent's window target; a failure must stop the caller."""
        try:
            self.client.call("configure", window=spec)
            return True
        except AgentError as exc:
            logger.warning(f"configure {spec.get('exe')} failed: {exc}")
            return False

    def _kill_game(self) -> KillResult:
        try:
            reply = self.client.call("kill_game")
        except AgentError as exc:
            logger.warning(f"kill_game failed: {exc}")
            return KillResult.FAILED
        if reply and reply.get("killed"):
            return KillResult.KILLED
        return KillResult.NONE

    def _process_count(self, exe_names) -> int | None:
        """Processes in the child session whose name matches, or None if unknown."""
        try:
            reply = self.client.call("process_list")
        except AgentError as exc:
            logger.warning(f"process_list failed: {exc}")
            return None
        if not isinstance(reply, dict):
            return None
        if reply.get("complete") is not True:
            return None  # missing/incomplete list: unknown, not "gone"
        present = {str(name).lower() for name in reply.get("processes") or ()}
        targets = {str(name).lower() for name in exe_names}
        return sum(1 for name in present if name in targets)

    # --- window state ----------------------------------------------------------

    def _window_info(self) -> dict | None:
        try:
            info = self.client.call("window_info")
        except AgentError as exc:
            logger.warning(f"window_info failed: {exc}")
            return None
        return info if isinstance(info, dict) else {}

    def _window_exists(self) -> bool | None:
        """True/False when known, None when the agent could not answer."""
        info = self._window_info()
        if info is None:
            return None
        return bool(info.get("exists"))

    def _window_is_edge(self) -> bool | None:
        info = self._window_info()
        if info is None:
            return None
        if not info.get("exists"):
            return False
        full_path = str(info.get("full_path") or "").lower()
        # Older agents do not report full_path; the frame-based check still applies.
        return not full_path or full_path.endswith("msedge.exe")

    def _wait_window_gone(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.exit_event.is_set():
            exists = self._window_exists()
            if exists is False:
                return True
            if exists is None:
                return False  # cannot confirm -> fail safe
            time.sleep(WINDOW_POLL)
        return self._window_exists() is False

    def _wait_for_window(self, timeout: float, check_cancelled) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.exit_event.is_set():
            check_cancelled()
            if self._window_is_edge():
                return True
            time.sleep(WINDOW_POLL)
        return False

    def _wait_processes_gone(self, exe_names, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.exit_event.is_set():
            count = self._process_count(exe_names)
            if count == 0:
                return True
            if count is None:
                return False  # cannot confirm -> fail safe
            time.sleep(WINDOW_POLL)
        return self._process_count(exe_names) == 0

    # --- lifecycle -------------------------------------------------------------

    def connect(self, check_cancelled):
        """Stop the local game, open the cloud lobby in Edge, return capture/interaction."""
        with self._lock:
            if self._state == STATE_CONNECTED and self._window_exists() is True:
                return self.capture, self.interaction

            if self.client.try_call("ping") is None:
                raise RuntimeError("子会话未连接。请先在「子会话」页连接，再选择官方云游戏（子会话）。")

            exe = edge_path()
            if not exe:
                raise RuntimeError("没有找到 Microsoft Edge，无法在子会话里打开云游戏。")

            try:
                with child_session_game_autolaunch_lock():
                    check_cancelled()
                    self._state = STATE_CONNECTING
                    block_child_session_game_autolaunch(True)
                    if not self._close_local_game():
                        raise RuntimeError("子会话里的本地游戏没有退出。")
                    check_cancelled()
                    # A partial shutdown still requires cleanup before releasing exclusivity.
                    self._edge_owned = True
                    if not self._close_edge(wait=True):
                        raise RuntimeError("子会话里的旧 Edge 没有退出。")
                    if not self._configure(EDGE_SPEC):
                        raise RuntimeError("无法配置子会话的窗口目标。")
                    check_cancelled()
                    if not self._window_exists() and not self._launch_edge(exe, check_cancelled):
                        raise RuntimeError("子会话里没有启动云游戏浏览器。")
                if not self._wait_for_window(LAUNCH_TIMEOUT, check_cancelled):
                    raise RuntimeError("子会话里没有等到云游戏浏览器窗口。")

                window = ChildSessionWindow(self.client, self.exit_event)
                self.window = window
                self.capture = CloudChildSessionCapture(self.client, window, self.exit_event)
                self.interaction = CloudChildSessionInteraction(self.capture, window, client=self.client)
                on_run = getattr(self.interaction, "on_run", None)
                if callable(on_run):
                    on_run()
                self._state = STATE_CONNECTED
                logger.info(f"cloud game ready in the child session: {window.width}x{window.height}")
                return self.capture, self.interaction
            except Exception:
                self._cleanup()
                raise

    def _launch_edge(self, exe: str, check_cancelled) -> bool:
        """Start Edge; a lingering previous instance may report already_running."""
        args = launch_arguments(self.profile)
        cwd = os.path.dirname(self.profile)
        for attempt in (1, 2):
            check_cancelled()
            reply = self._call("launch", path=exe, args=args, cwd=cwd)
            if reply is None:
                return False  # the agent call failed; do not guess
            if not reply.get("already_running"):
                return True
            if attempt == 1:
                # A previous Edge is still shutting down. Clean it up and confirm it
                # is really gone before the single retry.
                check_cancelled()
                if not self._close_edge(wait=True):
                    return False
                if not self._configure(EDGE_SPEC):
                    return False
        return False

    def _close_local_game(self) -> bool:
        """Mutual exclusion: stop the local game and confirm its processes exited."""
        if not self._configure(GAME_SPEC):
            return False
        result = self._kill_game()
        if result is KillResult.FAILED:
            return False
        if result is KillResult.KILLED:
            logger.info("closed local game in the child session")
        # kill_game swallows per-process errors, so always verify by process list.
        return self._wait_processes_gone(GAME_EXE_NAMES, GAME_EXIT_TIMEOUT)

    def _close_edge(self, wait: bool) -> bool:
        """Stop the Edge window; with wait, confirm the processes really exited."""
        if not self._configure(EDGE_SPEC):
            return False
        result = self._kill_game()
        if result is KillResult.FAILED:
            return False
        if result is KillResult.KILLED:
            logger.info("closed cloud browser")
        if wait:
            # Termination may have partially failed; confirm by process list.
            return self._wait_processes_gone(EDGE_EXE_NAMES, EDGE_EXIT_TIMEOUT)
        return True

    def _cleanup(self, wait_edge: bool = True) -> bool:
        """Idempotent teardown; True only when the session was safely restored."""
        if self._state == STATE_DISCONNECTED and self.capture is None and self.interaction is None:
            return True
        self._state = STATE_CLEANUP_PENDING
        interaction = self.interaction
        released = True
        if interaction is not None:
            release = getattr(interaction, "release_inputs", None)
            if callable(release):
                try:
                    released = bool(release())
                except Exception as exc:
                    released = False
                    logger.warning(f"releasing input failed: {exc}")
            else:
                try:
                    interaction.on_destroy()
                except Exception as exc:
                    released = False
                    logger.warning(f"releasing input failed: {exc}")
        closed = not self._edge_owned or self._close_edge(wait=wait_edge)
        if closed:
            self._edge_owned = False
        restored = self._configure(GAME_SPEC)
        if released and closed and restored:
            self._state = STATE_DISCONNECTED
            self.interaction = None
            block_child_session_game_autolaunch(False)
            self.window = None
            self.capture = None
            return True
        # Keep the interaction and the autolaunch block: the agent target may still
        # point at Edge or input may still be held. A later cleanup retries.
        logger.error(
            f"child-session cloud cleanup incomplete (input={released} edge={closed} game={restored}); "
            "the session stays exclusive until a retry succeeds"
        )
        return False

    def disconnect(self, wait_edge: bool = True) -> bool:
        """Close the cloud Edge window and give the child session back to the game."""
        with self._lock:
            return self._cleanup(wait_edge=wait_edge)

    def connected(self) -> bool:
        return self._state == STATE_CONNECTED and self._window_exists() is True
