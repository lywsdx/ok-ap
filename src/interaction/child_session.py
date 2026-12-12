"""Host-side child-session interaction and window helpers.

Extends ok-script's ``ChildSessionInteraction`` with:
- project key mapping (``src.interaction.key_mapping``) and refcounted held-key tracking
- thread-safe input serialization (``input_lock``) shared with ``Combat`` / ``CombatFlashDefense``
- ``activate`` parameter compatibility on ``send_key_down`` and boolean delivery status
- smooth multi-step relative mouse deltas (for 3D camera rotation) and smooth drags
- child-session-only window activation on task start and clean input release on teardown
"""

from __future__ import annotations

import atexit
import json
import math
import os
import struct
import time
import winreg
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from functools import wraps
from threading import Lock, RLock, Timer
from typing import Any, cast

from ok import Logger, og
from ok.device.interaction_methods.base import BaseInteraction
from ok.device.interaction_methods.child_session import ChildSessionInteraction

from src.interaction.key_mapping import key_mapping, normalize_key

logger = Logger.get_logger(__name__)

# Child-session agent maps lshift/lctrl/lalt to left modifier keys, matching GameInteraction.
_AGENT_MODIFIER_NAMES = {
    "shift": "lshift",
    "ctrl": "lctrl",
    "alt": "lalt",
}

# Longer holds use key_down + unlocked sleep + key_up so task stop/teardown is not blocked.
_SINGLE_RPC_KEY_MAX_DOWN_TIME = 0.25

BASE_WINDOWS_LAUNCH_ARGUMENTS = "-start=azurpromilia_launcher"

# While the cloud game owns the child session, the auto-launch patch must not bring the
# local game back: the two cannot run together on a low-end PC. The flag and the
# configure/launch sequence share one lock so a queued auto-launch worker cannot resume
# after the cloud side has switched the agent target.
_GAME_AUTOLAUNCH_LOCK = RLock()
_GAME_AUTOLAUNCH_BLOCKED = False


def child_session_game_autolaunch_lock() -> RLock:
    """Lock covering the blocked flag together with any configure/launch of the agent."""
    return _GAME_AUTOLAUNCH_LOCK


def block_child_session_game_autolaunch(blocked: bool) -> None:
    global _GAME_AUTOLAUNCH_BLOCKED
    with _GAME_AUTOLAUNCH_LOCK:
        _GAME_AUTOLAUNCH_BLOCKED = bool(blocked)


def child_session_game_autolaunch_blocked() -> bool:
    # Read without the lock: Qt status callbacks must never wait for the cloud
    # lifecycle (which may hold the lock while the agent restarts Edge).
    return _GAME_AUTOLAUNCH_BLOCKED


def child_session_launch_arguments(app_config: Mapping[str, Any] | None = None, *, include_dx11: bool = False) -> str:
    """Build Unity borderless-fullscreen launch arguments matching the child-session resolution."""
    cfg = app_config or {}
    resolution = (cfg.get("child_session") or {}).get("resolution", (1920, 1080))
    width, height = int(resolution[0]), int(resolution[1])
    parts: list[str] = []
    if include_dx11:
        global_config = getattr(og, "global_config", None)
        if global_config is not None:
            dx11_cfg = global_config.get_config("Launch with DX11")
            if dx11_cfg and dx11_cfg.get("Launch with DX11"):
                parts.append("-dx11 -d3d11 -force-d3d11")
    parts.append(BASE_WINDOWS_LAUNCH_ARGUMENTS)
    parts.append(f"-popupwindow -screen-fullscreen 0 -screen-width {width} -screen-height {height}")
    return " ".join(parts)


def is_child_session_window(window) -> bool:
    """Return True when ``window`` represents a game running in a Windows child session."""
    return getattr(window, "is_child_session", False) is True


def child_session_window_id(window) -> int:
    """Return the remote window id for tracking/dedup only (never pass to host Win32 APIs)."""
    if not is_child_session_window(window):
        return 0
    info_fn = getattr(window, "info", None)
    info = info_fn() if callable(info_fn) else {}
    if not isinstance(info, dict) or not info.get("exists"):
        return 0
    return int(info.get("hwnd") or 0)


def is_child_session_interaction(interaction) -> bool:
    """Return True when ``interaction`` sends input to a child-session agent."""
    return isinstance(interaction, ChildSessionInteraction)


def agent_key_name(target: str) -> str:
    """Convert a normalized logical/physical key name to the string accepted by the agent."""
    return _AGENT_MODIFIER_NAMES.get(target, target)


def device_uses_child_session(device_manager, device=None) -> bool:
    """Return True when ``device_manager`` is actively routing the Windows game through a child session."""
    if device is not None and device.get("device") != "windows":
        return False
    uses_fn = getattr(device_manager, "uses_child_session", None)
    return bool(callable(uses_fn) and uses_fn() is True)


@contextmanager
def track_child_session_launch(device_manager, on_launch: Callable[[], None]):
    """Invoke ``on_launch`` if ``StartController._start_child_session`` calls ``launch`` on the agent."""
    client_fn = getattr(device_manager, "child_session_client", None)
    client = client_fn() if callable(client_fn) else None
    if client is None or not callable(getattr(client, "call", None)):
        yield
        return
    client_dict = getattr(client, "__dict__", None)
    had_own_call = isinstance(client_dict, dict) and "call" in client_dict
    original_call = client.call

    def tracked_call(cmd, *args, **kwargs):
        result = original_call(cmd, *args, **kwargs)
        if cmd == "launch" and os.path.basename(kwargs.get("path") or "").lower() != "msedge.exe":
            on_launch()
        return result

    client.call = tracked_call
    try:
        yield
    finally:
        if getattr(client, "call", None) is tracked_call:
            if had_own_call:
                client.call = original_call
            else:
                delattr(client, "call")


def _serialized_input(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self.input_lock:
            return method(self, *args, **kwargs)

    return locked


class GameChildSessionInteraction(ChildSessionInteraction):
    """Child-session interaction adapted for OK-AzurPromilia tasks and background operation."""

    def __init__(self, capture, hwnd_window=None, client=None):
        super().__init__(capture, hwnd_window=hwnd_window, client=client)
        self.input_lock = RLock()
        self._pressed_keys: dict[str, tuple[str, int]] = {}  # logical key -> (agent key, hold count)
        self._pending_key_releases: set[str] = set()
        self._held_buttons: set[str] = set()
        self._agent_capabilities: tuple[tuple[object, object] | None, bool] = (None, False)

    def _call_ok(self, cmd: str, **kwargs) -> bool:
        return self._call(cmd, **kwargs) is not None

    def _supports_ap_agent(self) -> bool:
        info = self.client.agent_info() or {}
        identity = (info.get("pid"), info.get("port")) if info else None
        if identity is None:
            return False
        cached_id, supported = self._agent_capabilities
        if cached_id == identity:
            return supported
        reply = self.client.try_call("ping")
        if reply is None:
            return False
        supported = bool(reply.get("ap_agent"))
        self._agent_capabilities = (identity, supported)
        return supported

    @_serialized_input
    def click(self, x=-1, y=-1, move_back=False, name=None, move=True, down_time=0.05, key="left"):
        BaseInteraction.click(self, x, y, move_back=move_back, name=name, move=move, down_time=down_time, key=key)
        return self._call_ok("click", x=int(x), y=int(y), key=key, down_time=float(down_time))

    @_serialized_input
    def mouse_down(self, x=-1, y=-1, name=None, key="left"):
        if self._call_ok("mouse_down", x=int(x), y=int(y), key=key):
            self._held_buttons.add(key)
            return True
        return False

    @_serialized_input
    def mouse_up(self, key="left", name=None):
        ok = self._call_ok("mouse_up", key=key)
        if ok:
            self._held_buttons.discard(key)
        return ok

    @_serialized_input
    def move(self, x, y):
        return self._call_ok("move", x=int(x), y=int(y))

    @_serialized_input
    def move_relative(self, dx, dy, *, steps: int = 1, delay: float = 0.0):
        dx_i, dy_i = int(dx), int(dy)
        steps_i = max(1, int(steps))
        delay_f = max(0.0, float(delay))
        if self._supports_ap_agent():
            return self._call_ok("move_relative", dx=dx_i, dy=dy_i, steps=steps_i, delay=delay_f)
        for i in range(1, steps_i + 1):
            step_dx = round(dx_i * i / steps_i) - round(dx_i * (i - 1) / steps_i)
            step_dy = round(dy_i * i / steps_i) - round(dy_i * (i - 1) / steps_i)
            if not self._call_ok("move_relative", dx=step_dx, dy=step_dy):
                return False
            if delay_f > 0:
                time.sleep(delay_f)
        return True

    @_serialized_input
    def smooth_drag(self, start: tuple[float, float], end: tuple[float, float], duration: float = 0.12) -> bool:
        sx, sy = round(start[0]), round(start[1])
        ex, ey = round(end[0]), round(end[1])
        dur = max(0.0, float(duration))
        if self._supports_ap_agent():
            return self._call_ok("smooth_drag", from_x=sx, from_y=sy, to_x=ex, to_y=ey, duration=dur)
        distance = math.hypot(ex - sx, ey - sy)
        steps = max(2, min(40, int(distance / 5)))
        sleep_time = dur / steps
        for i in range(steps + 1):
            t = i / steps
            x = round(sx + (ex - sx) * t)
            y = round(sy + (ey - sy) * t)
            if not self._call_ok("move", x=x, y=y):
                return False
            if sleep_time > 0:
                time.sleep(sleep_time)
        return True

    @_serialized_input
    def scroll(self, x, y, scroll_amount):
        return self._call_ok("scroll", x=int(x), y=int(y), amount=int(scroll_amount))

    @_serialized_input
    def swipe(self, from_x, from_y, to_x, to_y, duration, settle_time=0):
        return self._call_ok(
            "swipe",
            from_x=int(from_x),
            from_y=int(from_y),
            to_x=int(to_x),
            to_y=int(to_y),
            duration=float(duration) / 1000,
            settle_time=float(settle_time or 0),
        )

    def send_key(self, key, down_time=0.02):
        BaseInteraction.send_key(self, key, down_time)
        source = normalize_key(key)
        duration = float(down_time)
        with self.input_lock:
            if duration <= _SINGLE_RPC_KEY_MAX_DOWN_TIME and source not in self._pressed_keys:
                target = agent_key_name(key_mapping.resolve(source))
                if not any(held == target for held, _ in self._pressed_keys.values()):
                    return self._call_ok("send_key", key=target, down_time=duration)
        if not self.send_key_down(key):
            return False
        try:
            time.sleep(max(duration, 0.01))
        finally:
            released = self.send_key_up(key)
        return released

    @_serialized_input
    def send_key_down(self, key, activate=True):
        if (
            not activate
            and self.hwnd_window is not None
            and not (self.hwnd_window.exists and self.hwnd_window.is_foreground())
        ):
            return False
        source = normalize_key(key)
        if source in self._pending_key_releases and not self.send_key_up(source):
            return False
        existing = self._pressed_keys.get(source)
        if existing is not None:
            target, count = existing
            self._pressed_keys[source] = (target, count + 1)
            return True
        target = agent_key_name(key_mapping.resolve(source))
        already_held = any(held == target for held, _ in self._pressed_keys.values())
        if not already_held and not self._call_ok("key_down", key=target):
            return False
        self._pressed_keys[source] = (target, 1)
        return True

    @_serialized_input
    def send_key_up(self, key):
        source = normalize_key(key)
        existing = self._pressed_keys.get(source)
        if existing is None:
            return True
        target, count = existing
        if count > 1:
            self._pressed_keys[source] = (target, count - 1)
            return True
        still_held = any(k != source and held == target for k, (held, _) in self._pressed_keys.items())
        if not still_held and not self._call_ok("key_up", key=target):
            self._pending_key_releases.add(source)
            return False
        del self._pressed_keys[source]
        self._pending_key_releases.discard(source)
        return True

    @_serialized_input
    def input_text(self, text):
        return self._call_ok("input_text", text=str(text))

    def on_run(self):
        if self.hwnd_window is not None:
            self.hwnd_window.bring_to_front()

    @_serialized_input
    def on_destroy(self):
        client = self._client or getattr(self.capture, "client", None)
        if client is not None:
            released_keys: set[str] = set()
            for target, _ in self._pressed_keys.values():
                if target not in released_keys:
                    client.try_call("key_up", key=target)
                    released_keys.add(target)
            for button in list(self._held_buttons):
                client.try_call("mouse_up", key=button)
        self._pressed_keys.clear()
        self._pending_key_releases.clear()
        self._held_buttons.clear()


_EXPLORER_POLICIES_KEY = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
_STARTUP_APPROVED_BASE = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved"
_STARTUP_APPROVED_FOLDER_KEY = rf"{_STARTUP_APPROVED_BASE}\StartupFolder"
_STARTUP_APPROVED_RUN_KEY = rf"{_STARTUP_APPROVED_BASE}\Run"
_STARTUP_APPROVED_RUN32_KEY = rf"{_STARTUP_APPROVED_BASE}\Run32"
_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN32_KEY = r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Run"
_UWP_STARTUP_ROOT = r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\SystemAppData"
_UWP_PROTECTED_PREFIXES = ("microsoft.windows.", "microsoftwindows.")

_ROOT_NAMES = {
    winreg.HKEY_CURRENT_USER: "HKCU",
    winreg.HKEY_LOCAL_MACHINE: "HKLM",
}
_NAME_TO_ROOT = {name: root for root, name in _ROOT_NAMES.items()}
_GUARD_REGISTRY_ENTRIES: tuple[tuple[int, str], ...] = (
    (winreg.HKEY_CURRENT_USER, "DisableCurrentUserRun"),
    (winreg.HKEY_CURRENT_USER, "DisableCurrentUserRunOnce"),
    (winreg.HKEY_LOCAL_MACHINE, "DisableCurrentUserRun"),
    (winreg.HKEY_LOCAL_MACHINE, "DisableLocalMachineRun"),
    (winreg.HKEY_LOCAL_MACHINE, "DisableCurrentUserRunOnce"),
    (winreg.HKEY_LOCAL_MACHINE, "DisableLocalMachineRunOnce"),
)
_TASK_ENUM_HIDDEN = 1
_TASK_TRIGGER_LOGON = 9
_TASK_TRIGGER_SESSION_STATE_CHANGE = 11
_GUARDED_TASK_TRIGGERS = (_TASK_TRIGGER_LOGON, _TASK_TRIGGER_SESSION_STATE_CHANGE)
_PROTECTED_TASK_PREFIXES = ("\\microsoft\\",)
_PROTECTED_TASK_NAMES = ("okscript_",)

# NetEase MuMu Remote / UU Remote (GameViewer) services host session-1 backends that
# listen for WTS_SESSION_LOGON and immediately send ClosePlayer to host MuMu emulators
# whenever a child session signs in.
_GUARDED_SERVICE_NAMES: tuple[str, ...] = ("MuMuRemoteService", "GameViewerService")
_GUARDED_SERVICE_BACKENDS: dict[str, str] = {
    "mumuremoteservice": "mumuremotebackend.exe",
    "gameviewerservice": "gameviewerserver.exe",
}
_GUARDED_SERVICE_PROCESS_NAMES: frozenset[str] = frozenset(_GUARDED_SERVICE_BACKENDS.values())
_SERVICE_STOP_TIMEOUT = 6.0
_SERVICE_BACKEND_EXIT_TIMEOUT = 2.0
_SERVICE_ERROR_ALREADY_RUNNING = 1056
_SERVICE_ERROR_NOT_ACTIVE = 1062

DEFAULT_LOGON_REGISTRY_TIMEOUT = 120.0
DEFAULT_LOGON_TASK_TIMEOUT = 90.0
POST_LOGIN_REGISTRY_HOLD = 60.0
POST_LOGIN_TASK_HOLD = 20.0


def _logon_guard_state_path() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "ok-script", "child_session", "startup_guard_state.json")


def _write_guard_state(
    path: str,
    registry: Sequence[tuple[int, str, int | None]],
    tasks: Sequence[str],
    *,
    startup_approved: Sequence[tuple[int, str, str, bytes | None]] = (),
    uwp_startup: Sequence[tuple[str, int]] = (),
    services: Sequence[str] = (),
) -> None:
    if not registry and not tasks and not startup_approved and not uwp_startup and not services:
        with suppress(OSError):
            os.remove(path)
        return
    payload = {
        "owner_pid": os.getpid(),
        "registry": [
            {"root": _ROOT_NAMES[root], "name": name, "previous": previous}
            for root, name, previous in registry
            if root in _ROOT_NAMES
        ],
        "startup_approved": [
            {
                "root": _ROOT_NAMES[root],
                "subkey": subkey,
                "name": name,
                "previous": previous.hex() if previous is not None else None,
            }
            for root, subkey, name, previous in startup_approved
            if root in _ROOT_NAMES
        ],
        "uwp_startup": [{"subkey": subkey, "previous": int(previous)} for subkey, previous in uwp_startup],
        "tasks": list(tasks),
        "services": list(services),
    }
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except OSError as exc:
        logger.debug(f"could not persist logon guard state: {exc}")


def _restore_registry_entries(entries: Sequence[tuple[int, str, int | None]]) -> None:
    for root, value_name, previous in entries:
        try:
            with winreg.OpenKey(root, _EXPLORER_POLICIES_KEY, 0, winreg.KEY_SET_VALUE) as key:
                if previous is None:
                    with suppress(FileNotFoundError):
                        winreg.DeleteValue(key, value_name)
                else:
                    winreg.SetValueEx(key, value_name, 0, winreg.REG_DWORD, int(previous))
        except OSError:
            pass


def _make_startup_approved_disabled_blob() -> bytes:
    """Build Task Manager's 12-byte disabled StartupApproved REG_BINARY blob (0x03 + UTC FILETIME)."""
    filetime = int((time.time() + 11644473600) * 10_000_000)
    return struct.pack("<IQ", 3, max(0, filetime))


def _is_startup_approved_disabled(data: object) -> bool:
    return isinstance(data, (bytes, bytearray)) and len(data) >= 1 and bool(data[0] & 1)


def _resolve_startup_folders() -> tuple[str | None, str | None]:
    user_folder: str | None = None
    common_folder: str | None = None
    try:
        from win32com.shell import shell, shellcon

        user_folder = shell.SHGetFolderPath(0, shellcon.CSIDL_STARTUP, 0, 0)
        common_folder = shell.SHGetFolderPath(0, shellcon.CSIDL_COMMON_STARTUP, 0, 0)
    except Exception:
        appdata = os.environ.get("APPDATA")
        programdata = os.environ.get("PROGRAMDATA")
        if appdata:
            user_folder = os.path.join(appdata, r"Microsoft\Windows\Start Menu\Programs\Startup")
        if programdata:
            common_folder = os.path.join(programdata, r"Microsoft\Windows\Start Menu\Programs\Startup")
    return user_folder, common_folder


def _list_startup_folder_items(folder: str | None) -> list[str]:
    if not folder or not os.path.isdir(folder):
        return []
    items: list[str] = []
    try:
        for name in os.listdir(folder):
            if name.lower() == "desktop.ini":
                continue
            if os.path.isfile(os.path.join(folder, name)):
                items.append(name)
    except OSError:
        return []
    return items


def _list_registry_value_names(root: int, subkey: str) -> list[str]:
    names: list[str] = []
    try:
        with winreg.OpenKey(root, subkey, 0, winreg.KEY_READ) as key:
            index = 0
            while True:
                try:
                    name, _, _ = winreg.EnumValue(key, index)
                    if name:
                        names.append(str(name))
                    index += 1
                except OSError:
                    break
    except OSError:
        return []
    return names


def _disable_startup_approved_value(
    root: int, subkey: str, value_name: str, disabled_blob: bytes
) -> tuple[int, str, str, bytes | None] | None:
    try:
        with winreg.CreateKeyEx(root, subkey, 0, winreg.KEY_READ | winreg.KEY_SET_VALUE) as key:
            try:
                existing, _ = winreg.QueryValueEx(key, value_name)
                if _is_startup_approved_disabled(existing):
                    return None
                if not isinstance(existing, (bytes, bytearray)):
                    return None
                previous: bytes | None = bytes(existing)
            except FileNotFoundError:
                previous = None
            winreg.SetValueEx(key, value_name, 0, winreg.REG_BINARY, disabled_blob)
            return (root, subkey, value_name, previous)
    except OSError:
        return None


def _pause_startup_approved() -> list[tuple[int, str, str, bytes | None]]:
    """Temporarily mark Startup-folder shortcuts and Run/Run32 items disabled in Explorer's StartupApproved."""
    disabled_blob = _make_startup_approved_disabled_blob()
    targets: list[tuple[int, str, str]] = []
    user_folder, common_folder = _resolve_startup_folders()
    for name in _list_startup_folder_items(user_folder):
        targets.append((winreg.HKEY_CURRENT_USER, _STARTUP_APPROVED_FOLDER_KEY, name))
    for name in _list_startup_folder_items(common_folder):
        targets.append((winreg.HKEY_LOCAL_MACHINE, _STARTUP_APPROVED_FOLDER_KEY, name))
        targets.append((winreg.HKEY_CURRENT_USER, _STARTUP_APPROVED_FOLDER_KEY, name))
    for name in _list_registry_value_names(winreg.HKEY_CURRENT_USER, _RUN_KEY):
        targets.append((winreg.HKEY_CURRENT_USER, _STARTUP_APPROVED_RUN_KEY, name))
    for name in _list_registry_value_names(winreg.HKEY_LOCAL_MACHINE, _RUN_KEY):
        targets.append((winreg.HKEY_LOCAL_MACHINE, _STARTUP_APPROVED_RUN_KEY, name))
    for name in _list_registry_value_names(winreg.HKEY_LOCAL_MACHINE, _RUN32_KEY):
        targets.append((winreg.HKEY_LOCAL_MACHINE, _STARTUP_APPROVED_RUN32_KEY, name))

    saved: list[tuple[int, str, str, bytes | None]] = []
    seen: set[tuple[int, str, str]] = set()
    for root, subkey, name in targets:
        dedup_key = (root, subkey.lower(), name.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        entry = _disable_startup_approved_value(root, subkey, name, disabled_blob)
        if entry is not None:
            saved.append(entry)
    return saved


def _restore_startup_approved(entries: Sequence[tuple[int, str, str, bytes | None]]) -> None:
    for root, subkey, value_name, previous in entries:
        try:
            with winreg.OpenKey(root, subkey, 0, winreg.KEY_SET_VALUE) as key:
                if previous is None:
                    with suppress(FileNotFoundError):
                        winreg.DeleteValue(key, value_name)
                else:
                    winreg.SetValueEx(key, value_name, 0, winreg.REG_BINARY, previous)
        except OSError:
            pass


def _enum_subkey_names(root: int, subkey: str) -> list[str]:
    names: list[str] = []
    try:
        with winreg.OpenKey(root, subkey, 0, winreg.KEY_READ) as key:
            index = 0
            while True:
                try:
                    names.append(winreg.EnumKey(key, index))
                    index += 1
                except OSError:
                    break
    except OSError:
        return []
    return names


def _pause_uwp_startup_tasks() -> list[tuple[str, int]]:
    """Temporarily disable user-enabled non-system MSIX/UWP StartupTasks (State 2 -> 1)."""
    paused: list[tuple[str, int]] = []
    for pkg in _enum_subkey_names(winreg.HKEY_CURRENT_USER, _UWP_STARTUP_ROOT):
        if pkg.lower().startswith(_UWP_PROTECTED_PREFIXES):
            continue
        pkg_path = f"{_UWP_STARTUP_ROOT}\\{pkg}"
        for task_id in _enum_subkey_names(winreg.HKEY_CURRENT_USER, pkg_path):
            task_path = f"{pkg_path}\\{task_id}"
            try:
                with winreg.OpenKey(
                    winreg.HKEY_CURRENT_USER, task_path, 0, winreg.KEY_READ | winreg.KEY_SET_VALUE
                ) as key:
                    state, reg_type = winreg.QueryValueEx(key, "State")
                    if reg_type == winreg.REG_DWORD and int(state) == 2:
                        winreg.SetValueEx(key, "State", 0, winreg.REG_DWORD, 1)
                        paused.append((task_path, 2))
            except OSError:
                continue
    return paused


def _restore_uwp_startup_tasks(entries: Sequence[tuple[str, int]]) -> None:
    for subkey, previous in entries:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey, 0, winreg.KEY_SET_VALUE) as key:
                winreg.SetValueEx(key, "State", 0, winreg.REG_DWORD, int(previous))
        except OSError:
            pass


def _run_with_task_scheduler[T](action: Callable[..., T]) -> T:
    import pythoncom
    import win32com.client

    co_initialized = False
    try:
        pythoncom.CoInitialize()
        co_initialized = True
    except pythoncom.com_error:
        pass

    def _invoke():
        service = win32com.client.Dispatch("Schedule.Service")
        service.Connect()
        return action(service)

    try:
        return _invoke()
    finally:
        if co_initialized:
            pythoncom.CoUninitialize()


def _should_guard_task_folder(folder_path: str) -> bool:
    normalized = (folder_path or "\\").lower()
    if normalized == "\\microsoft":
        return False
    return not normalized.startswith(_PROTECTED_TASK_PREFIXES)


def _pause_user_logon_tasks() -> list[str]:
    paused: list[str] = []

    def _collect_and_pause(service) -> list[str]:
        def walk(folder):
            if not _should_guard_task_folder(folder.Path):
                return
            try:
                folder_tasks = list(folder.GetTasks(_TASK_ENUM_HIDDEN))
            except Exception as exc:
                logger.warning(f"could not enumerate tasks in {getattr(folder, 'Path', '?')}: {exc}")
                folder_tasks = []
            for task in folder_tasks:
                try:
                    if not task.Enabled:
                        continue
                    task_name = str(task.Name or "").lower()
                    if any(task_name.startswith(prefix) for prefix in _PROTECTED_TASK_NAMES):
                        continue
                    triggers = task.Definition.Triggers
                    has_logon = any(
                        getattr(trigger, "Type", None) in _GUARDED_TASK_TRIGGERS and getattr(trigger, "Enabled", False)
                        for trigger in triggers
                    )
                    if not has_logon:
                        continue
                    task.Enabled = False
                    paused.append(str(task.Path))
                except Exception as exc:
                    logger.warning(f"skipping logon task guard for {getattr(task, 'Path', '?')}: {exc}")
            try:
                subfolders = list(folder.GetFolders(0))
            except Exception as exc:
                logger.debug(f"could not enumerate task subfolders in {getattr(folder, 'Path', '?')}: {exc}")
                subfolders = []
            for sub in subfolders:
                walk(sub)

        walk(service.GetFolder("\\"))
        return paused

    try:
        return _run_with_task_scheduler(_collect_and_pause)
    except Exception as exc:
        logger.warning(f"could not pause user logon scheduled tasks: {exc}")
        return paused


def _resume_scheduled_tasks(task_paths: Sequence[str]) -> None:
    if not task_paths:
        return

    def _resume(service) -> None:
        root = service.GetFolder("\\")
        for full_path in task_paths:
            try:
                folder_path, _, task_name = full_path.rpartition("\\")
                folder = root if not folder_path else service.GetFolder(folder_path)
                task = folder.GetTask(task_name)
                if not task.Enabled:
                    task.Enabled = True
            except Exception as exc:
                logger.warning(f"could not re-enable logon scheduled task {full_path}: {exc}")

    try:
        _run_with_task_scheduler(_resume)
    except Exception as exc:
        logger.warning(f"could not connect to Task Scheduler to restore tasks: {exc}")


def _discover_conflicting_services() -> list[tuple[str, int]]:
    """Return ``(service_name, pid)`` for running services whose backends close host MuMu on session logon."""
    import psutil
    import win32service

    active_states = {
        win32service.SERVICE_RUNNING,
        win32service.SERVICE_START_PENDING,
        win32service.SERVICE_CONTINUE_PENDING,
    }
    known_lower = {name.lower() for name in _GUARDED_SERVICE_NAMES}
    scm = None
    try:
        scm = win32service.OpenSCManager(None, None, win32service.SC_MANAGER_ENUMERATE_SERVICE)
        # pywin32's runtime EnumServicesStatusEx takes (scm, ServiceType, ServiceState, GroupName=None);
        # types-pywin32 erroneously lists an extra InfoLevel parameter.
        enum_services = cast(
            Callable[[object, int, int], Sequence[Mapping[str, object]]],
            win32service.EnumServicesStatusEx,
        )
        running = enum_services(scm, win32service.SERVICE_WIN32, win32service.SERVICE_ACTIVE)
    except Exception as exc:
        logger.debug(f"could not enumerate active services for logon guard: {exc}")
        return []
    finally:
        if scm is not None:
            with suppress(Exception):
                win32service.CloseServiceHandle(scm)

    pid_to_service: dict[int, str] = {}
    name_to_entry: dict[str, tuple[str, int]] = {}
    for svc in running:
        if svc.get("CurrentState") not in active_states:
            continue
        svc_name = str(svc.get("ServiceName") or "")
        raw_pid = svc.get("ProcessId")
        svc_pid = int(raw_pid) if isinstance(raw_pid, int) else 0
        if not svc_name:
            continue
        name_to_entry[svc_name.lower()] = (svc_name, svc_pid)
        if svc_pid > 0:
            pid_to_service[svc_pid] = svc_name

    discovered: list[tuple[str, int]] = []
    seen: set[str] = set()
    for preferred in _GUARDED_SERVICE_NAMES:
        entry = name_to_entry.get(preferred.lower())
        if entry is not None:
            discovered.append(entry)
            seen.add(entry[0].lower())

    for proc in psutil.process_iter(["pid", "ppid", "name"]):
        try:
            proc_name = (proc.info["name"] or "").lower()
            if proc_name not in _GUARDED_SERVICE_PROCESS_NAMES:
                continue
            ppid = int(proc.info["ppid"] or 0)
            owner_name = pid_to_service.get(ppid)
            if owner_name and owner_name.lower() not in seen:
                discovered.append((owner_name, ppid))
                seen.add(owner_name.lower())
        except Exception:
            continue

    # Also catch any known service that is running even if its service name case differs.
    for low, entry in name_to_entry.items():
        if low in known_lower and low not in seen:
            discovered.append(entry)
            seen.add(low)
    return discovered


def _wait_for_service_backends_exit(
    stopped_service_pids: set[int],
    expected_backend_names: set[str],
    *,
    timeout: float = _SERVICE_BACKEND_EXIT_TIMEOUT,
) -> None:
    """Wait until host-session MuMuRemoteBackend / GameViewerServer exit after their services stop."""
    import psutil
    from ok.child_session import win_api

    if not stopped_service_pids and not expected_backend_names:
        return
    current_session = win_api.current_session_id()
    deadline = time.monotonic() + max(0.0, float(timeout))
    kill_threshold = time.monotonic() + min(1.0, max(0.0, float(timeout)) * 0.5)
    while True:
        lingering: list[object] = []
        for proc in psutil.process_iter(["pid", "ppid", "name"]):
            try:
                name = (proc.info["name"] or "").lower()
                if name not in _GUARDED_SERVICE_PROCESS_NAMES:
                    continue
                pid = int(proc.info["pid"])
                ppid = int(proc.info["ppid"] or 0)
                if ppid in stopped_service_pids or (
                    name in expected_backend_names and win_api.process_session_id(pid) == current_session
                ):
                    lingering.append(proc)
            except Exception:
                continue
        if not lingering:
            return
        now = time.monotonic()
        if now >= kill_threshold:
            for proc in lingering:
                try:
                    kill_fn = getattr(proc, "kill", None)
                    if callable(kill_fn):
                        kill_fn()
                        logger.info(
                            f"terminated lingering remote backend {getattr(proc, 'info', {}).get('name')} "
                            f"pid={getattr(proc, 'info', {}).get('pid')}"
                        )
                except Exception:
                    pass
            kill_threshold = deadline + 1.0
        if now >= deadline:
            return
        time.sleep(0.05)


def _stop_conflicting_services(
    on_service_stopped: Callable[[str], None] | None = None,
    *,
    stop_timeout: float = _SERVICE_STOP_TIMEOUT,
    backend_exit_timeout: float = _SERVICE_BACKEND_EXIT_TIMEOUT,
) -> list[str]:
    """Temporarily stop running NetEase remote services before child-session logon."""
    import win32service

    targets = _discover_conflicting_services()
    if not targets:
        return []

    stopped: list[str] = []
    stopped_pids: set[int] = set()
    expected_backends: set[str] = set()
    pending = []
    scm = None
    try:
        scm = win32service.OpenSCManager(None, None, win32service.SC_MANAGER_CONNECT)
        for name, svc_pid in targets:
            svc = None
            try:
                svc = win32service.OpenService(
                    scm,
                    name,
                    win32service.SERVICE_QUERY_STATUS | win32service.SERVICE_STOP,
                )
                state = win32service.QueryServiceStatus(svc)[1]
                if state == win32service.SERVICE_STOPPED:
                    win32service.CloseServiceHandle(svc)
                    continue
                if state != win32service.SERVICE_STOP_PENDING:
                    try:
                        win32service.ControlService(svc, win32service.SERVICE_CONTROL_STOP)
                    except Exception as exc:
                        if getattr(exc, "winerror", None) == _SERVICE_ERROR_NOT_ACTIVE:
                            win32service.CloseServiceHandle(svc)
                            continue
                        raise
                stopped.append(name)
                if svc_pid > 0:
                    stopped_pids.add(svc_pid)
                backend = _GUARDED_SERVICE_BACKENDS.get(name.lower())
                if backend:
                    expected_backends.add(backend)
                if on_service_stopped is not None:
                    on_service_stopped(name)
                pending.append((name, svc))
                svc = None
            except Exception as exc:
                logger.warning(f"could not stop conflicting service {name} before child-session logon: {exc}")
                if svc is not None:
                    with suppress(Exception):
                        win32service.CloseServiceHandle(svc)

        deadline = time.monotonic() + max(0.0, float(stop_timeout))
        while pending and time.monotonic() < deadline:
            still_pending = []
            for name, svc in pending:
                try:
                    state = win32service.QueryServiceStatus(svc)[1]
                    if state == win32service.SERVICE_STOPPED:
                        win32service.CloseServiceHandle(svc)
                    else:
                        still_pending.append((name, svc))
                except Exception:
                    with suppress(Exception):
                        win32service.CloseServiceHandle(svc)
            pending = still_pending
            if pending:
                time.sleep(0.05)

        if pending:
            logger.warning(f"timed out waiting for conflicting services to stop: {[name for name, _ in pending]}")
    except Exception as exc:
        logger.warning(f"could not connect to SCM to guard conflicting services: {exc}")
    finally:
        for _, svc in pending:
            with suppress(Exception):
                win32service.CloseServiceHandle(svc)
        if scm is not None:
            with suppress(Exception):
                win32service.CloseServiceHandle(scm)

    if stopped:
        _wait_for_service_backends_exit(stopped_pids, expected_backends, timeout=backend_exit_timeout)
    return stopped


def _start_services(service_names: Sequence[str], *, wait_stop_timeout: float = 3.0) -> None:
    if not service_names:
        return
    import win32service

    scm = None
    try:
        scm = win32service.OpenSCManager(None, None, win32service.SC_MANAGER_CONNECT)
        for name in service_names:
            svc = None
            try:
                svc = win32service.OpenService(
                    scm,
                    name,
                    win32service.SERVICE_QUERY_STATUS | win32service.SERVICE_START,
                )
                state = win32service.QueryServiceStatus(svc)[1]
                if state in (win32service.SERVICE_RUNNING, win32service.SERVICE_START_PENDING):
                    continue
                if state == win32service.SERVICE_STOP_PENDING:
                    deadline = time.monotonic() + max(0.0, float(wait_stop_timeout))
                    while state == win32service.SERVICE_STOP_PENDING and time.monotonic() < deadline:
                        time.sleep(0.05)
                        state = win32service.QueryServiceStatus(svc)[1]
                if state == win32service.SERVICE_STOPPED:
                    try:
                        win32service.StartService(svc, None)
                    except Exception as exc:
                        if getattr(exc, "winerror", None) != _SERVICE_ERROR_ALREADY_RUNNING:
                            raise
            except Exception as exc:
                logger.warning(f"could not restart guarded service {name}: {exc}")
            finally:
                if svc is not None:
                    with suppress(Exception):
                        win32service.CloseServiceHandle(svc)
    except Exception as exc:
        logger.warning(f"could not connect to SCM to restart guarded services: {exc}")
    finally:
        if scm is not None:
            with suppress(Exception):
                win32service.CloseServiceHandle(scm)


def recover_stale_logon_guard(state_path: str | None = None) -> bool:
    """Restore any policies, StartupApproved entries, UWP tasks, logon tasks, or services left guarded."""
    import psutil

    path = state_path or _logon_guard_state_path()
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, ValueError):
        with suppress(OSError):
            os.remove(path)
        return False
    owner_pid = state.get("owner_pid")
    if isinstance(owner_pid, int) and owner_pid != os.getpid() and psutil.pid_exists(owner_pid):
        return False

    reg_entries: list[tuple[int, str, int | None]] = []
    for item in state.get("registry") or ():
        root = _NAME_TO_ROOT.get(item.get("root"))
        name = item.get("name")
        if root is not None and isinstance(name, str):
            prev = item.get("previous")
            reg_entries.append((root, name, int(prev) if prev is not None else None))

    approved_entries: list[tuple[int, str, str, bytes | None]] = []
    for item in state.get("startup_approved") or ():
        root = _NAME_TO_ROOT.get(item.get("root"))
        subkey = item.get("subkey")
        name = item.get("name")
        if root is not None and isinstance(subkey, str) and isinstance(name, str):
            prev_hex = item.get("previous")
            prev_bytes: bytes | None = None
            if isinstance(prev_hex, str):
                with suppress(ValueError):
                    prev_bytes = bytes.fromhex(prev_hex)
            approved_entries.append((root, subkey, name, prev_bytes))

    uwp_entries: list[tuple[str, int]] = []
    for item in state.get("uwp_startup") or ():
        subkey = item.get("subkey")
        prev = item.get("previous")
        if isinstance(subkey, str) and prev is not None:
            uwp_entries.append((subkey, int(prev)))

    tasks = [str(p) for p in (state.get("tasks") or ()) if p]
    services = [str(s) for s in (state.get("services") or ()) if s]

    if services:
        _start_services(services)
    if tasks:
        _resume_scheduled_tasks(tasks)
    if uwp_entries:
        _restore_uwp_startup_tasks(uwp_entries)
    if approved_entries:
        _restore_startup_approved(approved_entries)
    if reg_entries:
        _restore_registry_entries(reg_entries)
    with suppress(OSError):
        os.remove(path)
    logger.info(
        f"recovered stale child-session logon guard (registry={len(reg_entries)}, "
        f"startup_approved={len(approved_entries)}, uwp_startup={len(uwp_entries)}, "
        f"tasks={tasks}, services={services})"
    )
    return True


class ChildSessionLogonGuard:
    """Two-stage logon guard blocking startup apps and conflicting remote services during child-session sign-in.

    Protects against:
    - Host startup apps launching in the child session (e.g. Clash Verge popping up its host window)
      across Policies\\Explorer Run/RunOnce, Explorer\\StartupApproved (StartupFolder + Run + Run32),
      MSIX/UWP StartupTasks, and visible/hidden Task Scheduler Logon/SessionStateChange tasks.
    - NetEase remote services (MuMuRemoteService / GameViewerService) whose session-1 backends
      listen for WTS_SESSION_LOGON and immediately shut down host MuMu emulator instances.

    Stays active through ``on_login_complete()`` + post-login hold windows and persists
    crash-recovery state so interrupted runs restore cleanly on next start.
    """

    def __init__(
        self,
        timeout: float = DEFAULT_LOGON_REGISTRY_TIMEOUT,
        *,
        task_timeout: float = DEFAULT_LOGON_TASK_TIMEOUT,
        post_login_registry_hold: float = POST_LOGIN_REGISTRY_HOLD,
        post_login_task_hold: float = POST_LOGIN_TASK_HOLD,
        state_path: str | None = None,
    ):
        self._lock = Lock()
        self._state_path = state_path or _logon_guard_state_path()
        self._post_login_registry_hold = max(0.0, float(post_login_registry_hold))
        self._post_login_task_hold = max(0.0, float(post_login_task_hold))
        self._saved_registry: list[tuple[int, str, int | None]] = []
        self._saved_startup_approved: list[tuple[int, str, str, bytes | None]] = []
        self._saved_uwp_startup: list[tuple[str, int]] = []
        self._paused_tasks: list[str] = []
        self._stopped_services: list[str] = []
        self._restoring = False
        self._restored = False
        self._reg_timer: Timer | None = None
        self._task_timer: Timer | None = None

        recover_stale_logon_guard(self._state_path)
        for root, value_name in _GUARD_REGISTRY_ENTRIES:
            self._apply_registry(root, value_name)
        self._saved_startup_approved = _pause_startup_approved()
        self._saved_uwp_startup = _pause_uwp_startup_tasks()
        self._paused_tasks = _pause_user_logon_tasks()
        self._persist_state_locked()

        def _record_stopped_service(name: str) -> None:
            with self._lock:
                if name not in self._stopped_services:
                    self._stopped_services.append(name)
                    self._persist_state_locked()

        stopped_services = _stop_conflicting_services(on_service_stopped=_record_stopped_service)
        with self._lock:
            for name in stopped_services:
                if name not in self._stopped_services:
                    self._stopped_services.append(name)
            self._persist_state_locked()

        logger.info(
            f"child session logon guard enabled: registry={len(self._saved_registry)}, "
            f"startup_approved={len(self._saved_startup_approved)}, "
            f"uwp_startup={len(self._saved_uwp_startup)}, "
            f"tasks={self._paused_tasks}, services={self._stopped_services}"
        )
        atexit.register(self.restore)
        if task_timeout > 0 and (self._paused_tasks or self._stopped_services):
            self._schedule_task_restore(task_timeout)
        if timeout > 0:
            self._schedule_registry_restore(timeout)

    def _persist_state_locked(self) -> None:
        _write_guard_state(
            self._state_path,
            self._saved_registry,
            self._paused_tasks,
            startup_approved=self._saved_startup_approved,
            uwp_startup=self._saved_uwp_startup,
            services=self._stopped_services,
        )

    def _apply_registry(self, root: int, value_name: str) -> None:
        try:
            with winreg.CreateKeyEx(
                root,
                _EXPLORER_POLICIES_KEY,
                0,
                winreg.KEY_READ | winreg.KEY_SET_VALUE,
            ) as key:
                try:
                    previous, _ = winreg.QueryValueEx(key, value_name)
                    prev_value: int | None = int(previous)
                except FileNotFoundError:
                    prev_value = None
                self._saved_registry.append((root, value_name, prev_value))
                winreg.SetValueEx(key, value_name, 0, winreg.REG_DWORD, 1)
        except OSError:
            pass

    def _schedule_task_restore(self, delay: float) -> None:
        with self._lock:
            if self._restoring or self._restored or not (self._paused_tasks or self._stopped_services):
                return
            if self._task_timer is not None:
                self._task_timer.cancel()
            timer = Timer(delay, self.restore_tasks)
            timer.daemon = True
            self._task_timer = timer
            timer.start()

    def _schedule_registry_restore(self, delay: float) -> None:
        with self._lock:
            if self._restoring or self._restored:
                return
            if self._reg_timer is not None:
                self._reg_timer.cancel()
            timer = Timer(delay, self.restore)
            timer.daemon = True
            self._reg_timer = timer
            timer.start()

    def on_login_complete(self) -> None:
        """Shorten task/service hold after Windows logon and keep Explorer startup guards through delayed startup."""
        with self._lock:
            if self._restoring or self._restored:
                return
            has_stage1 = bool(self._paused_tasks or self._stopped_services)
        logger.info(
            f"child session login complete: restoring tasks/services in {self._post_login_task_hold:.0f}s, "
            f"startup policies in {self._post_login_registry_hold:.0f}s"
        )
        if has_stage1:
            self._schedule_task_restore(self._post_login_task_hold)
        self._schedule_registry_restore(self._post_login_registry_hold)

    def restore_tasks(self) -> None:
        with self._lock:
            timer = self._task_timer
            self._task_timer = None
            tasks = list(self._paused_tasks)
            services = list(self._stopped_services)
            self._paused_tasks.clear()
            self._stopped_services.clear()
        if timer is not None:
            timer.cancel()
        if not tasks and not services:
            return
        if services:
            _start_services(services)
        if tasks:
            _resume_scheduled_tasks(tasks)
        with self._lock:
            if not self._restoring and not self._restored:
                self._persist_state_locked()
        if tasks:
            logger.info(f"child session logon guard restored scheduled tasks: {tasks}")
        if services:
            logger.info(f"child session logon guard restarted services: {services}")

    def restore(self) -> None:
        with self._lock:
            if self._restoring or self._restored:
                return
            self._restoring = True
            reg_timer = self._reg_timer
            task_timer = self._task_timer
            self._reg_timer = None
            self._task_timer = None
            saved_reg = list(self._saved_registry)
            saved_approved = list(self._saved_startup_approved)
            saved_uwp = list(self._saved_uwp_startup)
            paused_tasks = list(self._paused_tasks)
            stopped_services = list(self._stopped_services)
            self._saved_registry.clear()
            self._saved_startup_approved.clear()
            self._saved_uwp_startup.clear()
            self._paused_tasks.clear()
            self._stopped_services.clear()
        try:
            if reg_timer is not None:
                reg_timer.cancel()
            if task_timer is not None:
                task_timer.cancel()
            with suppress(Exception):
                atexit.unregister(self.restore)
            if stopped_services:
                _start_services(stopped_services)
                logger.info(f"child session logon guard restarted services: {stopped_services}")
            if paused_tasks:
                _resume_scheduled_tasks(paused_tasks)
                logger.info(f"child session logon guard restored scheduled tasks: {paused_tasks}")
            if saved_uwp:
                _restore_uwp_startup_tasks(saved_uwp)
                logger.info(f"child session logon guard restored UWP startup tasks ({len(saved_uwp)})")
            if saved_approved:
                _restore_startup_approved(saved_approved)
                logger.info(f"child session logon guard restored StartupApproved entries ({len(saved_approved)})")
            if saved_reg:
                _restore_registry_entries(saved_reg)
                logger.info(f"child session logon guard restored registry values ({len(saved_reg)})")
        finally:
            with self._lock:
                _write_guard_state(self._state_path, [], [])
                self._restored = True
