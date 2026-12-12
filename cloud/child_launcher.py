"""Run the official cloud game inside the Windows child session (``--backend child``).

The browser backend starts a Playwright Edge on the host desktop and pretends the
browser window is a Windows game window. The child-session backend cannot do that:
the Edge window lives in another Windows session and has no host handle, so this
module keeps the framework's native ``ChildSession`` path instead:

* frames: the agent's Windows Graphics Capture (``ChildSessionCaptureMethod``)
* input: the agent's injected mouse/keyboard (``CloudChildSessionInteraction``)
* display: the Child Session tab's RDP view

Only the device/start plumbing is replaced; the task pipeline, OCR and templates
are untouched.
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
from pathlib import Path

from ok import Logger, og
from ok.core.events import communicate
from ok.util.config import Config

from cloud.child_session_cloud import ChildSessionCloud
from src.core.user_data import CLOUD_PROFILE_DIR

logger = Logger.get_logger(__name__)

HERE = Path(__file__).resolve().parent
DEFAULT_PROFILE = CLOUD_PROFILE_DIR
AGENT_TIMEOUT = 90.0


class StartCancelled(Exception):
    """The user declined exclusive access or cancelled the pending start."""


def _confirm_exclusive() -> bool:
    # Startup runs on a worker thread. Use a native dialog with Cancel as default.
    return (
        ctypes.windll.user32.MessageBoxW(
            None,
            "云游戏需要独占此 Windows 子会话。每次连接都会关闭其中的本地游戏和所有 Edge 窗口，"
            "未保存的内容可能丢失。请先保存工作。\n\n确定后将记住此选择。是否继续？",
            "确认独占子会话",
            0x00000001 | 0x00000030 | 0x00000100,
        )
        == 1
    )


def _install_window(manager, window):
    from ok.device.capture_methods.child_session import ChildSessionWindow

    current = manager.hwnd_window
    if current is not None and not isinstance(current, ChildSessionWindow):
        manager._pc_hwnd_window = current
    manager.hwnd_window = window


class ChildCloudRuntime:
    """Process-wide owner of the child-session cloud backend."""

    def __init__(self, profile: Path):
        self.profile = Path(profile)
        self.cloud = None
        self.confirmed = Config("cloud_child_session", {"exclusive_confirmed": False})
        self._lock = threading.RLock()

    # --- lifecycle -------------------------------------------------------------

    def started(self) -> bool:
        return self.cloud is not None and self.cloud.connected()

    def ensure_started(self, cancelled=None) -> ChildSessionCloud:
        """Connect the child session, start Edge, and install the adapters."""
        with self._lock:
            exit_event = og.executor.exit_event if og.executor else threading.Event()

            def check_cancelled():
                if (exit_event is not None and exit_event.is_set()) or (cancelled and cancelled()):
                    raise StartCancelled

            check_cancelled()
            current = self.cloud
            if current is not None:
                if current.connected():
                    return current
                # A previous attempt left cleanup pending: retry it before replacing
                # the instance, otherwise held keys/Edge processes would be orphaned.
                if not current.disconnect():
                    raise RuntimeError("上一次云游戏会话未清理完成，请重试。")
                self.cloud = None
            manager = og.device_manager
            if manager is None:
                raise RuntimeError("设备管理器未就绪。")
            if self.confirmed.get("exclusive_confirmed") is not True:
                if not _confirm_exclusive():
                    raise StartCancelled
                check_cancelled()
                self.confirmed["exclusive_confirmed"] = True
            client = manager.child_session_client()
            if client.try_call("ping") is None:
                logger.info("child session is not ready; asking the UI to connect")
                communicate.child_session_connect.emit()  # ty: ignore[missing-attribute]
                reachable = client.wait_until_reachable(AGENT_TIMEOUT, exit_event, cancelled)
                check_cancelled()
                if not reachable:
                    raise RuntimeError("子会话未就绪。请先在「子会话」页连接，再重试。")
            check_cancelled()
            cloud = ChildSessionCloud(client, self.profile, exit_event)
            # Store the instance before connecting: a failed cleanup must stay
            # reachable from stop()/close() so it can be retried.
            self.cloud = cloud
            try:
                cloud.connect(check_cancelled)
            except Exception:
                self.cloud = None
                if not cloud.disconnect():
                    self.cloud = cloud
                    raise RuntimeError("云游戏会话清理失败，请重试。") from None
                raise
            self.install(manager)
            return cloud

    def install(self, manager) -> None:
        """Point the device manager at the cloud capture/interaction/window."""
        cloud = self.cloud
        if cloud is None:
            return
        manager.capture_method = cloud.capture
        manager.interaction = cloud.interaction
        _install_window(manager, cloud.window)
        manager.config["capture"] = "ChildSession"
        manager.config["interaction"] = "ChildSession"
        manager.device_dict.setdefault("pc", {}).update({"device": "windows", "connected": cloud.connected()})

    def stop(self) -> bool:
        """Disconnect the cloud Edge and give the child session back to the game."""
        with self._lock:
            cloud = self.cloud
            if cloud is None:
                return True
            ok = cloud.disconnect()
            if ok:
                self.cloud = None
            return ok

    def close(self) -> None:
        self.stop()


_runtime = None


def runtime() -> ChildCloudRuntime | None:
    return _runtime


def _patch_device_manager(runtime_obj: ChildCloudRuntime) -> None:
    import importlib

    manager = importlib.import_module("ok.device.DeviceManager")
    window_tracker = importlib.import_module("ok.device.capture_methods.hwnd_window")
    start_controller = importlib.import_module("ok.core.start_controller")
    from src.interaction.child_session import GameChildSessionInteraction

    # The cloud Edge only exists inside the child session: never search for it on
    # the host desktop, so update_pc_device keeps a logical hwnd=0 record.
    def find_host(title, exe_names, frame_width, frame_height, *args, **kwargs):
        return None, 0, None, 0, 0, 0, 0, []

    manager.find_hwnd = window_tracker.find_hwnd = find_host

    # Use the already-installed cloud objects instead of creating host capture.
    original_use_child = manager.DeviceManager._use_child_session_capture

    def use_child_session_capture(self):
        cloud = runtime_obj.cloud
        if cloud is None or not cloud.connected():
            return original_use_child(self)
        if self.capture_method is not cloud.capture:
            self.capture_method = cloud.capture
        if self.hwnd_window is not cloud.window:
            _install_window(self, cloud.window)
        if self.interaction is not None:
            self.interaction.capture = self.capture_method

    manager.DeviceManager._use_child_session_capture = use_child_session_capture

    # The ChildSession capture pairs with the project interaction class.
    manager.ChildSessionInteraction = GameChildSessionInteraction  # ty: ignore[invalid-assignment]

    def stop_hwnd(self):
        if not runtime_obj.stop():
            logger.error("cloud child session cleanup failed; keeping it for a retry")

    manager.DeviceManager._cloud_child_runtime = runtime_obj  # ty: ignore[missing-attribute]
    manager.DeviceManager.stop_hwnd = stop_hwnd

    original_close = manager.DeviceManager.close

    def close(self):
        runtime_obj.close()
        return original_close(self)

    manager.DeviceManager.close = close

    # The framework's own child-session start path only knows the local game.

    def _start_child_session(self, device, initial_refresh_done=False):
        try:
            cloud = runtime_obj.ensure_started(self._cancelled)
        except StartCancelled:
            communicate.starting_emulator.emit(True, None, 0)  # ty: ignore[missing-attribute]
            return False
        except Exception as exc:
            logger.error(f"cloud child session start failed: {exc}")
            communicate.starting_emulator.emit(True, str(exc), 0)  # ty: ignore[missing-attribute]
            return False
        if cloud.capture is None:
            return False
        # Let the framework verify capture/frame/resolution on the installed objects.
        if not self._wait_until_device_ready(refresh_first=not initial_refresh_done):
            return False
        communicate.starting_emulator.emit(True, None, 0)  # ty: ignore[missing-attribute]
        return True

    start_controller.StartController._start_child_session = _start_child_session

    # Refresh must not replace the cloud capture with the host factory.
    logger.info("cloud child-session backend installed")


def _patch_init() -> None:
    from ok.device.DeviceManager import DeviceManager

    from cloud.launcher import WindowChoiceApp

    def init_device_manager(self):
        # The cloud app normally swaps in its browser-specific WindowDevices; the
        # child backend keeps the framework DeviceManager and its ChildSession path.
        if self.device_manager is None:
            self.device_manager = DeviceManager(self.config, self.exit_event, self.global_config)
            og.device_manager = self.device_manager
        manager = self.device_manager
        if manager is None:
            return
        manager.config["capture"] = "ChildSession"
        manager.config["interaction"] = "ChildSession"
        manager.win_interaction_class = _interaction_class()
        if _runtime is not None:
            _patch_device_manager(_runtime)
        with contextlib.suppress(Exception):
            manager.update_browser_device()

    WindowChoiceApp.init_device_manager = init_device_manager


def _interaction_class():
    from src.interaction.child_session import GameChildSessionInteraction

    return GameChildSessionInteraction


def configure(profile: Path | None = None) -> None:
    """Install the child-session cloud backend before the OK application is created."""
    global _runtime
    _runtime = ChildCloudRuntime((profile or DEFAULT_PROFILE).resolve())
    from src.config import config

    # The virtual Windows device is the child-session Edge window.
    config["windows"] = {
        "hwnd_class": "Chrome_WidgetWin_1",
        "exe": ["msedge.exe"],
        "capture_method": ["ChildSession"],
        "interaction": [_interaction_class()],
        "calculate_pc_exe_path": lambda path: None,
        "check_hdr": False,
    }
    config["child_session"] = {"resolution": (1920, 1080)}
    config["config_folder"] = "configs/cloud_child"
    logger.info(f"cloud child-session backend configured, profile={_runtime.profile}")
    _patch_init()
