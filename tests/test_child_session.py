import json
import os
import tempfile
import threading
import time
import unittest
import winreg
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import numpy as np
from ok import og
from ok.child_session import agent_input, agent_server, host, win_api
from ok.child_session.client import AgentClient
from ok.child_session.protocol import AgentError
from ok.core import start_controller
from ok.device import DeviceManager as device_manager_module
from ok.device.capture_methods.child_session import ChildSessionCaptureMethod, ChildSessionWindow
from ok.device.interaction_methods.child_session import ChildSessionInteraction
from ok.task.TaskExecutor import TaskExecutor

from src.combat.combat import Combat
from src.combat.flash_defense import CombatFlashDefense, FlashDefenseSettings
from src.config import config as app_config
from src.core import game_window
from src.core.base_game_task import BaseGameTask
from src.core.base_mixin import framework_override_mixin, map_mixin, runtime_mixin
from src.interaction import child_session as cs
from src.interaction import child_session_agent
from src.interaction.key_mapping import key_mapping
from src.patches import child_session_patch, start_login_page_patch, task_login_patch
from src.route import navigation as route_navigation
from src.tasks.trigger.auto_minigame_task import AutoMinigameTask


class _FakeChildClient:
    def __init__(self, *, ap_agent=True, fail_commands=()):
        self.ap_agent = ap_agent
        self.fail_commands = set(fail_commands)
        self.calls: list[tuple[str, dict]] = []
        self.try_calls: list[tuple[str, dict]] = []
        self._info = {"pid": 4242, "port": 51234}

    def agent_info(self):
        return dict(self._info)

    def call(self, cmd, **kwargs):
        self.calls.append((cmd, dict(kwargs)))
        if cmd in self.fail_commands:
            raise AgentError(f"{cmd} failed")
        if cmd == "ping":
            reply = {"ok": True}
            if self.ap_agent:
                reply["ap_agent"] = True
            return reply
        return {"ok": True}

    def try_call(self, cmd, **kwargs):
        self.try_calls.append((cmd, dict(kwargs)))
        try:
            return self.call(cmd, **kwargs)
        except AgentError:
            return None


class _FakeChildWindow:
    is_child_session = True

    def __init__(self, *, remote_hwnd=9001, exists=True, foreground=True, iconic=False, width=1920, height=1080):
        self.hwnd = 0
        self.top_hwnd = 0
        self.remote_hwnd = remote_hwnd
        self._exists = exists
        self._foreground = foreground
        self._iconic = iconic
        self.width = width
        self.height = height
        self.bring_calls = 0
        self.refresh_calls = 0
        self.bring_succeeds = True
        self.on_bring = None

    def info(self, refresh=False):
        if refresh:
            self.refresh_calls += 1
        return {
            "exists": self._exists,
            "hwnd": self.remote_hwnd if self._exists else 0,
            "foreground": self._foreground,
            "iconic": self._iconic,
            "width": self.width,
            "height": self.height,
        }

    def do_update_window_size(self):
        self.info(refresh=True)

    @property
    def exists(self):
        return self._exists

    def is_foreground(self):
        return self._foreground

    def bring_to_front(self):
        self.bring_calls += 1
        if callable(self.on_bring):
            self.on_bring()
        if self.bring_succeeds:
            self._foreground = True
            self._iconic = False
        return self.bring_succeeds


class TestChildSessionConfig(unittest.TestCase):
    def test_app_config_enables_child_session(self):
        cs_cfg = app_config.get("child_session")
        assert cs_cfg is not None
        self.assertIsInstance(cs_cfg, dict)
        self.assertEqual(cs_cfg.get("resolution"), (1920, 1080))

        launch_args = app_config["windows"].get("launch_arguments")
        assert callable(launch_args)
        dm_normal = Mock()
        dm_normal.uses_child_session.return_value = False
        with patch.object(og, "device_manager", dm_normal):
            self.assertEqual(launch_args(), "-start=azurpromilia_launcher")

        dm_child = Mock()
        dm_child.uses_child_session.return_value = True
        with patch.object(og, "device_manager", dm_child):
            self.assertEqual(
                launch_args(),
                "-start=azurpromilia_launcher -popupwindow -screen-fullscreen 0 -screen-width 1920 -screen-height 1080",
            )

    def test_only_the_legacy_cloud_launcher_disables_child_sessions(self):
        import main as app_main

        with patch("pyappify.pyappify_version", "test"), patch.object(app_main, "WindowChoiceApp") as app:
            app_main.main()
            self.assertEqual(app.call_args.args[0]["child_session"], app_config["child_session"])
            app_main.main(cloud_profile="test-profile")
            self.assertNotIn("child_session", app.call_args.args[0])
            self.assertIn("child_session", app_config)


class TestGameChildSessionInteraction(unittest.TestCase):
    def setUp(self):
        self.saved_mapping = dict(key_mapping._bindings)
        key_mapping._bindings = {}
        self.addCleanup(self._restore_mapping)

    def _restore_mapping(self):
        key_mapping._bindings = dict(self.saved_mapping)

    def _make_interaction(self, *, ap_agent=True, fail_commands=(), foreground=True, exists=True):
        client = _FakeChildClient(ap_agent=ap_agent, fail_commands=fail_commands)
        window = _FakeChildWindow(exists=exists, foreground=foreground)
        capture = SimpleNamespace(client=client, hwnd_window=window)
        interaction = cs.GameChildSessionInteraction(capture, hwnd_window=window, client=client)
        return interaction, client, window

    def test_key_mapping_refcount_and_remap_while_held(self):
        key_mapping._bindings = {"w": "up", "s": "up"}
        interaction, client, _ = self._make_interaction()

        self.assertTrue(interaction.send_key_down("w"))
        self.assertTrue(interaction.send_key_down("w"))  # refcount -> 2, no duplicate IPC
        self.assertTrue(interaction.send_key_down("s"))  # shares physical key 'up'
        self.assertEqual(client.calls, [("key_down", {"key": "up"})])

        # Remapping while held must still release the original physical key once last holder releases.
        key_mapping._bindings = {"w": "i", "s": "up"}
        self.assertTrue(interaction.send_key_up("w"))  # refcount 2 -> 1
        self.assertEqual(len(client.calls), 1)
        self.assertTrue(interaction.send_key_up("w"))  # 's' still holds 'up'
        self.assertEqual(len(client.calls), 1)
        self.assertTrue(interaction.send_key_up("s"))  # last holder -> release 'up'
        self.assertEqual(client.calls[-1], ("key_up", {"key": "up"}))

    def test_modifier_normalization_and_activate_false_guard(self):
        interaction, client, window = self._make_interaction(foreground=False)
        self.assertFalse(interaction.send_key_down("shift", activate=False))
        self.assertEqual(client.calls, [])

        window._foreground = True
        self.assertTrue(interaction.send_key_down("shift", activate=False))
        self.assertEqual(client.calls[-1], ("key_down", {"key": "lshift"}))
        self.assertTrue(interaction.send_key_up("shift"))
        self.assertEqual(client.calls[-1], ("key_up", {"key": "lshift"}))

    def test_send_key_single_rpc_vs_long_hold(self):
        interaction, client, _ = self._make_interaction()
        self.assertTrue(interaction.send_key("m", down_time=0.05))
        self.assertEqual(client.calls, [("send_key", {"key": "m", "down_time": 0.05})])

        client.calls.clear()
        with patch.object(cs.time, "sleep") as mock_sleep:
            self.assertTrue(interaction.send_key("e", down_time=0.4))
        self.assertEqual(client.calls, [("key_down", {"key": "e"}), ("key_up", {"key": "e"})])
        mock_sleep.assert_called_once_with(0.4)

    def test_failure_returns_false_and_does_not_leak_held_state(self):
        interaction, _, _ = self._make_interaction(fail_commands={"key_down", "mouse_down", "click"})
        self.assertFalse(interaction.send_key_down("w"))
        self.assertEqual(interaction._pressed_keys, {})
        self.assertFalse(interaction.mouse_down(10, 20, key="left"))
        self.assertEqual(interaction._held_buttons, set())
        self.assertFalse(interaction.click(10, 20))

    def test_failed_key_up_is_recovered_before_the_same_key_is_pressed_again(self):
        interaction, client, _ = self._make_interaction(fail_commands={"key_up"})
        self.assertTrue(interaction.send_key_down("e"))
        self.assertFalse(interaction.send_key_up("e"))
        self.assertFalse(interaction.send_key_down("e"))
        self.assertEqual(interaction._pressed_keys["e"], ("e", 1))
        client.fail_commands.clear()
        self.assertTrue(interaction.send_key_down("e"))
        self.assertEqual(client.calls[-2:], [("key_up", {"key": "e"}), ("key_down", {"key": "e"})])
        self.assertTrue(interaction.send_key_up("e"))
        self.assertFalse(interaction._pressed_keys)

    def test_move_relative_and_smooth_drag_ap_agent_and_fallback(self):
        interaction, client, _ = self._make_interaction(ap_agent=True)
        self.assertTrue(interaction.move_relative(100, -40, steps=4, delay=0.01))
        self.assertEqual(
            client.calls[-1],
            ("move_relative", {"dx": 100, "dy": -40, "steps": 4, "delay": 0.01}),
        )
        self.assertTrue(interaction.smooth_drag((10, 20), (110, 70), duration=0.1))
        self.assertEqual(
            client.calls[-1],
            ("smooth_drag", {"from_x": 10, "from_y": 20, "to_x": 110, "to_y": 70, "duration": 0.1}),
        )

        # Stock agent fallback splits move_relative and smooth_drag locally.
        stock_interaction, stock_client, _ = self._make_interaction(ap_agent=False)
        with patch.object(cs.time, "sleep"):
            self.assertTrue(stock_interaction.move_relative(10, -5, steps=3, delay=0.005))
        rel_calls = [args for cmd, args in stock_client.calls if cmd == "move_relative"]
        self.assertEqual(len(rel_calls), 3)
        self.assertEqual(sum(c["dx"] for c in rel_calls), 10)
        self.assertEqual(sum(c["dy"] for c in rel_calls), -5)

        stock_client.calls.clear()
        with patch.object(cs.time, "sleep"):
            self.assertTrue(stock_interaction.smooth_drag((0, 0), (20, 10), duration=0.02))
        move_calls = [args for cmd, args in stock_client.calls if cmd == "move"]
        self.assertGreaterEqual(len(move_calls), 3)
        self.assertEqual(move_calls[0], {"x": 0, "y": 0})
        self.assertEqual(move_calls[-1], {"x": 20, "y": 10})

    def test_on_run_and_on_destroy_cleanup(self):
        interaction, client, window = self._make_interaction(foreground=False)
        interaction.on_run()
        self.assertEqual(window.bring_calls, 1)

        interaction.send_key_down("w")
        interaction.mouse_down(100, 100, key="left")
        client.try_calls.clear()
        interaction.on_destroy()
        self.assertIn(("key_up", {"key": "w"}), client.try_calls)
        self.assertIn(("mouse_up", {"key": "left"}), client.try_calls)
        self.assertEqual(interaction._pressed_keys, {})
        self.assertEqual(interaction._held_buttons, set())


class TestChildSessionAgentEnhancements(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

        self.stack.enter_context(patch.object(host, "agent_script", host.agent_script))
        self.stack.enter_context(patch.object(agent_input.Input, "_key", agent_input.Input._key))
        self.stack.enter_context(patch.object(agent_input.Input, "_front", agent_input.Input._front))
        self.stack.enter_context(patch.object(agent_input.Input, "bring_to_front", agent_input.Input.bring_to_front))
        self.stack.enter_context(patch.object(agent_input.Input, "move_relative", agent_input.Input.move_relative))
        if hasattr(agent_input.Input, "smooth_drag"):
            self.stack.enter_context(patch.object(agent_input.Input, "smooth_drag", agent_input.Input.smooth_drag))
        else:
            self.stack.callback(
                lambda: delattr(agent_input.Input, "smooth_drag") if hasattr(agent_input.Input, "smooth_drag") else None
            )
        self.stack.enter_context(patch.object(agent_server.Agent, "frame", agent_server.Agent.frame))
        self.stack.enter_context(patch.object(agent_server.Agent, "window_info", agent_server.Agent.window_info))
        self.stack.enter_context(patch.object(agent_server.Agent, "handle", agent_server.Agent.handle))
        self.stack.enter_context(patch.object(agent_server.Agent, "restart", agent_server.Agent.restart))
        self.stack.enter_context(patch.object(agent_server.Agent, "serve", agent_server.Agent.serve))
        self.stack.enter_context(patch.object(agent_server, "_relaunch_elevated", agent_server._relaunch_elevated))

        child_session_agent.install_agent_enhancements()

    def test_unknown_target_session_is_incomplete_only_for_live_candidates(self):
        agent = cast(Any, object.__new__(agent_server.Agent))
        agent.session = 6
        agent.window = Mock(exe_names=["msedge.exe"])
        for name, running, complete in (
            ("msedge.exe", True, False),
            ("msedge.exe", False, True),
            ("system", True, True),
        ):
            proc = Mock(info={"pid": 123, "name": name})
            proc.is_running.return_value = running
            with (
                patch("psutil.process_iter", return_value=[proc]),
                patch.object(win_api, "process_session_id", return_value=None),
            ):
                reply, _ = agent.handle("process_list", {})
                self.assertEqual(reply["complete"], complete)

    def test_move_relative_uses_send_input_with_steps(self):
        inp = cast(Any, object.__new__(agent_input.Input))
        inp._front = Mock()
        inp.mouse = Mock()
        deltas = []
        with (
            patch.object(
                child_session_agent, "_send_relative_mouse_input", side_effect=lambda dx, dy: deltas.append((dx, dy))
            ),
            patch.object(child_session_agent.time, "sleep") as mock_sleep,
        ):
            inp.move_relative(123, 100, -35, steps=4, delay=0.005)
        inp._front.assert_called_once_with(123)
        inp.mouse.move.assert_not_called()
        self.assertEqual(sum(dx for dx, _ in deltas), 100)
        self.assertEqual(sum(dy for _, dy in deltas), -35)
        self.assertEqual(mock_sleep.call_count, 4)

    def test_smooth_drag_interpolates_client_to_screen(self):
        inp = cast(Any, object.__new__(agent_input.Input))
        inp._front = Mock()
        inp._screen = lambda hwnd, x, y: (x + 10, y + 20)
        positions = []

        class _Mouse:
            @property
            def position(self):
                return positions[-1]

            @position.setter
            def position(self, value):
                positions.append(value)

        inp.mouse = _Mouse()
        with patch.object(child_session_agent.time, "sleep"):
            inp.smooth_drag(123, 0, 0, 50, 25, duration=0.05)
        self.assertEqual(positions[0], (10, 20))
        self.assertEqual(positions[-1], (60, 45))
        self.assertGreater(len(positions), 5)

    def test_enhanced_key_supports_numpad_vk(self):
        inp = cast(Any, object.__new__(agent_input.Input))
        from pynput import keyboard

        inp._keyboard_module = keyboard
        resolved = inp._key("num0")
        self.assertEqual(getattr(resolved, "vk", None), 0x60)
        self.assertEqual(inp._key("w"), "w")

    def test_agent_handle_enhancements(self):
        agent = cast(Any, object.__new__(agent_server.Agent))
        agent.session = 3
        agent.elevated = True
        agent.project_dir = "E:/repo"
        agent.exit_event = threading.Event()
        agent.log = Mock()
        agent.window = SimpleNamespace(hwnd=555, exe_names=["azurpromiliajp.exe"], _hwnd=555)
        agent._capture = SimpleNamespace(frame_timestamp=1234.567)
        agent.frame = lambda: np.zeros((4, 6, 3), dtype=np.uint8)
        agent.input = Mock()
        agent.input._is_game = lambda fg, hwnd: fg in (hwnd, 777)

        reply, payload = agent.handle("ping", {})
        self.assertTrue(reply["ok"])
        self.assertTrue(reply["ap_agent"])
        self.assertIsNone(payload)

        frame_reply, frame_payload = agent.handle("frame", {})
        self.assertEqual(frame_reply["ts"], 1234.567)
        self.assertEqual(len(frame_payload), 4 * 6 * 3)

        rel_reply, _ = agent.handle("move_relative", {"dx": 30, "dy": -10, "steps": 3, "delay": 0.002})
        self.assertTrue(rel_reply["ok"])
        agent.input.move_relative.assert_called_once_with(555, 30, -10, steps=3, delay=0.002)

        drag_reply, _ = agent.handle("smooth_drag", {"from_x": 1, "from_y": 2, "to_x": 9, "to_y": 8, "duration": 0.1})
        self.assertTrue(drag_reply["ok"])
        agent.input.smooth_drag.assert_called_once_with(555, 1, 2, 9, 8, 0.1)

        # kill_game only kills matching processes inside agent.session.
        proc_same_session = Mock(info={"pid": 100, "name": "AzurPromiliaJP.exe"})
        proc_host_session = Mock(info={"pid": 200, "name": "AzurPromiliaJP.exe"})
        with (
            patch("win32process.GetWindowThreadProcessId", return_value=(1, 100)),
            patch("psutil.process_iter", return_value=[proc_same_session, proc_host_session]),
            patch.object(win_api, "process_session_id", side_effect=lambda pid: 3 if pid == 100 else 1),
        ):
            kill_reply, _ = agent.handle("kill_game", {})
        self.assertEqual(kill_reply, {"ok": True, "killed": 1})
        proc_same_session.kill.assert_called_once()
        proc_host_session.kill.assert_not_called()
        self.assertEqual(agent.window._hwnd, 0)

    def test_window_info_adds_iconic_pid_foreground_and_full_path(self):
        agent = cast(Any, object.__new__(agent_server.Agent))
        agent.session = 3
        agent.elevated = True
        agent.window = SimpleNamespace(hwnd=555, client_size=lambda: (1920, 1080))
        agent.input = SimpleNamespace(_is_game=lambda fg, hwnd: fg in (hwnd, 888))

        fake_proc = Mock()
        fake_proc.exe.return_value = r"D:\Games\AzurPromiliaJP.exe"
        with (
            patch("win32gui.GetWindowText", return_value="Azur Promilia"),
            patch("win32gui.GetClassName", return_value="UnityWndClass"),
            patch("win32gui.GetForegroundWindow", return_value=888),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32process.GetWindowThreadProcessId", return_value=(1, 4242)),
            patch("psutil.Process", return_value=fake_proc),
        ):
            info = agent.window_info()
        self.assertTrue(info["foreground"])
        self.assertFalse(info["iconic"])
        self.assertEqual(info["full_path"], r"D:\Games\AzurPromiliaJP.exe")

    def test_wgc_capture_worker_pins_lifecycle_to_single_thread_and_recovers(self):
        thread_ids: list[int] = []
        created = 0
        closed = 0
        fail_first = True

        class _FakeWgc:
            def __init__(self, win):
                nonlocal created
                created += 1
                thread_ids.append(threading.get_ident())
                self.frame_timestamp = None

            def do_get_frame_wait(self, timeout):
                nonlocal fail_first
                thread_ids.append(threading.get_ident())
                if fail_first:
                    fail_first = False
                    raise OSError("transient resize reset")
                self.frame_timestamp = 321.5
                return np.full((16, 24, 3), 5, dtype=np.uint8)

            def close(self):
                nonlocal closed
                closed += 1
                thread_ids.append(threading.get_ident())

        win = SimpleNamespace(hwnd=777)
        worker = child_session_agent._WgcCaptureWorker(win, capture_factory=_FakeWgc)
        results = []

        def call_from_client():
            results.append(worker.capture_frame())

        t1 = threading.Thread(target=call_from_client)
        t2 = threading.Thread(target=call_from_client)
        t1.start()
        t1.join(timeout=5)
        t2.start()
        t2.join(timeout=5)
        worker.close()

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][1], 321.5)
        self.assertEqual(results[1][1], 321.5)
        self.assertEqual(created, 2)  # initial + recovery rebuild
        self.assertEqual(closed, 2)  # recovery close + final close
        # Every create, capture, and close executed on the exact same dedicated worker thread.
        self.assertEqual(len(set(thread_ids)), 1)
        self.assertNotEqual(thread_ids[0], threading.get_ident())

    def test_fit_window_on_screen_enforces_exact_borderless_fullscreen(self):
        import win32con

        # 1. Unity -popupwindow clamped to 1920x1050 at (0, 15) on a 1920x1080 desktop ->
        # resize to exact (0, 0, 1920, 1080) without touching window style.
        with (
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowRect", return_value=(0, 15, 1920, 1065)),
            patch("win32gui.GetClientRect", return_value=(0, 0, 1920, 1050)),
            patch("win32gui.GetWindowLong", return_value=win32con.WS_POPUP | win32con.WS_VISIBLE),
            patch("ctypes.windll.user32.GetSystemMetrics", side_effect=lambda idx: 1920 if idx == 0 else 1080),
            patch("win32gui.SetWindowLong") as mock_set_long,
            patch("win32gui.SetWindowPos") as mock_set_pos,
        ):
            self.assertTrue(child_session_agent._fit_window_on_screen(555))
        mock_set_long.assert_not_called()
        mock_set_pos.assert_called_once_with(
            555,
            0,
            0,
            0,
            1920,
            1080,
            win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE,
        )

        # 2. Decorated windowed mode -> strip chrome to WS_POPUP and expand to exact 1920x1080.
        decorated_style = win32con.WS_OVERLAPPEDWINDOW | win32con.WS_VISIBLE
        with (
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowRect", return_value=(319, 160, 2239, 1240)),
            patch("win32gui.GetClientRect", return_value=(0, 0, 1904, 1041)),
            patch("win32gui.GetWindowLong", return_value=decorated_style),
            patch("ctypes.windll.user32.GetSystemMetrics", side_effect=lambda idx: 1920 if idx == 0 else 1080),
            patch("win32gui.SetWindowLong") as mock_set_long,
            patch("win32gui.SetWindowPos") as mock_set_pos,
        ):
            self.assertTrue(child_session_agent._fit_window_on_screen(555))
        mock_set_long.assert_called_once()
        new_style = mock_set_long.call_args[0][2]
        self.assertTrue(new_style & win32con.WS_POPUP)
        self.assertFalse(new_style & (win32con.WS_CAPTION | win32con.WS_THICKFRAME))
        mock_set_pos.assert_called_once_with(
            555,
            0,
            0,
            0,
            1920,
            1080,
            win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE | win32con.SWP_FRAMECHANGED,
        )

        # 3. Already exact borderless fullscreen -> no-op.
        with (
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowRect", return_value=(0, 0, 1920, 1080)),
            patch("win32gui.GetClientRect", return_value=(0, 0, 1920, 1080)),
            patch("win32gui.GetWindowLong", return_value=win32con.WS_POPUP | win32con.WS_VISIBLE),
            patch("ctypes.windll.user32.GetSystemMetrics", side_effect=lambda idx: 1920 if idx == 0 else 1080),
            patch("win32gui.SetWindowLong") as mock_set_long,
            patch("win32gui.SetWindowPos") as mock_set_pos,
        ):
            self.assertFalse(child_session_agent._fit_window_on_screen(555))
        mock_set_long.assert_not_called()
        mock_set_pos.assert_not_called()

    def test_launch_dedup_and_foreground_keepalive(self):
        agent = cast(Any, object.__new__(agent_server.Agent))
        agent.session = 4
        agent.elevated = True
        agent.log = Mock()
        agent.window = SimpleNamespace(hwnd=555, exe_names=["azurpromiliajp.exe"])
        agent.input = Mock()
        agent.input._is_game = lambda fg, hwnd: fg == hwnd
        agent.input.bring_to_front.return_value = True

        # launch is skipped if game exe is already running in this session.
        with (
            patch.object(child_session_agent, "_has_running_game_process", return_value=True),
            patch("os.startfile") as mock_startfile,
        ):
            reply, _ = agent.handle("launch", {"path": r"D:\Game\AzurPromiliaJP.exe", "args": "-popupwindow"})
        self.assertEqual(reply, {"ok": True, "already_running": True})
        mock_startfile.assert_not_called()

        # When game is already foreground and not iconic, keepalive does NOT call bring_to_front.
        with (
            patch.object(child_session_agent, "_fit_window_on_screen", return_value=False),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetForegroundWindow", return_value=555),
        ):
            self.assertFalse(child_session_agent._keep_game_foreground_once(agent))
        agent.input.bring_to_front.assert_not_called()

        # When Shell_TrayWnd steals foreground, keepalive raises game and re-snaps it on screen.
        with (
            patch.object(child_session_agent, "_fit_window_on_screen", return_value=True) as mock_fit,
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetForegroundWindow", return_value=999),
        ):
            self.assertTrue(child_session_agent._keep_game_foreground_once(agent))
        agent.input.bring_to_front.assert_called_once_with(555)
        self.assertEqual(mock_fit.call_count, 2)


class TestChildSessionHostPatch(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

        from ok.ui.qt.child_session.child_session_tab import ChildSessionTab

        self.stack.enter_context(patch.object(child_session_patch, "recover_stale_logon_guard", return_value=False))
        self.stack.enter_context(patch.object(host, "agent_script", host.agent_script))
        self.stack.enter_context(patch.object(host, "StartupAppsLogonGuard", host.StartupAppsLogonGuard))
        self.stack.enter_context(
            patch.object(ChildSessionTab, "_on_login_complete", ChildSessionTab._on_login_complete)
        )
        self.stack.enter_context(patch.object(ChildSessionTab, "_apply_status", ChildSessionTab._apply_status))
        self.stack.enter_context(patch.object(ChildSessionTab, "_on_disconnected", ChildSessionTab._on_disconnected))
        self.stack.enter_context(patch.object(ChildSessionTab, "stop_session", ChildSessionTab.stop_session))
        self.stack.enter_context(patch.object(AgentClient, "frame", AgentClient.frame))
        self.stack.enter_context(
            patch.object(ChildSessionCaptureMethod, "do_get_frame", ChildSessionCaptureMethod.do_get_frame)
        )
        self.stack.enter_context(
            patch.object(ChildSessionCaptureMethod, "get_frame", ChildSessionCaptureMethod.get_frame)
        )
        if hasattr(ChildSessionCaptureMethod, "frame_timestamp"):
            self.stack.enter_context(
                patch.object(ChildSessionCaptureMethod, "frame_timestamp", ChildSessionCaptureMethod.frame_timestamp)
            )
        else:
            self.stack.callback(
                lambda: (
                    delattr(ChildSessionCaptureMethod, "frame_timestamp")
                    if hasattr(ChildSessionCaptureMethod, "frame_timestamp")
                    else None
                )
            )
        self.stack.enter_context(patch.object(ChildSessionWindow, "bring_to_front", ChildSessionWindow.bring_to_front))
        self.stack.enter_context(
            patch.object(
                device_manager_module, "ChildSessionInteraction", device_manager_module.ChildSessionInteraction
            )
        )
        self.stack.enter_context(
            patch.object(
                device_manager_module.DeviceManager, "stop_hwnd", device_manager_module.DeviceManager.stop_hwnd
            )
        )
        self.stack.enter_context(
            patch.object(
                device_manager_module.DeviceManager,
                "_report_child_session_window",
                device_manager_module.DeviceManager._report_child_session_window,
            )
        )
        self.stack.enter_context(patch.object(child_session_patch, "_PATCH_INSTALLED", False))

    def test_patch_wires_agent_script_timestamps_migration_stop_and_full_path(self):
        client = _FakeChildClient()
        window = ChildSessionWindow(client, threading.Event())
        capture = ChildSessionCaptureMethod(client, window, threading.Event())
        existing_interaction = ChildSessionInteraction(capture, hwnd_window=window, client=client)

        dm = cast(Any, object.__new__(device_manager_module.DeviceManager))
        dm.win_interaction_class = ChildSessionInteraction
        dm.interaction = existing_interaction
        dm.capture_method = capture
        dm.hwnd_window = window
        dm.config = {"pc_full_path": ""}
        dm._active_capture = lambda: device_manager_module.CHILD_SESSION
        dm.child_session_client = lambda: client

        self.stack.enter_context(patch.object(og, "device_manager", dm))
        child_session_patch.install_child_session_patch()

        # 1. Host agent_script & StartupAppsLogonGuard point to our project implementations.
        from ok.ui.qt.child_session.child_session_tab import ChildSessionTab

        self.assertEqual(host.agent_script(), child_session_patch.child_session_agent_script())
        self.assertTrue(host.agent_script().endswith("child_session_agent.py"))
        self.assertIs(host.StartupAppsLogonGuard, cs.ChildSessionLogonGuard)

        guard_mock = Mock()
        fake_tab = cast(
            Any,
            SimpleNamespace(
                _startup_guard=guard_mock,
                _logged_in=False,
                _start_agent_launcher=Mock(),
                refresh=Mock(),
            ),
        )
        ChildSessionTab._on_login_complete(fake_tab)
        guard_mock.on_login_complete.assert_called_once_with()
        self.assertTrue(fake_tab._logged_in)

        # 2. Existing DeviceManager migrated to GameChildSessionInteraction.
        self.assertIs(device_manager_module.ChildSessionInteraction, cs.GameChildSessionInteraction)
        self.assertIs(dm.win_interaction_class, cs.GameChildSessionInteraction)
        self.assertIsInstance(dm.interaction, cs.GameChildSessionInteraction)

        # 3. Frame timestamp propagates from AgentClient.frame to ChildSessionCaptureMethod.
        window._info = {"exists": True, "hwnd": 111, "width": 30, "height": 20}
        window._info_time = 10**9
        real_client = AgentClient("E:/repo")
        frame_bytes = np.zeros((20, 30, 3), dtype=np.uint8).tobytes()
        real_client.request = lambda cmd, **kw: ({"ok": True, "w": 30, "h": 20, "ts": 99.125}, frame_bytes)
        capture_with_real = cast(Any, ChildSessionCaptureMethod(real_client, window, threading.Event()))
        frame = capture_with_real.get_frame()
        self.assertEqual(frame.shape, (20, 30, 3))
        self.assertEqual(capture_with_real.frame_timestamp, 99.125)

        real_client.request = lambda cmd, **kw: ({"ok": False, "w": 0, "h": 0}, b"")
        self.assertIsNone(capture_with_real.get_frame())
        self.assertIsNone(capture_with_real.frame_timestamp)

        # 4. bring_to_front invalidates window_info cache.
        window._info_time = 999999.0
        self.assertTrue(window.bring_to_front())
        self.assertEqual(window._info_time, 0)

        # 5. stop_hwnd invokes kill_game in child session.
        client.try_calls.clear()
        dm.stop_hwnd()
        self.assertEqual(client.try_calls, [("kill_game", {})])

        runtime = Mock()
        client.try_calls.clear()
        with patch.object(type(dm), "_cloud_child_runtime", runtime, create=True):
            dm.stop_hwnd()
            runtime.stop.assert_called_once_with()
            self.assertEqual(client.try_calls, [])

        # 6. _report_child_session_window syncs full_path.
        window._info = {
            "exists": True,
            "hwnd": 111,
            "width": 1920,
            "height": 1080,
            "full_path": r"D:\Game\AzurPromiliaJP.exe",
        }
        window._info_time = 10**9
        pc_device = {"connected": False}
        dm._report_child_session_window(pc_device)
        self.assertTrue(pc_device["connected"])
        self.assertEqual(pc_device["full_path"], r"D:\Game\AzurPromiliaJP.exe")
        self.assertEqual(window.exe_full_path, r"D:\Game\AzurPromiliaJP.exe")
        self.assertEqual(dm.config["pc_full_path"], r"D:\Game\AzurPromiliaJP.exe")

    def test_child_session_tab_auto_launches_game_once_when_agent_ready(self):
        from ok.ui.qt.child_session.child_session_tab import ChildSessionTab

        self.stack.enter_context(patch.object(og, "device_manager", None))
        self.stack.enter_context(patch.object(og, "start_controller", SimpleNamespace(starting=False), create=True))
        self.stack.enter_context(patch.object(og, "global_config", Mock(get_config=lambda *a: {}), create=True))

        # Patch original _apply_status before install so we don't need Qt widgets.
        def fake_orig_apply_status(tab, status):
            info = status.get("agent")
            tab._agent_ready = bool(info and info.get("elevated"))

        self.stack.enter_context(patch.object(ChildSessionTab, "_apply_status", fake_orig_apply_status))
        child_session_patch.install_child_session_patch()

        client = _FakeChildClient()
        launched = threading.Event()
        orig_call = client.call

        def spy_call(cmd, **kwargs):
            res = orig_call(cmd, **kwargs)
            if cmd == "launch":
                launched.set()
            return res

        client.call = spy_call

        with tempfile.TemporaryDirectory() as tmpdir:
            exe = os.path.join(tmpdir, "AzurPromiliaJP.exe")
            with open(exe, "wb") as f:
                f.write(b"")
            dm = SimpleNamespace(
                get_preferred_device=lambda: {"device": "windows", "connected": False},
                get_exe_path=lambda d: exe,
                config={"pc_full_path": exe},
                child_session_client=lambda: client,
            )
            tab = cast(
                Any,
                SimpleNamespace(
                    _disposed=False,
                    _agent_ready=False,
                    view=SimpleNamespace(is_connected=True),
                    device_manager=dm,
                    app_config={"child_session": {"resolution": (1920, 1080)}},
                    windows_config={"exe": ["AzurPromiliaJP.exe"], "hwnd_class": "UnityWndClass"},
                ),
            )
            status = {"session": 6, "agent": {"elevated": True, "exists": False}}
            ChildSessionTab._apply_status(tab, status)
            self.assertTrue(launched.wait(timeout=3.0))
            launch_calls = [(cmd, kw) for cmd, kw in client.calls if cmd == "launch"]
            self.assertEqual(len(launch_calls), 1)
            self.assertEqual(launch_calls[0][1]["path"], exe)
            self.assertIn(
                "-popupwindow -screen-fullscreen 0 -screen-width 1920 -screen-height 1080", launch_calls[0][1]["args"]
            )

            # Subsequent status ticks in the same session do not launch again.
            ChildSessionTab._apply_status(tab, status)
            time.sleep(0.05)
            self.assertEqual(len([c for c, _ in client.calls if c == "launch"]), 1)


class TestChildSessionCoreAndTasks(unittest.TestCase):
    def _make_runtime_task(self, *, foreground=True, exists=True, ap_agent=True):
        client = _FakeChildClient(ap_agent=ap_agent)
        window = _FakeChildWindow(exists=exists, foreground=foreground)
        capture = SimpleNamespace(
            client=client, hwnd_window=window, get_frame=lambda busy_wait=0: np.zeros((1080, 1920, 3), dtype=np.uint8)
        )
        interaction = cs.GameChildSessionInteraction(capture, hwnd_window=window, client=client)
        dm = SimpleNamespace(
            hwnd_window=window,
            capture_method=capture,
            interaction=interaction,
            config={},
            get_preferred_device=lambda: {"device": "windows", "connected": True},
        )
        executor = SimpleNamespace(
            device_manager=dm,
            interaction=interaction,
            method=capture,
            paused=False,
            exclusive_owner=None,
            exit_event=threading.Event(),
            current_job=None,
            nullable_frame=lambda: np.zeros((1080, 1920, 3), dtype=np.uint8),
            reset_scene=lambda: None,
            check_frame_and_resolution=lambda *a, **k: (True, (1920, 1080)),
        )

        class _DummyTask(BaseGameTask):
            def __init__(self):
                self._executor = executor
                self._enabled = True
                self._paused = False
                self._control = None
                self.config = {}
                self.logger = Mock()

            @property
            def hwnd(self):
                return window

            @property
            def width(self):
                return 1920

            @property
            def height(self):
                return 1080

            def sleep(self, timeout):
                return True

            def log_info(self, *a, **k):
                pass

            def log_warning(self, *a, **k):
                pass

            def log_debug(self, *a, **k):
                pass

            def log_error(self, *a, **k):
                pass

        return _DummyTask(), interaction, client, window, dm

    def test_manual_capture_uses_child_session_only(self):
        frame = np.full((1080, 1920, 3), 7, dtype=np.uint8)
        window = _FakeChildWindow(remote_hwnd=321, exists=True, foreground=False, iconic=True)
        method = SimpleNamespace(hwnd_window=window, get_frame=lambda busy_wait=0: frame)
        device = SimpleNamespace(hwnd_window=window, capture_method=method, config={})

        with patch.object(game_window.win32gui, "GetForegroundWindow", side_effect=AssertionError("host win32 called")):
            captured = game_window.capture_manual_frame(device)
        self.assertIs(captured, frame)
        self.assertEqual(window.bring_calls, 1)

        # Losing focus during capture cancels and raises ManualCaptureError.
        def drop_focus(busy_wait=0):
            window._foreground = False
            return frame

        device.capture_method = SimpleNamespace(hwnd_window=window, get_frame=drop_focus)
        with self.assertRaises(game_window.ManualCaptureError):
            game_window.capture_manual_frame(device)

    def test_base_task_and_runtime_mixin_in_child_session(self):
        task, _interaction, client, window, _ = self._make_runtime_task(foreground=True)

        with patch("src.core.base_game_task.find_game_hwnd", side_effect=AssertionError("must not search host")):
            self.assertEqual(task.get_game_hwnd(), 0)

        self.assertTrue(task.can_input_in_foreground(9001))
        self.assertFalse(task.can_input_in_foreground(1234))

        with patch.object(runtime_mixin, "send_mouse_delta", side_effect=AssertionError("host mouse called")):
            self.assertTrue(task.active_and_send_mouse_delta(0, 0, activate=True, only_activate=True))
            self.assertTrue(task.active_and_send_mouse_delta(40, -15, activate=False, steps=2, delay=0.001))
            self.assertEqual(
                client.calls[-1],
                ("move_relative", {"dx": 40, "dy": -15, "steps": 2, "delay": 0.001}),
            )

        with patch.object(runtime_mixin, "smooth_drag", side_effect=AssertionError("host drag called")):
            task.smooth_drag((0.1, 0.2), (0.3, 0.4), duration=0.1)
            self.assertEqual(
                client.calls[-1],
                ("smooth_drag", {"from_x": 192, "from_y": 216, "to_x": 576, "to_y": 432, "duration": 0.1}),
            )

        with patch("src.interaction.mouse.run_at_window_pos", side_effect=AssertionError("host click_at called")):
            task.click_at(960, 540)
            self.assertEqual(
                client.calls[-1],
                ("click", {"x": 960, "y": 540, "key": "left", "down_time": 0.02}),
            )

        with patch.object(runtime_mixin, "move_to_target_once_impl", side_effect=AssertionError("host move called")):
            target_box = SimpleNamespace(x=1060, y=540, width=20, height=20)
            step = task.move_to_target_once(target_box)
            self.assertIsNotNone(step)
            self.assertEqual(client.calls[-1][0], "move_relative")

        window._foreground = False
        before_bring = window.bring_calls
        task.restore_game_window()
        self.assertEqual(window.bring_calls, before_bring + 1)

        # Scroll bypasses host run_at_window_pos.
        with patch.object(
            framework_override_mixin, "run_at_window_pos", side_effect=AssertionError("host scroll called")
        ):
            task.scroll(0.5, 0.5, -3)
        self.assertEqual(client.calls[-1], ("scroll", {"x": 960, "y": 540, "amount": -3}))

        # Map pan routes through child-session interaction.
        client.calls.clear()
        with (
            patch.object(map_mixin, "click_down", side_effect=AssertionError("host click_down called")),
            patch.object(map_mixin, "smooth_drag", side_effect=AssertionError("host smooth_drag called")),
        ):
            task._pan_map(1920, 1080, 200, 100)
        pan_cmds = [cmd for cmd, _ in client.calls]
        self.assertEqual(pan_cmds, ["move", "mouse_down", "smooth_drag", "mouse_up"])

    def test_combat_flash_route_editor_and_minigame_adaptations(self):
        task, interaction, _, window, _ = self._make_runtime_task(foreground=True)

        # Combat shares GameChildSessionInteraction.input_lock.
        combat = Combat(task)
        self.assertIs(combat.input_lock, interaction.input_lock)

        # CombatFlashDefense checks child-session foreground without host Win32 calls.
        flash = CombatFlashDefense(combat, FlashDefenseSettings(enabled=True))
        with patch("src.combat.flash_defense.win32gui.GetForegroundWindow", side_effect=AssertionError("host fg")):
            self.assertTrue(flash._is_game_foreground())
            window._foreground = False
            self.assertFalse(flash._is_game_foreground())
        window._foreground = True

        # RouteNavigationMixin._can_drive and _recording_frame work without host foreground.
        class _RouteTask(route_navigation.RouteNavigationMixin):
            def __init__(self):
                self._executor = task.executor
                self._control = None
                self.inspected = 0

            @property
            def executor(self):
                return self._executor

            @property
            def hwnd(self):
                return window

            def _inspect_frame(self, frame):
                self.inspected += 1

        route_task = _RouteTask()
        with patch.object(route_navigation.win32gui, "GetForegroundWindow", side_effect=AssertionError("host fg")):
            self.assertTrue(route_task._can_drive())
            rec_frame = route_task._recording_frame()
            self.assertIsNotNone(rec_frame)
            self.assertEqual(route_task.inspected, 1)

        # AutoMinigameTask passes remote child-session window id to gameplay methods.
        minigame = cast(Any, object.__new__(AutoMinigameTask))
        minigame._executor = task.executor
        minigame._enabled = True
        minigame._paused = False
        minigame._destroyed = False
        minigame._active_game = None
        minigame._last_game = None
        minigame._stalled_frame = None
        minigame.config = {"祖赞卡之梯": True, "音游": False, "宝箱开锁": False}
        minigame._jenga_detector = SimpleNamespace(is_active=lambda f: True)
        seen_hwnds = []
        minigame._place_totems = lambda hwnd: seen_hwnds.append(hwnd)
        minigame.run()
        self.assertEqual(seen_hwnds, [9001])


class TestChildSessionStartupPatches(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

        ctrl_cls = start_controller.StartController
        exec_cls = TaskExecutor
        self.stack.enter_context(patch.object(ctrl_cls, "start_device", ctrl_cls.start_device))
        self.stack.enter_context(patch.object(ctrl_cls, "_wait_until_device_ready", ctrl_cls._wait_until_device_ready))
        self.stack.enter_context(patch.object(ctrl_cls, "check_device_error", ctrl_cls.check_device_error))
        self.stack.enter_context(patch.object(ctrl_cls, "check_resolution", ctrl_cls.check_resolution))
        self.stack.enter_context(patch.object(ctrl_cls, "_do_start", ctrl_cls._do_start))
        self.stack.enter_context(patch.object(exec_cls, "_prepare_task_for_run", exec_cls._prepare_task_for_run))
        self.stack.enter_context(patch.object(exec_cls, "start", exec_cls.start))
        self.stack.enter_context(patch.object(exec_cls, "next_task", exec_cls.next_task))
        for attr in (
            "_wait_until_login_page",
            "LOGIN_PAGE_POLL_INTERVAL",
            "LOGIN_PAGE_REFRESH_INTERVAL",
            "LOGIN_PAGE_ERROR_LOG_INTERVAL",
            "LOGIN_PAGE_CAPTURE_BUSY_WAIT",
        ):
            if hasattr(ctrl_cls, attr):
                self.stack.enter_context(patch.object(ctrl_cls, attr, getattr(ctrl_cls, attr)))
            else:
                self.stack.callback(lambda name=attr: delattr(ctrl_cls, name) if hasattr(ctrl_cls, name) else None)

        self.stack.enter_context(patch.object(start_login_page_patch, "_PATCH_INSTALLED", False))
        self.stack.enter_context(patch.object(task_login_patch, "_PATCH_INSTALLED", False))
        start_login_page_patch.install_start_login_page_patch()
        task_login_patch.install_task_login_patch()

    def _run_child_session_start(self, *, already_running: bool):
        window = _FakeChildWindow(exists=already_running, foreground=True)
        client = _FakeChildClient()
        wait_login_calls = []

        def fake_call(cmd, **kwargs):
            client.calls.append((cmd, dict(kwargs)))
            if cmd == "launch":
                window._exists = True
            return {"ok": True}

        client.call = fake_call
        capture = SimpleNamespace(
            hwnd_window=window, connected=lambda: window.exists, get_frame=lambda busy_wait=0: None
        )
        dm = Mock()
        dm.uses_child_session.return_value = True
        dm.child_session_client.return_value = client
        dm.get_preferred_device.return_value = {"device": "windows", "connected": False, "nick": "game"}
        dm.get_exe_path.return_value = r"D:\Game\AzurPromiliaJP.exe"
        dm.hwnd_window = window
        dm.capture_method = capture

        self.stack.enter_context(patch.object(og, "device_manager", dm))
        self.stack.enter_context(patch.object(og, "global_config", Mock(get_config=lambda *a: {}), create=True))
        self.stack.enter_context(patch.object(start_controller, "Handler"))
        self.stack.enter_context(patch.object(start_controller, "communicate", Mock()))

        controller = start_controller.StartController({"start_timeout": 10}, threading.Event())
        self.stack.enter_context(patch.object(controller, "_wait_until_started_window_stable", return_value=True))
        self.stack.enter_context(patch.object(controller, "check_device_error", return_value=None))
        self.stack.enter_context(
            patch.object(
                controller, "_wait_until_login_page", side_effect=lambda *a, **kw: (wait_login_calls.append(1), True)[1]
            )
        )

        dm.do_refresh.reset_mock()
        with patch.object(controller, "check_device_error", return_value=None):
            task_login_patch._start_state.in_do_start = True
            task_login_patch._start_state.launched = False
            try:
                ok = controller.start_device(initial_refresh_done=True)
                launched = task_login_patch._start_state.launched
            finally:
                task_login_patch._start_state.in_do_start = False
                task_login_patch._start_state.launched = False
        return ok, launched, wait_login_calls, dm.do_refresh.call_count, client.calls

    def test_child_session_fresh_launch_waits_for_login_and_marks_launched(self):
        ok, launched, wait_login_calls, refresh_count, calls = self._run_child_session_start(already_running=False)
        self.assertTrue(ok)
        self.assertTrue(launched)
        self.assertEqual(len(wait_login_calls), 1)
        # do_refresh called once before checking window.exists AND once when refresh_first=True after launch.
        self.assertEqual(refresh_count, 2)
        self.assertIn("launch", [cmd for cmd, _ in calls])

    def test_child_session_already_running_skips_login_gate_and_marks_not_launched(self):
        ok, launched, wait_login_calls, refresh_count, calls = self._run_child_session_start(already_running=True)
        self.assertTrue(ok)
        self.assertFalse(launched)
        self.assertEqual(wait_login_calls, [])
        self.assertEqual(refresh_count, 1)
        self.assertNotIn("launch", [cmd for cmd, _ in calls])

    def test_startup_capture_only_focuses_child_session_when_iconic(self):
        window = _FakeChildWindow(exists=True, foreground=True, iconic=False)
        method = SimpleNamespace(hwnd_window=window)
        device = SimpleNamespace(hwnd_window=window, capture_method=method)

        with (
            patch.object(start_login_page_patch, "capture_window") as mock_fg,
            start_login_page_patch._startup_capture(device) as yielded,
        ):
            self.assertIs(yielded, method)
        mock_fg.assert_not_called()

        window._iconic = True
        with patch.object(start_login_page_patch, "capture_window") as mock_fg:
            start_login_page_patch._startup_capture(device)
        mock_fg.assert_called_once_with(device, method)


class TestChildSessionLogonGuard(unittest.TestCase):
    def _make_fake_registry(
        self,
        initial: dict[tuple[int, str, str], tuple[object, int]] | None = None,
    ):
        # Normalized lookup by (root, subkey.lower(), name.lower()) -> (orig_subkey, orig_name, value, vtype)
        store: dict[tuple[int, str, str], tuple[str, str, object, int]] = {}
        for (root, subkey, name), (value, vtype) in (initial or {}).items():
            store[(root, subkey.lower(), name.lower())] = (subkey, name, value, vtype)

        class _FakeKey:
            def __init__(self, root: int, subkey: str):
                self.root = root
                self.subkey = subkey

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def create_key_ex(root, subkey, reserved, access):
            return _FakeKey(root, subkey)

        def open_key(root, subkey, reserved=0, access=0):
            return _FakeKey(root, subkey)

        def query_value_ex(key, name):
            rec = store.get((key.root, key.subkey.lower(), name.lower()))
            if rec is None:
                raise FileNotFoundError(name)
            return rec[2], rec[3]

        def set_value_ex(key, name, reserved, vtype, value):
            store[(key.root, key.subkey.lower(), name.lower())] = (key.subkey, name, value, vtype)

        def delete_value(key, name):
            k = (key.root, key.subkey.lower(), name.lower())
            if k not in store:
                raise FileNotFoundError(name)
            del store[k]

        def enum_value(key, index):
            items = [
                (orig_name, value, vtype)
                for (r, sk, _), (_, orig_name, value, vtype) in store.items()
                if r == key.root and sk == key.subkey.lower()
            ]
            if index >= len(items):
                raise OSError("no more values")
            return items[index]

        def enum_key(key, index):
            prefix = key.subkey.lower() + "\\"
            children: list[str] = []
            seen: set[str] = set()
            for (r, sk, _), (orig_sk, _, _, _) in store.items():
                if r != key.root or not sk.startswith(prefix):
                    continue
                rest = orig_sk[len(prefix) :]
                child = rest.split("\\", 1)[0]
                if child and child.lower() not in seen:
                    seen.add(child.lower())
                    children.append(child)
            if index >= len(children):
                raise OSError("no more subkeys")
            return children[index]

        def get_value(root: int, subkey: str, name: str):
            rec = store.get((root, subkey.lower(), name.lower()))
            return rec[2] if rec is not None else None

        return (
            store,
            get_value,
            create_key_ex,
            open_key,
            query_value_ex,
            set_value_ex,
            delete_value,
            enum_value,
            enum_key,
        )

    def _make_fake_task_scheduler(self):
        class _FakeTask:
            def __init__(
                self,
                path: str,
                enabled: bool,
                trigger_types: list[tuple[int, bool]],
                *,
                hidden: bool = False,
            ):
                self.Path = path
                self.Name = path.rsplit("\\", 1)[-1]
                self.Enabled = enabled
                self.hidden = hidden
                self.Definition = SimpleNamespace(
                    Triggers=[SimpleNamespace(Type=t, Enabled=en) for t, en in trigger_types]
                )

        clash = _FakeTask("\\Clash Verge", True, [(9, True)])
        hidden_clash = _FakeTask("\\HiddenClash", True, [(9, True)], hidden=True)
        session_task = _FakeTask("\\SessionConnectApp", True, [(11, True)])
        onedrive = _FakeTask("\\OneDrive Startup Task", True, [(9, True)])
        disabled_task = _FakeTask("\\DisabledLogon", False, [(9, True)])
        boot_task = _FakeTask("\\BootOnly", True, [(8, True)])
        okscript_task = _FakeTask("\\OkScript_ChildAgent_123", True, [(9, True)])
        ms_task = _FakeTask("\\Microsoft\\Windows\\Wininet\\CacheTask", True, [(9, True)])

        class _FakeFolder:
            def __init__(self, path: str, tasks=(), subfolders=()):
                self.Path = path
                self._tasks = list(tasks)
                self._subfolders = list(subfolders)

            def GetTasks(self, flags):
                if flags & 1:
                    return list(self._tasks)
                return [t for t in self._tasks if not t.hidden]

            def GetFolders(self, flags):
                return list(self._subfolders)

            def GetTask(self, name):
                for task in self._tasks:
                    if task.Name == name:
                        return task
                raise KeyError(name)

        ms_folder = _FakeFolder("\\Microsoft", [ms_task])
        root_folder = _FakeFolder(
            "\\",
            [clash, hidden_clash, session_task, onedrive, disabled_task, boot_task, okscript_task],
            [ms_folder],
        )
        folders = {"\\": root_folder, "\\Microsoft": ms_folder}
        service = SimpleNamespace(GetFolder=lambda path: folders[path or "\\"])
        return service, {
            "clash": clash,
            "hidden_clash": hidden_clash,
            "session_task": session_task,
            "onedrive": onedrive,
            "disabled": disabled_task,
            "boot": boot_task,
            "okscript": okscript_task,
            "ms": ms_task,
        }

    def test_two_stage_guard_pauses_and_restores_registry_and_logon_tasks(self):
        enabled_blob = bytes.fromhex("020000000000000000000000")
        already_disabled_blob = bytes.fromhex("030000001122334455667788")
        uwp_third_party = f"{cs._UWP_STARTUP_ROOT}\\ThirdParty.App_abc\\StartupTask"
        uwp_system = f"{cs._UWP_STARTUP_ROOT}\\Microsoft.Windows.Shell_xyz\\StartupTask"
        uwp_already_off = f"{cs._UWP_STARTUP_ROOT}\\AlreadyOff.App_123\\StartupTask"
        _, get_v, create_k, open_k, query_v, set_v, del_v, enum_v, enum_k = self._make_fake_registry(
            {
                (winreg.HKEY_CURRENT_USER, cs._EXPLORER_POLICIES_KEY, "DisableCurrentUserRun"): (0, winreg.REG_DWORD),
                (winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "Clash Verge.lnk"): (
                    enabled_blob,
                    winreg.REG_BINARY,
                ),
                (winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "DisabledByUser.lnk"): (
                    already_disabled_blob,
                    winreg.REG_BINARY,
                ),
                (winreg.HKEY_CURRENT_USER, cs._RUN_KEY, "MuMuPlayerService"): (
                    r"D:\MuMu\MuMuNxService.exe",
                    winreg.REG_SZ,
                ),
                (winreg.HKEY_LOCAL_MACHINE, cs._RUN_KEY, "Everything"): (r"D:\Everything.exe", winreg.REG_SZ),
                (winreg.HKEY_LOCAL_MACHINE, cs._RUN32_KEY, "Legacy32"): (r"D:\Legacy32.exe", winreg.REG_SZ),
                (winreg.HKEY_CURRENT_USER, uwp_third_party, "State"): (2, winreg.REG_DWORD),
                (winreg.HKEY_CURRENT_USER, uwp_system, "State"): (2, winreg.REG_DWORD),
                (winreg.HKEY_CURRENT_USER, uwp_already_off, "State"): (0, winreg.REG_DWORD),
            }
        )
        service, tasks = self._make_fake_task_scheduler()
        service_states = {"MuMuRemoteService": "running", "GameViewerService": "running"}

        def fake_stop_services(on_service_stopped=None, **_kwargs):
            stopped = []
            for name in list(service_states):
                service_states[name] = "stopped"
                stopped.append(name)
                if on_service_stopped is not None:
                    on_service_stopped(name)
            return stopped

        def fake_start_services(names, **_kwargs):
            for name in names:
                service_states[name] = "running"

        with tempfile.TemporaryDirectory() as tmpdir:
            user_startup = os.path.join(tmpdir, "user_startup")
            common_startup = os.path.join(tmpdir, "common_startup")
            os.makedirs(user_startup)
            os.makedirs(common_startup)
            for fname in ("Clash Verge.lnk", "DisabledByUser.lnk", "desktop.ini"):
                with open(os.path.join(user_startup, fname), "w", encoding="utf-8") as f:
                    f.write("x")
            with open(os.path.join(common_startup, "CommonApp.lnk"), "w", encoding="utf-8") as f:
                f.write("x")

            state_path = os.path.join(tmpdir, "startup_guard_state.json")
            with (
                patch.object(cs.winreg, "CreateKeyEx", side_effect=create_k),
                patch.object(cs.winreg, "OpenKey", side_effect=open_k),
                patch.object(cs.winreg, "QueryValueEx", side_effect=query_v),
                patch.object(cs.winreg, "SetValueEx", side_effect=set_v),
                patch.object(cs.winreg, "DeleteValue", side_effect=del_v),
                patch.object(cs.winreg, "EnumValue", side_effect=enum_v),
                patch.object(cs.winreg, "EnumKey", side_effect=enum_k),
                patch.object(cs, "_resolve_startup_folders", return_value=(user_startup, common_startup)),
                patch.object(cs, "_run_with_task_scheduler", side_effect=lambda fn: fn(service)),
                patch.object(cs, "_stop_conflicting_services", side_effect=fake_stop_services),
                patch.object(cs, "_start_services", side_effect=fake_start_services),
            ):
                guard = cs.ChildSessionLogonGuard(
                    timeout=5.0,
                    task_timeout=5.0,
                    post_login_registry_hold=0.15,
                    post_login_task_hold=0.03,
                    state_path=state_path,
                )
                # 1. All 6 registry policies set to 1.
                for root, name in cs._GUARD_REGISTRY_ENTRIES:
                    self.assertEqual(get_v(root, cs._EXPLORER_POLICIES_KEY, name), 1)

                # 2. StartupApproved disabled for Startup folders + Run + Run32, skipping already-disabled & desktop.ini.
                self.assertTrue(
                    cs._is_startup_approved_disabled(
                        get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "Clash Verge.lnk")
                    )
                )
                self.assertEqual(
                    get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "DisabledByUser.lnk"),
                    already_disabled_blob,
                )
                self.assertIsNone(get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "desktop.ini"))
                self.assertTrue(
                    cs._is_startup_approved_disabled(
                        get_v(winreg.HKEY_LOCAL_MACHINE, cs._STARTUP_APPROVED_FOLDER_KEY, "CommonApp.lnk")
                    )
                )
                self.assertTrue(
                    cs._is_startup_approved_disabled(
                        get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "CommonApp.lnk")
                    )
                )
                self.assertTrue(
                    cs._is_startup_approved_disabled(
                        get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_RUN_KEY, "MuMuPlayerService")
                    )
                )
                self.assertTrue(
                    cs._is_startup_approved_disabled(
                        get_v(winreg.HKEY_LOCAL_MACHINE, cs._STARTUP_APPROVED_RUN_KEY, "Everything")
                    )
                )
                self.assertTrue(
                    cs._is_startup_approved_disabled(
                        get_v(winreg.HKEY_LOCAL_MACHINE, cs._STARTUP_APPROVED_RUN32_KEY, "Legacy32")
                    )
                )

                # 3. Non-system enabled UWP StartupTask disabled; system and already-off untouched.
                self.assertEqual(get_v(winreg.HKEY_CURRENT_USER, uwp_third_party, "State"), 1)
                self.assertEqual(get_v(winreg.HKEY_CURRENT_USER, uwp_system, "State"), 2)
                self.assertEqual(get_v(winreg.HKEY_CURRENT_USER, uwp_already_off, "State"), 0)

                # 4. Visible + hidden AtLogon & SessionStateChange tasks paused; protected/boot/disabled untouched.
                self.assertFalse(tasks["clash"].Enabled)
                self.assertFalse(tasks["hidden_clash"].Enabled)
                self.assertFalse(tasks["session_task"].Enabled)
                self.assertFalse(tasks["onedrive"].Enabled)
                self.assertFalse(tasks["disabled"].Enabled)
                self.assertTrue(tasks["boot"].Enabled)
                self.assertTrue(tasks["okscript"].Enabled)
                self.assertTrue(tasks["ms"].Enabled)

                # 5. Conflicting remote services stopped and persisted in state file.
                self.assertEqual(service_states, {"MuMuRemoteService": "stopped", "GameViewerService": "stopped"})
                self.assertTrue(os.path.exists(state_path))

                # Login completes -> Stage 1 restores tasks & services while Explorer guards stay active.
                guard.on_login_complete()
                deadline = time.monotonic() + 1.0
                while (
                    not tasks["clash"].Enabled or service_states["MuMuRemoteService"] != "running"
                ) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(tasks["clash"].Enabled)
                self.assertTrue(tasks["hidden_clash"].Enabled)
                self.assertTrue(tasks["session_task"].Enabled)
                self.assertTrue(tasks["onedrive"].Enabled)
                self.assertEqual(service_states, {"MuMuRemoteService": "running", "GameViewerService": "running"})
                self.assertEqual(get_v(winreg.HKEY_CURRENT_USER, cs._EXPLORER_POLICIES_KEY, "DisableCurrentUserRun"), 1)
                self.assertTrue(
                    cs._is_startup_approved_disabled(
                        get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "Clash Verge.lnk")
                    )
                )

                # Stage 2 restores policies, StartupApproved, UWP tasks and removes state file.
                deadline = time.monotonic() + 1.5
                while not guard._restored and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(guard._restored)
                self.assertEqual(get_v(winreg.HKEY_CURRENT_USER, cs._EXPLORER_POLICIES_KEY, "DisableCurrentUserRun"), 0)
                self.assertIsNone(get_v(winreg.HKEY_LOCAL_MACHINE, cs._EXPLORER_POLICIES_KEY, "DisableLocalMachineRun"))
                self.assertEqual(
                    get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "Clash Verge.lnk"),
                    enabled_blob,
                )
                self.assertEqual(
                    get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "DisabledByUser.lnk"),
                    already_disabled_blob,
                )
                self.assertIsNone(get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_RUN_KEY, "MuMuPlayerService"))
                self.assertIsNone(get_v(winreg.HKEY_LOCAL_MACHINE, cs._STARTUP_APPROVED_RUN32_KEY, "Legacy32"))
                self.assertEqual(get_v(winreg.HKEY_CURRENT_USER, uwp_third_party, "State"), 2)
                self.assertFalse(os.path.exists(state_path))

    def test_guard_stage1_fires_when_only_services_are_stopped(self):
        _, _, create_k, open_k, query_v, set_v, del_v, enum_v, enum_k = self._make_fake_registry()
        restarted: list[str] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "startup_guard_state.json")
            with (
                patch.object(cs.winreg, "CreateKeyEx", side_effect=create_k),
                patch.object(cs.winreg, "OpenKey", side_effect=open_k),
                patch.object(cs.winreg, "QueryValueEx", side_effect=query_v),
                patch.object(cs.winreg, "SetValueEx", side_effect=set_v),
                patch.object(cs.winreg, "DeleteValue", side_effect=del_v),
                patch.object(cs.winreg, "EnumValue", side_effect=enum_v),
                patch.object(cs.winreg, "EnumKey", side_effect=enum_k),
                patch.object(cs, "_resolve_startup_folders", return_value=(None, None)),
                patch.object(cs, "_pause_user_logon_tasks", return_value=[]),
                patch.object(cs, "_stop_conflicting_services", return_value=["MuMuRemoteService"]),
                patch.object(cs, "_start_services", side_effect=lambda names, **kw: restarted.extend(names)),
            ):
                guard = cs.ChildSessionLogonGuard(
                    timeout=5.0,
                    task_timeout=5.0,
                    post_login_registry_hold=0.2,
                    post_login_task_hold=0.03,
                    state_path=state_path,
                )
                guard.on_login_complete()
                deadline = time.monotonic() + 1.0
                while not restarted and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(restarted, ["MuMuRemoteService"])
                guard.restore()
                self.assertFalse(os.path.exists(state_path))

    def test_recover_stale_logon_guard_restores_after_dead_pid(self):
        enabled_blob = bytes.fromhex("020000000000000000000000")
        disabled_blob = bytes.fromhex("03000000aabbccddeeff0011")
        uwp_key = f"{cs._UWP_STARTUP_ROOT}\\ThirdParty.App_abc\\StartupTask"
        _, get_v, create_k, open_k, query_v, set_v, del_v, _, _ = self._make_fake_registry(
            {
                (winreg.HKEY_CURRENT_USER, cs._EXPLORER_POLICIES_KEY, "DisableCurrentUserRun"): (1, winreg.REG_DWORD),
                (winreg.HKEY_LOCAL_MACHINE, cs._EXPLORER_POLICIES_KEY, "DisableLocalMachineRun"): (1, winreg.REG_DWORD),
                (winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "Clash Verge.lnk"): (
                    disabled_blob,
                    winreg.REG_BINARY,
                ),
                (winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_RUN_KEY, "MuMuPlayerService"): (
                    disabled_blob,
                    winreg.REG_BINARY,
                ),
                (winreg.HKEY_CURRENT_USER, uwp_key, "State"): (1, winreg.REG_DWORD),
            }
        )
        service, tasks = self._make_fake_task_scheduler()
        tasks["clash"].Enabled = False
        restarted_services: list[str] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "startup_guard_state.json")
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "owner_pid": 999999,
                        "registry": [
                            {"root": "HKCU", "name": "DisableCurrentUserRun", "previous": None},
                            {"root": "HKLM", "name": "DisableLocalMachineRun", "previous": 0},
                        ],
                        "startup_approved": [
                            {
                                "root": "HKCU",
                                "subkey": cs._STARTUP_APPROVED_FOLDER_KEY,
                                "name": "Clash Verge.lnk",
                                "previous": enabled_blob.hex(),
                            },
                            {
                                "root": "HKCU",
                                "subkey": cs._STARTUP_APPROVED_RUN_KEY,
                                "name": "MuMuPlayerService",
                                "previous": None,
                            },
                        ],
                        "uwp_startup": [{"subkey": uwp_key, "previous": 2}],
                        "tasks": ["\\Clash Verge"],
                        "services": ["MuMuRemoteService", "GameViewerService"],
                    },
                    f,
                )
            with (
                patch.object(cs.winreg, "CreateKeyEx", side_effect=create_k),
                patch.object(cs.winreg, "OpenKey", side_effect=open_k),
                patch.object(cs.winreg, "QueryValueEx", side_effect=query_v),
                patch.object(cs.winreg, "SetValueEx", side_effect=set_v),
                patch.object(cs.winreg, "DeleteValue", side_effect=del_v),
                patch.object(cs, "_run_with_task_scheduler", side_effect=lambda fn: fn(service)),
                patch.object(cs, "_start_services", side_effect=lambda names, **kw: restarted_services.extend(names)),
                patch("psutil.pid_exists", return_value=False),
            ):
                recovered = cs.recover_stale_logon_guard(state_path)
            self.assertTrue(recovered)
            self.assertEqual(restarted_services, ["MuMuRemoteService", "GameViewerService"])
            self.assertTrue(tasks["clash"].Enabled)
            self.assertEqual(get_v(winreg.HKEY_LOCAL_MACHINE, cs._EXPLORER_POLICIES_KEY, "DisableLocalMachineRun"), 0)
            self.assertIsNone(get_v(winreg.HKEY_CURRENT_USER, cs._EXPLORER_POLICIES_KEY, "DisableCurrentUserRun"))
            self.assertEqual(
                get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_FOLDER_KEY, "Clash Verge.lnk"),
                enabled_blob,
            )
            self.assertIsNone(get_v(winreg.HKEY_CURRENT_USER, cs._STARTUP_APPROVED_RUN_KEY, "MuMuPlayerService"))
            self.assertEqual(get_v(winreg.HKEY_CURRENT_USER, uwp_key, "State"), 2)
            self.assertFalse(os.path.exists(state_path))

            # Backwards compatibility with pre-upgrade state files containing only registry and tasks.
            tasks["clash"].Enabled = False
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "owner_pid": 999999,
                        "registry": [{"root": "HKLM", "name": "DisableLocalMachineRun", "previous": 0}],
                        "tasks": ["\\Clash Verge"],
                    },
                    f,
                )
            with (
                patch.object(cs.winreg, "CreateKeyEx", side_effect=create_k),
                patch.object(cs.winreg, "OpenKey", side_effect=open_k),
                patch.object(cs.winreg, "QueryValueEx", side_effect=query_v),
                patch.object(cs.winreg, "SetValueEx", side_effect=set_v),
                patch.object(cs.winreg, "DeleteValue", side_effect=del_v),
                patch.object(cs, "_run_with_task_scheduler", side_effect=lambda fn: fn(service)),
                patch("psutil.pid_exists", return_value=False),
            ):
                self.assertTrue(cs.recover_stale_logon_guard(state_path))
            self.assertTrue(tasks["clash"].Enabled)
            self.assertFalse(os.path.exists(state_path))

    def test_conflicting_services_discovery_stop_and_restart(self):
        import win32service

        svc_states = {
            "MuMuRemoteService": win32service.SERVICE_RUNNING,
            "GameViewerService": win32service.SERVICE_STOPPED,
            "CustomMuMuHelperSvc": win32service.SERVICE_RUNNING,
        }
        svc_pids = {
            "MuMuRemoteService": 7001,
            "GameViewerService": 0,
            "CustomMuMuHelperSvc": 7002,
        }
        active_procs = [
            SimpleNamespace(info={"pid": 9001, "ppid": 7001, "name": "MuMuRemoteBackend.exe"}, kill=Mock()),
            SimpleNamespace(info={"pid": 9002, "ppid": 7002, "name": "GameViewerServer.exe"}, kill=Mock()),
        ]
        # Make killing remove the process from the simulated list.
        for p in active_procs:
            p.kill.side_effect = lambda proc=p: active_procs.remove(proc) if proc in active_procs else None

        def fake_enum(_scm, _svc_type, _svc_state):
            return [
                {"ServiceName": name, "CurrentState": st, "ProcessId": svc_pids[name]}
                for name, st in svc_states.items()
                if st != win32service.SERVICE_STOPPED
            ]

        def fake_open_service(_scm, name, _access):
            return name

        def fake_query_status(name):
            return (0, svc_states[name], 0, 0, 0, 0, 0)

        def fake_control_service(name, ctrl):
            self.assertEqual(ctrl, win32service.SERVICE_CONTROL_STOP)
            svc_states[name] = win32service.SERVICE_STOPPED
            # Simulate MuMuRemoteService terminating its child, while CustomMuMuHelperSvc leaves a lingering child.
            if name == "MuMuRemoteService":
                active_procs[:] = [p for p in active_procs if p.info["ppid"] != 7001]

        def fake_start_service(name, _args):
            svc_states[name] = win32service.SERVICE_RUNNING

        recorded: list[str] = []
        with (
            patch.object(win32service, "OpenSCManager", return_value="SCM"),
            patch.object(win32service, "CloseServiceHandle"),
            patch.object(win32service, "EnumServicesStatusEx", side_effect=fake_enum),
            patch.object(win32service, "OpenService", side_effect=fake_open_service),
            patch.object(win32service, "QueryServiceStatus", side_effect=fake_query_status),
            patch.object(win32service, "ControlService", side_effect=fake_control_service),
            patch.object(win32service, "StartService", side_effect=fake_start_service),
            patch("psutil.process_iter", side_effect=lambda *_a, **_kw: list(active_procs)),
            patch.object(win_api, "current_session_id", return_value=1),
            patch.object(win_api, "process_session_id", return_value=1),
        ):
            stopped = cs._stop_conflicting_services(
                on_service_stopped=recorded.append,
                stop_timeout=1.0,
                backend_exit_timeout=0.2,
            )
            self.assertEqual(stopped, ["MuMuRemoteService", "CustomMuMuHelperSvc"])
            self.assertEqual(recorded, ["MuMuRemoteService", "CustomMuMuHelperSvc"])
            # Already-stopped GameViewerService was never touched; lingering backend for CustomMuMuHelperSvc was cleaned up.
            self.assertEqual(svc_states["GameViewerService"], win32service.SERVICE_STOPPED)
            self.assertEqual(active_procs, [])

            cs._start_services(stopped)
            self.assertEqual(svc_states["MuMuRemoteService"], win32service.SERVICE_RUNNING)
            self.assertEqual(svc_states["CustomMuMuHelperSvc"], win32service.SERVICE_RUNNING)
            self.assertEqual(svc_states["GameViewerService"], win32service.SERVICE_STOPPED)


if __name__ == "__main__":
    unittest.main()
