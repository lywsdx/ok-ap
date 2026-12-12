"""Tests for the child-session cloud backend (``main_cloud.py --backend child``)."""

import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from cloud import child_launcher


class ConfigureTests(unittest.TestCase):
    def tearDown(self):
        child_launcher._runtime = None

    def test_configure_selects_the_child_session_path(self):
        from src import config as app_config

        saved = dict(app_config.config)
        try:
            child_launcher.configure(Path("C:/tmp/child-profile"))
            windows = app_config.config["windows"]
            self.assertEqual(windows["capture_method"], ["ChildSession"])
            self.assertEqual(windows["exe"], ["msedge.exe"])
            self.assertEqual(windows["hwnd_class"], "Chrome_WidgetWin_1")
            self.assertEqual(app_config.config["child_session"], {"resolution": (1920, 1080)})
            self.assertEqual(app_config.config["config_folder"], "configs/cloud_child")
        finally:
            app_config.config.clear()  # ty: ignore[missing-attribute]
            app_config.config.update(saved)  # ty: ignore[invalid-argument-type]


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        config = patch.object(child_launcher, "Config", return_value={"exclusive_confirmed": True})
        config.start()
        self.addCleanup(config.stop)

    def test_refusal_never_contacts_agent(self):
        runtime = child_launcher.ChildCloudRuntime(Path("p"))
        runtime.confirmed["exclusive_confirmed"] = False
        with (
            patch.object(child_launcher, "og") as og,
            patch.object(child_launcher, "_confirm_exclusive", return_value=False),
        ):
            og.executor = None
            with self.assertRaises(child_launcher.StartCancelled):
                runtime.ensure_started()
            og.device_manager.child_session_client.assert_not_called()
            self.assertFalse(runtime.confirmed["exclusive_confirmed"])
            self.assertTrue(runtime.stop())

    def test_cancel_during_agent_wait(self):
        for reachable in (True, False):
            runtime = child_launcher.ChildCloudRuntime(Path("p"))
            cancel = threading.Event()
            with (
                patch.object(child_launcher, "og") as og,
                patch.object(child_launcher.communicate, "child_session_connect"),
            ):
                og.executor = None
                client = og.device_manager.child_session_client.return_value
                client.try_call.return_value = None

                def wait(timeout, exit_event, cancelled):
                    cancel.set()
                    self.assertTrue(cancelled())
                    return reachable

                client.wait_until_reachable.side_effect = wait
                with self.assertRaises(child_launcher.StartCancelled):
                    runtime.ensure_started(cancel.is_set)
                client.call.assert_not_called()
                client.try_call.assert_called_once_with("ping")
                self.assertIsNone(runtime.cloud)

    def test_cancel_inside_launch_lock_does_not_kill_or_launch(self):
        from cloud import child_session_cloud as backend

        client = MagicMock()
        cloud = backend.ChildSessionCloud(client, Path("p"), threading.Event())
        with (
            patch.object(backend, "edge_path", return_value="msedge.exe"),
            self.assertRaises(child_launcher.StartCancelled),
        ):
            cloud.connect(MagicMock(side_effect=child_launcher.StartCancelled))
        self.assertTrue(cloud.disconnect())
        client.call.assert_not_called()
        client.try_call.assert_called_once_with("ping")

    def test_failed_edge_shutdown_keeps_exclusivity_until_retry(self):
        from cloud import child_session_cloud as backend

        cloud = backend.ChildSessionCloud(MagicMock(), Path("p"), threading.Event())
        with (
            patch.object(backend, "edge_path", return_value="msedge.exe"),
            patch.object(backend, "block_child_session_game_autolaunch") as block,
            patch.object(cloud, "_close_local_game", return_value=True),
            patch.object(cloud, "_close_edge", side_effect=[False, False, True]) as close,
            patch.object(cloud, "_configure", return_value=True),
            patch.object(cloud, "_launch_edge") as launch,
        ):
            with self.assertRaisesRegex(RuntimeError, "旧 Edge"):
                cloud.connect(MagicMock())
            launch.assert_not_called()
            self.assertEqual(cloud._state, backend.STATE_CLEANUP_PENDING)
            block.assert_called_once_with(True)
            self.assertTrue(cloud.disconnect())
            self.assertEqual(close.call_count, 3)
            self.assertEqual(cloud._state, backend.STATE_DISCONNECTED)
            block.assert_called_with(False)

    def test_stop_restores_target_and_releases_exclusivity(self):
        from cloud import child_session_cloud as backend

        runtime = child_launcher.ChildCloudRuntime(Path("p"))
        cloud = backend.ChildSessionCloud(MagicMock(), Path("p"), threading.Event())
        runtime.cloud = cloud
        cloud._state = backend.STATE_CONNECTED
        cloud._edge_owned = True
        interaction = MagicMock()
        cloud.interaction = interaction
        with (
            patch.object(backend, "block_child_session_game_autolaunch") as block,
            patch.object(cloud, "_close_edge", return_value=True) as close,
            patch.object(cloud, "_configure", return_value=True) as configure,
        ):
            self.assertTrue(runtime.stop())
            interaction.release_inputs.assert_called_once_with()
            close.assert_called_once_with(wait=True)
            configure.assert_called_once_with(backend.GAME_SPEC)
            block.assert_called_once_with(False)
            self.assertIsNone(runtime.cloud)

    def test_stale_mouse_up_is_ignored(self):
        from cloud.child_session_cloud import CloudChildSessionInteraction

        interaction = MagicMock()
        interaction._destroying = True
        self.assertFalse(CloudChildSessionInteraction.mouse_up(interaction))
        interaction._call_ok.assert_not_called()

    def test_edge_launch_does_not_request_game_login(self):
        from src.interaction.child_session import track_child_session_launch

        manager, callback = MagicMock(), MagicMock()
        client = manager.child_session_client()
        with track_child_session_launch(manager, callback):
            client.call("launch", path="C:/Edge/msedge.exe")
            callback.assert_not_called()
            client.call("launch", path="C:/game.exe")
            callback.assert_called_once()

    def tearDown(self):
        child_launcher._runtime = None

    def test_stop_without_cloud_succeeds(self):
        runtime = child_launcher.ChildCloudRuntime(Path("C:/tmp/p"))
        self.assertTrue(runtime.stop())
        self.assertFalse(runtime.started())

    def test_unreachable_agent_requests_the_child_session(self):
        runtime = child_launcher.ChildCloudRuntime(Path("C:/tmp/p"))
        client = MagicMock()
        client.try_call.return_value = None
        client.wait_until_reachable.return_value = False
        manager = MagicMock()
        manager.child_session_client.return_value = client
        with (
            patch.object(child_launcher, "og") as og,
            patch.object(child_launcher.communicate, "child_session_connect") as connect,
        ):
            og.device_manager = manager
            og.executor.exit_event = None
            with self.assertRaises(RuntimeError):
                runtime.ensure_started()
            connect.emit.assert_called_once_with()
            client.wait_until_reachable.assert_called_once()

    def test_started_cloud_is_installed_on_the_device_manager(self):
        runtime = child_launcher.ChildCloudRuntime(Path("C:/tmp/p"))
        client = MagicMock()
        client.try_call.return_value = {"ok": True}
        manager = MagicMock()
        manager.config = {"capture": "windows", "interaction": ""}
        manager.child_session_client.return_value = client
        cloud = MagicMock()
        cloud.connected.return_value = True
        cloud.capture = object()
        cloud.interaction = object()
        cloud.window = object()
        with (
            patch.object(child_launcher, "og") as og,
            patch.object(child_launcher, "ChildSessionCloud", return_value=cloud) as cloud_class,
        ):
            og.device_manager = manager
            og.executor.exit_event = None
            installed = runtime.ensure_started()
            cloud_class.assert_called_once()
            self.assertIs(installed, cloud)
            self.assertIs(manager.capture_method, cloud.capture)
            self.assertIs(manager.interaction, cloud.interaction)
            self.assertIs(manager.hwnd_window, cloud.window)
            self.assertEqual(manager.config["capture"], "ChildSession")
            self.assertEqual(manager.config["interaction"], "ChildSession")

    def test_stop_clears_the_cloud_when_cleanup_succeeds(self):
        runtime = child_launcher.ChildCloudRuntime(Path("C:/tmp/p"))
        cloud = MagicMock()
        cloud.disconnect.return_value = True
        runtime.cloud = cloud
        self.assertTrue(runtime.stop())
        cloud.disconnect.assert_called_once_with()
        self.assertIsNone(runtime.cloud)

    def test_stop_keeps_the_cloud_when_cleanup_fails(self):
        runtime = child_launcher.ChildCloudRuntime(Path("C:/tmp/p"))
        cloud = MagicMock()
        cloud.disconnect.return_value = False
        runtime.cloud = cloud
        self.assertFalse(runtime.stop())
        self.assertIs(runtime.cloud, cloud)


class PatchTests(unittest.TestCase):
    def test_find_host_never_reports_a_host_window(self):
        import ok.device.capture_methods.hwnd_window as window_tracker
        import ok.device.DeviceManager as manager

        saved = (
            manager.find_hwnd,
            window_tracker.find_hwnd,
            manager.DeviceManager._use_child_session_capture,
            manager.DeviceManager.stop_hwnd,
            manager.DeviceManager.close,
        )
        from ok.core.start_controller import StartController

        saved_start = StartController._start_child_session
        try:
            runtime = MagicMock()
            self.addCleanup(delattr, manager.DeviceManager, "_cloud_child_runtime")
            child_launcher._patch_device_manager(runtime)
            dm = MagicMock()
            host_window = dm.hwnd_window
            for _ in range(6):
                manager.DeviceManager._use_child_session_capture(dm)
                self.assertIs(dm._pc_hwnd_window, host_window)
                dm.hwnd_window = dm._pc_hwnd_window
                dm._pc_hwnd_window = None
            self.assertEqual(manager.find_hwnd("t", ["a"], 1920, 1080), (None, 0, None, 0, 0, 0, 0, []))
            self.assertEqual(window_tracker.find_hwnd("t", ["a"], 1920, 1080), (None, 0, None, 0, 0, 0, 0, []))
        finally:
            (
                manager.find_hwnd,
                window_tracker.find_hwnd,
                manager.DeviceManager._use_child_session_capture,
                manager.DeviceManager.stop_hwnd,
                manager.DeviceManager.close,
            ) = saved
            StartController._start_child_session = saved_start


class EntryTests(unittest.TestCase):
    def test_child_backend_configures_then_launches(self):
        with (
            patch("sys.argv", ["main_cloud.py", "--backend", "child"]),
            patch("main_cloud.os.chdir"),
            patch("main_cloud.ctypes.windll.user32.SetProcessDpiAwarenessContext"),
            patch("cloud.child_launcher.configure") as configure,
            patch("main.main") as app_main,
        ):
            from main_cloud import main

            main()
            configure.assert_called_once()
            app_main.assert_called_once_with()

    def test_check_is_rejected_for_the_child_backend(self):
        with (
            patch("sys.argv", ["main_cloud.py", "--backend", "child", "--check"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit) as error,
        ):
            from main_cloud import main

            main()
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
