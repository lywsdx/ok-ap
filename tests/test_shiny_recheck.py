import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from ok.task.exceptions import TaskDisabledException

from src.route.base_scheduler import RoutePause
from src.route.default_scheduler import PointResult
from src.route.shiny_recheck import RecheckShinyScheduler
from src.yolo.shiny_detector import ShinyBadge

FIELD = ShinyBadge(10, 12, 20, 24, 0.8, False)
MAP = ShinyBadge(20, 15, 24, 28, 0.8, True)
CLEAR = [()] * 5


class TestShinyRecheck(unittest.TestCase):
    def setUp(self):
        self.task = Mock(tr=str, running_route_key="shiny")
        self.task._riding.return_value = True
        self.task._can_drive.return_value = True
        self.scheduler = RecheckShinyScheduler(self.task, Mock())
        self.scheduler._segments = ((),)
        self.frame = np.zeros((540, 960, 3), np.uint8)
        self.task.next_frame.return_value = self.frame
        self.task.active_time.return_value = 0
        self.detect = self.enterContext(patch("src.route.shiny_recheck.special_kibo_badges"))
        self.hud = self.enterContext(patch("src.route.shiny_recheck.party_and_minimap_visible", return_value=True))

    def trigger(self):
        self.scheduler.on_frame(self.frame)

    def configure(self, *windows):
        def sample(window):
            start = self.task.active_time.return_value
            for offset, badges in enumerate(window):
                self.task.active_time.return_value = start + offset
                self.detect.return_value = badges
                frame = self.frame.copy()
                self.scheduler.on_frame(frame)
                yield frame
            self.task.active_time.return_value = start + 5

        self.detect.return_value = (FIELD,)
        self.task.loop.side_effect = [sample(window) for window in windows]
        self.task.replay_segment.side_effect = lambda *_: self.trigger()

    def test_intermittent_hits_pause_before_mount(self):
        self.configure([(MAP, FIELD), (), (FIELD,), (MAP,)])
        with self.assertRaisesRegex(RoutePause, "发现闪光"):
            self.scheduler.go_to_point(0)
        self.assertEqual(self.detect.call_count, 5)
        self.task.next_frame.assert_not_called()
        self.task.rejoin_segment.assert_not_called()

    def test_short_burst_and_two_boxes_per_frame_do_not_confirm(self):
        self.detect.return_value = (MAP, FIELD)
        self.task.active_time.side_effect = [0, 0.1, 0.2, 0.3, 0.8]
        self.task.loop.return_value = [self.frame.copy() for _ in range(4)]
        self.assertTrue(self.scheduler._observe(None))
        self.assertEqual(self.detect.call_count, 4)

    def test_mounted_confirmation_requires_minimap(self):
        for second, expected in (
            ([(MAP,), (), (MAP,), (MAP,)], "发现闪光"),
            ([(FIELD,)] * 5, "无法排除"),
            ([(MAP,), (MAP,), (), (), ()], "无法排除"),
        ):
            with self.subTest(second=second), self.assertRaisesRegex(RoutePause, expected):
                self.configure(CLEAR, second)
                self.scheduler.go_to_point(0)
        self.task.send_key.assert_not_called()

    def test_first_window_evidence_survives_clear_second_window(self):
        self.configure([(FIELD,), (), (), (), ()], CLEAR)
        with self.assertRaisesRegex(RoutePause, "无法排除"):
            self.scheduler.go_to_point(0)

    def test_restore_original_mount_and_rejoin_only_after_two_clear_windows(self):
        self.configure(CLEAR, CLEAR)
        self.task._riding.side_effect = [False, True]
        with patch("src.route.shiny_recheck.RouteNavigationMixin._set_mounted", return_value=True) as mount:
            self.scheduler.go_to_point(0)
        self.assertEqual(mount.call_args_list, [call(self.task, True), call(self.task, False)])
        self.task.rejoin_segment.assert_called_once()
        self.task.teleport_to.assert_not_called()
        self.task._ensure_airborne.assert_not_called()

    def test_mount_transition_evidence_prevents_resume(self):
        self.configure(CLEAR, CLEAR)

        def next_frame():
            self.detect.return_value = (MAP,)
            self.trigger()
            return self.frame

        self.task.next_frame.side_effect = next_frame
        with self.assertRaisesRegex(RoutePause, "无法排除"):
            self.scheduler.go_to_point(0)
        self.task.rejoin_segment.assert_not_called()

    def test_missing_frames_mount_or_hud_prevent_resume(self):
        for first, riding, visible in (([], True, True), (CLEAR, None, True), (CLEAR, True, False)):
            with self.subTest(first=first, riding=riding), self.assertRaisesRegex(RoutePause, "无法排除"):
                self.configure(first, CLEAR)
                self.task._riding.return_value = riding
                self.hud.return_value = visible
                self.scheduler.go_to_point(0)
        self.task.rejoin_segment.assert_not_called()

    def test_repeated_clear_windows_are_bounded(self):
        self.configure(CLEAR, CLEAR)
        self.scheduler._cleared = 3
        with self.assertRaisesRegex(RoutePause, "无法排除"):
            self.scheduler.go_to_point(0)
        self.task.rejoin_segment.assert_not_called()

    def test_stop_propagates(self):
        self.configure(CLEAR)
        self.task.loop.side_effect = TaskDisabledException("stop")
        with self.assertRaisesRegex(TaskDisabledException, "stop"):
            self.scheduler.go_to_point(0)
        self.task.rejoin_segment.assert_not_called()

    def test_combat_unwinds_before_rechecking_point(self):
        self.configure(CLEAR, CLEAR)
        self.scheduler.combat._check_in_combat = Mock(side_effect=self.trigger)
        with patch.object(self.scheduler, "_clear_site") as clear:
            clear.side_effect = lambda: self.scheduler.combat.in_combat() if clear.call_count == 1 else False
            self.assertIs(self.scheduler.on_point(0, 1), PointResult.NEXT)
            self.assertEqual(clear.call_count, 2)
        self.assertEqual(self.task.loop.call_count, 2)

    def test_interrupted_teleport_does_not_spend_retry_budget(self):
        self.configure(CLEAR, CLEAR)
        self.scheduler._start_attempts = 1
        attempts = []

        def teleport(*args):
            attempts.append(self.scheduler._start_attempts)
            if len(attempts) == 1:
                self.trigger()

        self.task.teleport_to.side_effect = teleport
        self.scheduler.go_to_start()
        self.assertEqual(attempts, [2, 2])
        self.assertEqual(self.scheduler._start_attempts, 0)

    def test_failed_mount_and_restore_pause(self):
        self.task._riding.return_value = False
        for changes in ([False], [True, False]):
            with self.subTest(changes=changes):
                self.configure(CLEAR, CLEAR)
                self.task._riding.side_effect = [False, True]
                with patch("src.route.shiny_recheck.RouteNavigationMixin._set_mounted", side_effect=changes) as mount:
                    with self.assertRaisesRegex(RoutePause, "无法排除"):
                        self.scheduler.go_to_point(0)
                    self.assertEqual(mount.call_count, len(changes))
        self.task.rejoin_segment.assert_not_called()

    def test_preview_keeps_immediate_pause(self):
        self.task.running_route_key = None
        with (
            patch("src.route.shiny_scheduler.special_kibo_badges", return_value=[FIELD]),
            self.assertRaises(RoutePause),
        ):
            self.trigger()
        self.task.loop.assert_not_called()
