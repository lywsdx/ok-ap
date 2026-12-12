"""Optional two-pass badge verification for shiny route meta.py files."""

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.config import config as app_config
from src.image.kibo_hunt import draw_shiny_badges, special_kibo_badges
from src.route.base_scheduler import RoutePause
from src.route.navigation import RouteInputReleaseError, RouteNavigationMixin, party_and_minimap_visible
from src.route.shiny_scheduler import ShinyScheduler


class _Suspect(TaskDisabledException):
    """Unwind held inputs and combat without triggering generic navigation retries."""

    def __init__(self, frame, badges):
        super().__init__("special kibo badge")
        self.frame = frame.copy()
        self.source = frame
        self.badges = badges


class RecheckShinyScheduler(ShinyScheduler):
    """Opt in per route. Only resume a known action after two clean observations."""

    def __init__(self, task, route):
        super().__init__(task, route)
        self._watching_action = False
        self._reviewing = False
        self._changing_mount = False
        self._evidence = None
        self._cleared = 0

    def on_frame(self, frame):
        if self._reviewing:
            # Mount changes also fetch frames, outside the two observation windows.
            if self._changing_mount and (badges := tuple(special_kibo_badges(frame))):
                self._evidence = frame.copy(), badges
            return
        if not self._watching_action or not self.task.running_route_key:
            return super().on_frame(frame)
        if badges := tuple(special_kibo_badges(frame)):
            raise _Suspect(frame, badges)

    def go_to_start(self, subroute=0):
        self._retry_action(super().go_to_start, subroute)

    def go_to_point(self, index, *, rejoin=False):
        self._retry_action(super().go_to_point, index, rejoin=rejoin)

    def on_point(self, index, lap):
        return self._retry_action(super().on_point, index, lap)

    def _retry_action(self, action, *args, **kwargs):
        while True:
            start_attempts = self._start_attempts
            self._watching_action = True
            try:
                return action(*args, **kwargs)
            except _Suspect as suspect:
                # An interrupted teleport did not fail. Preserve the existing retry budget.
                self._start_attempts = start_attempts
                self._verify(suspect)
                if "rejoin" in kwargs:
                    kwargs["rejoin"] = True
            finally:
                self._watching_action = False

    def _mount(self, original: bool | None = None):
        self._changing_mount = True
        try:
            if not self.task._can_drive():
                raise RuntimeError("focus lost")
            riding = self.task._riding(self.task.next_frame())
            if riding is None or (original is not None and not riding):
                raise RuntimeError("mount state unknown or lost")
            desired = True if original is None else original
            # Cloud route navigation additionally requests takeoff. Stay in place here.
            if riding != desired and not RouteNavigationMixin._set_mounted(self.task, desired):
                raise RuntimeError("mount change failed")
            return riding
        finally:
            self._changing_mount = False

    def _observe(self, previous, *, minimap_only=False):
        start = last = last_map = self.task.active_time()
        samples = hits = 0
        first_hit = None
        map_gap = False
        for frame in self.task.loop(time_out=5, raise_if_time_out=False):
            now = self.task.active_time()
            if now > start + 5:
                break
            if frame is None or not frame.size or now > last + 1:
                raise RuntimeError("capture stalled")
            if frame is previous:
                continue
            previous = frame
            samples += 1
            last = now
            if minimap_only:
                map_gap |= now > last_map + 1
                if party_and_minimap_visible(frame):
                    last_map = now
            badges = tuple(special_kibo_badges(frame))
            if not badges:
                continue
            self._evidence = frame.copy(), badges
            if minimap_only and not any(b.on_minimap for b in badges):
                continue
            hits += 1
            if first_hit is None:
                first_hit = now
            if hits >= 3 and now >= first_hit + 0.6:
                return True
        if samples < 3 or last + 1 < start + 5 or (minimap_only and (map_gap or last_map + 1 < start + 5)):
            raise RuntimeError("incomplete badge observation")
        return False

    def _verify(self, suspect):
        self._reviewing = True
        try:
            self.combat.reset_combat_state("checking special kibo")
            confirmed = self._observe(suspect.source)
            if not confirmed:
                original = self._mount()
                confirmed = self._observe(None, minimap_only=True)
                if self._evidence is None:
                    self._cleared += 1
                    if self._cleared <= 3:
                        self._mount(original)
                        if self._evidence is None and self.task._can_drive():
                            return
        except (TaskDisabledException, FinishedException, RouteInputReleaseError):
            raise
        except Exception as exc:
            # Capture errors must not reach ShinyScheduler._retry_route and restart combat.
            self.task.logger.warning(f"Badge verification failed: {exc}")
            confirmed = False
        finally:
            frame, badges = self._evidence or (suspect.frame, suspect.badges)
            self._evidence = None
            self._reviewing = False

        message = (
            self.task.tr("发现闪光奇波！已停止操作，请前往捕捉。")
            if confirmed
            else self.task.tr("无法排除闪光奇波，已暂停，请检查画面。")
        )
        annotated = app_config["screenshot_processor"](draw_shiny_badges(frame, badges))
        raise RoutePause(message, frame, notification_frame=annotated)
