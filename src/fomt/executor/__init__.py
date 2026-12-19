"""Исполнение событий FOMT. Состояние изолировано по ID запуска."""

from dataclasses import dataclass

from fomt.runtime.execution import CommandEvent
from settings import DEFAULTS

from .linux import LinuxDesktop


@dataclass
class _Run:
    action: str
    x: float = 0
    y: float = 0

    def accumulate(self, dx: float, dy: float) -> tuple[int, int]:
        self.x += dx
        self.y += dy
        x, y = round(self.x), round(self.y)
        self.x -= x
        self.y -= y
        return x, y


class CommandExecutor:
    def __init__(
        self, desktop=None, *, cursor_sensitivity: float = DEFAULTS.cursor_sensitivity
    ):
        self._sensitivity = cursor_sensitivity
        self.desktop = desktop if desktop is not None else LinuxDesktop()
        self._runs: dict[int, _Run] = {}
        self._held: dict[int, str] = {}

    def _release(self, execution_id):
        if execution_id in self._held:
            self.desktop.button(self._held[execution_id], False)
            del self._held[execution_id]

    def close(self):
        self._runs.clear()
        self.retry_releases()

    def retry_releases(self):
        errors = []
        for execution_id in self._held.keys() - self._runs.keys():
            try:
                self._release(execution_id)
            except OSError as exc:
                errors.append(str(exc))
        if errors:
            raise OSError("Не удалось отпустить кнопки мыши. " + ", ".join(errors))

    def execute(self, event: CommandEvent):
        key = event.execution_id
        if event.phase == "END":
            self._runs.pop(key, None)
            self._release(key)
            return
        if event.phase == "START":
            if key in self._runs:
                return
            self._runs[key] = _Run(event.action)
        elif event.phase != "UPDATE" or key not in self._runs:
            return

        run = self._runs[key]
        if run.action != event.action:
            raise ValueError("ID запуска принадлежит другой команде")
        if event.kind == "DYNAMIC" and event.phase == "START":
            return
        if event.kind in ("DISCRETE", "HOLD") and event.phase == "UPDATE":
            return
        try:
            self._apply(event, run)
        except OSError:
            # При тайм-ауте нажатие могло дойти до Sway до потери ответа.
            self._runs.pop(key, None)
            self._release(key)
            raise

    def _apply(self, event, run):
        action = event.action
        args = event.arguments
        if action in ("mouse.button", "mouse.click"):
            (button,) = args
            if button in self._held.values():
                raise OSError(f"Кнопка {button} уже удерживается")
            self._held[event.execution_id] = button
            self.desktop.button(button, True)
            if action == "mouse.click":
                self._release(event.execution_id)
        elif action in ("mouse.move", "mouse.scroll"):
            if event.motion is None:
                run.x = run.y = 0
                return
            dx, dy = event.motion.displacement
            if action == "mouse.move":
                width, height = self.desktop.size
                x, y = run.accumulate(
                    dx * width * self._sensitivity, -dy * height * self._sensitivity
                )
                if x or y:
                    self.desktop.move(x, y)
            else:
                steps, _ = run.accumulate(max(-10, min(10, dy * 20 * args[0])), 0)
                if steps:
                    self.desktop.scroll(steps)
        elif action == "audio.volume.set":
            self.desktop.volume(max(0, min(100, args[0])), relative=False)
        elif action in ("audio.volume.change", "audio.volume_up"):
            value = 5 if action == "audio.volume_up" else max(-100, min(100, args[0]))
            if value:
                self.desktop.volume(value, relative=True)
        elif action == "screen.brightness.change":
            points, _ = run.accumulate(max(-100, min(100, args[0])), 0)
            if points:
                self.desktop.brightness(points)
        elif action in ("media.play_pause", "media.next", "media.previous"):
            self.desktop.media(action)
        else:
            raise ValueError(f"Действие {action} не поддерживается")
