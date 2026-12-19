"""Адаптер рабочего стола Sway, PipeWire, brightnessctl и MPRIS."""

import json
import subprocess
from functools import cached_property


_BUTTON = {"left": "button1", "middle": "button2", "right": "button3"}
_MPRIS_PATH = "/org/mpris/MediaPlayer2"
_PLAYER = "org.mpris.MediaPlayer2.Player"
_METHOD = {
    "media.play_pause": "PlayPause",
    "media.next": "Next",
    "media.previous": "Previous",
}


def _run(*args: str) -> str:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=0.2)
    except subprocess.TimeoutExpired as exc:
        raise OSError(f"{args[0]} не отвечает") from exc
    if result.returncode:
        reason = (
            result.stderr.strip() or result.stdout.strip() or f"код {result.returncode}"
        )
        raise OSError(f"{args[0]}: {reason}")
    return result.stdout.strip()


class LinuxDesktop:
    @cached_property
    def size(self) -> tuple[int, int]:
        try:
            outputs = json.loads(_run("swaymsg", "-r", "-t", "get_outputs"))
            active = [o for o in outputs if o["active"]]
            rect = next((o for o in active if o.get("focused")), active[0])["rect"]
            return int(rect["width"]), int(rect["height"])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise OSError("Не удалось определить размер экрана Sway") from exc

    def move(self, dx: int, dy: int):
        _run("swaymsg", "-q", f"seat - cursor move {dx} {dy}")

    def button(self, name: str, pressed: bool):
        mode = "press" if pressed else "release"
        _run("swaymsg", "-q", f"seat - cursor {mode} {_BUTTON[name]}")

    def scroll(self, steps: int):
        # Для осей колеса Sway создаёт полное событие на каждую команду press.
        button = "button4" if steps > 0 else "button5"
        _run("swaymsg", "-q", "; ".join([f"seat - cursor press {button}"] * abs(steps)))

    def volume(self, percent: float, *, relative: bool):
        sign = ("+" if percent > 0 else "-") if relative else ""
        _run(
            "wpctl",
            "set-volume",
            "--limit",
            "1.0",
            "@DEFAULT_AUDIO_SINK@",
            f"{abs(percent):.4f}%{sign}",
        )

    def brightness(self, points: int):
        delta = f"+{points}%" if points > 0 else f"{-points}%-"
        _run("brightnessctl", "-q", "-c", "backlight", "set", delta)

    def media(self, action: str):
        players = _run("busctl", "--user", "--no-pager", "--no-legend", "list")
        selected = None
        best = -1
        for line in players.splitlines():
            if not line.startswith("org.mpris.MediaPlayer2."):
                continue
            name = line.split()[0]
            try:
                status = _run(
                    "busctl",
                    "--user",
                    "get-property",
                    name,
                    _MPRIS_PATH,
                    _PLAYER,
                    "PlaybackStatus",
                )
            except OSError:
                continue
            rank = {'s "Playing"': 2, 's "Paused"': 1, 's "Stopped"': 0}.get(status, -1)
            if rank > best:
                selected, best = name, rank
            if best == 2:
                break
        if selected is None:
            raise OSError("Нет доступного проигрывателя MPRIS")
        _run(
            "busctl", "--user", "call", selected, _MPRIS_PATH, _PLAYER, _METHOD[action]
        )
