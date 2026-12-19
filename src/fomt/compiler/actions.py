"""Сигнатуры действий прототипа. Исполнители ОС компилятору не нужны."""

from dataclasses import dataclass
from types import MappingProxyType

from .model import Command, Measurement


@dataclass(frozen=True)
class ActionDescriptor:
    kinds: tuple[str, ...]
    resources: tuple[str, ...]
    parameters: tuple[str, ...] = ()
    buttons: tuple[str, ...] = ()

    def bind(self, name, kind, arguments, repeat_ms) -> Command:
        if kind not in self.kinds:
            raise ValueError(f"{name} не поддерживает {kind}")
        values = {}
        for index, (key, value) in enumerate(arguments):
            if key is None:
                if index >= len(self.parameters):
                    raise ValueError(f"Лишний аргумент {name}")
                key = self.parameters[index]
            if key not in self.parameters or key in values:
                raise ValueError(f"Неизвестный или повторный аргумент {key} у {name}")
            if key == "button" and self.buttons:
                if value not in self.buttons:
                    raise ValueError(f"Неизвестная кнопка мыши {value}")
            elif isinstance(value, str):
                raise ValueError(f"Для {key} требуется число или измерение")
            if isinstance(value, Measurement) and value.delta and kind != "DYNAMIC":
                raise ValueError("delta доступна только в DYNAMIC")
            values[key] = value
        for key in self.parameters:
            if key not in values:
                raise ValueError(f"Для {name} нужен аргумент {key}")
        resources = frozenset(resource.format(**values) for resource in self.resources)
        return Command(
            kind,
            name,
            tuple(values[key] for key in self.parameters),
            resources,
            repeat_ms,
        )


_BUTTONS = ("left", "right", "middle")
_ONCE = ("DISCRETE", "REPEAT")
_LEVEL = ("DYNAMIC", *_ONCE)
ACTIONS = MappingProxyType(
    {
        "mouse.move": ActionDescriptor(("DYNAMIC",), ("mouse.position",)),
        "mouse.button": ActionDescriptor(
            ("HOLD",), ("mouse.button.{button}",), ("button",), _BUTTONS
        ),
        "mouse.click": ActionDescriptor(
            _ONCE, ("mouse.button.{button}",), ("button",), _BUTTONS
        ),
        "mouse.scroll": ActionDescriptor(
            ("DYNAMIC",), ("mouse.scroll",), ("sensitivity",)
        ),
        "audio.volume_up": ActionDescriptor(_ONCE, ("audio.volume",)),
        "audio.volume.set": ActionDescriptor(_LEVEL, ("audio.volume",), ("value",)),
        "audio.volume.change": ActionDescriptor(_LEVEL, ("audio.volume",), ("value",)),
        "screen.brightness.change": ActionDescriptor(
            _LEVEL, ("screen.brightness",), ("value",)
        ),
        **{
            f"media.{action}": ActionDescriptor(_ONCE, ("media.playback",))
            for action in ("play_pause", "next", "previous")
        },
    }
)
