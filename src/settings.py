"""Настройки камеры и FOMT. Файл читается один раз при запуске приложения."""

import tomllib
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"


@dataclass(frozen=True, slots=True)
class Settings:
    window_ms: int
    motion_speed: float
    scale_speed: float
    angular_speed: float
    cursor_sensitivity: float

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "Settings":
        try:
            values = tomllib.loads(path.read_text(encoding="utf-8-sig"))
            keys = {field.name for field in fields(cls)}
            if extra := values.keys() - keys:
                raise ValueError(f"Неизвестный параметр {min(extra)}")
            for key in sorted(keys):
                if key not in values:
                    raise ValueError(f"Отсутствует параметр {key}")
                value = values[key]
                if key == "window_ms" and type(value) is not int:
                    raise ValueError("window_ms должен быть целым числом")
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    raise ValueError(f"{key} должен быть конечным положительным числом")
            return cls(**values)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc


# Базовый профиль для использования компонентов без запуска камеры.
DEFAULTS = Settings(
    window_ms=10,
    motion_speed=0.24,
    scale_speed=1.30,
    angular_speed=1.6,
    cursor_sensitivity=2.0,
)
