"""Связь потока кадров с Runtime. Исполнение команд включается явно."""

import sys
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns

from fomt.compiler import compile_fomt
from fomt.compiler.diagnostics import format_diagnostic
from fomt.executor import CommandExecutor
from fomt.runtime.gesture_matcher import RecognitionProfile
from fomt.runtime.machine import Runtime
from settings import Settings


DEFAULT_COMMANDS = Path(__file__).resolve().parents[2] / "doc/commands.fomt"


class RuntimeSession:
    def __init__(
        self,
        path: Path = DEFAULT_COMMANDS,
        *,
        execute: bool = False,
        settings: Settings | None = None,
    ):
        self.settings = settings or Settings.load()
        self.profile = RecognitionProfile.from_settings(self.settings)
        text = path.read_text(encoding="utf-8-sig")
        result = compile_fomt(text, str(path), profile=self.profile)
        lines = text.splitlines()
        for diagnostic in result.diagnostics:
            print(format_diagnostic(diagnostic, lines), file=sys.stderr)
        if result.program is None:
            raise ValueError(f"Ошибка компиляции {path}")
        self.runtime = Runtime(result.program)
        self._executor = (
            CommandExecutor(cursor_sensitivity=self.settings.cursor_sensitivity)
            if execute
            else None
        )
        self._error = ""
        self._error_until = 0
        self._stop = Event()
        self._lock = Lock()
        self._watchdog = Thread(target=self._watch, daemon=True)
        self._last_event = ""
        self._visible_until = 0

    def _record(self, events):
        for event in events:
            if self._executor is not None:
                try:
                    self._executor.execute(event)
                except OSError as exc:
                    self._error = f"ERROR {event.action} (line {event.rule_line})"
                    self._error_until = event.timestamp_ms + 2500
                    print(f"{self._error}: {exc}", file=sys.stderr, flush=True)
            args = ", ".join(
                f"{a:.2f}" if isinstance(a, float) else a for a in event.arguments
            )
            self._last_event = f"{event.phase} {event.action}({args})"
            self._visible_until = event.timestamp_ms + 1000
            if event.phase != "UPDATE":
                print(f"FOMT #{event.execution_id} {self._last_event}", flush=True)

    def update(self, timestamp_ms, features):
        with self._lock:
            runtime = self.runtime
            self._record(runtime.update(timestamp_ms, features))
            mode = "LIVE" if self._executor is not None else "PREVIEW"
            status = f"{mode}  {runtime.state}  {runtime.context}"
            if runtime.track_id is not None:
                status += f"  #{runtime.track_id}"
            if runtime.active_actions:
                status += "  " + " + ".join(runtime.active_actions)
            if timestamp_ms < self._error_until:
                return status, self._error
            return (
                status,
                self._last_event if timestamp_ms < self._visible_until else "",
            )

    def _watch(self):
        retry_at = 0
        while not self._stop.wait(0.025):
            with self._lock:
                now = monotonic_ns() // 1_000_000
                self._record(self.runtime.tick(now))
                if self._executor is not None and now >= retry_at:
                    try:
                        self._executor.retry_releases()
                    except OSError as exc:
                        print(exc, file=sys.stderr, flush=True)
                        retry_at = now + 1000

    def __enter__(self):
        self._watchdog.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._watchdog.join()
        try:
            self._record(self.runtime.stop(monotonic_ns() // 1_000_000))
        finally:
            if self._executor is not None:
                self._executor.close()
