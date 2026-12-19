"""Связь потока кадров с Runtime. Пока события доступны в диагностике."""

import sys
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns

from fomt.compiler import compile_fomt
from fomt.compiler.diagnostics import format_diagnostic
from fomt.runtime.machine import Runtime


DEFAULT_COMMANDS = Path(__file__).resolve().parents[2] / "doc/commands.fomt"


class RuntimeSession:
    def __init__(self, path: Path = DEFAULT_COMMANDS):
        text = path.read_text(encoding="utf-8-sig")
        result = compile_fomt(text, str(path))
        lines = text.splitlines()
        for diagnostic in result.diagnostics:
            print(format_diagnostic(diagnostic, lines), file=sys.stderr)
        if result.program is None:
            raise ValueError(f"Ошибка компиляции {path}")
        self.runtime = Runtime(result.program)
        self._stop = Event()
        self._lock = Lock()
        self._watchdog = Thread(target=self._watch, daemon=True)
        self._last_event = ""
        self._visible_until = 0

    def _record(self, events):
        for event in events:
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
            status = f"{runtime.state}  {runtime.context}"
            if runtime.track_id is not None:
                status += f"  #{runtime.track_id}"
            if runtime.active_actions:
                status += "  " + " + ".join(runtime.active_actions)
            return (
                status,
                self._last_event if timestamp_ms < self._visible_until else "",
            )

    def _watch(self):
        while not self._stop.wait(0.025):
            with self._lock:
                self._record(self.runtime.tick(monotonic_ns() // 1_000_000))

    def __enter__(self):
        self._watchdog.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._watchdog.join()
        self._record(self.runtime.stop(monotonic_ns() // 1_000_000))
