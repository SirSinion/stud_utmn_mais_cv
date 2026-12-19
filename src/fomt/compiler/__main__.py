import argparse
import sys
from pathlib import Path

from fomt.runtime.gesture_matcher import RecognitionProfile
from settings import Settings

from . import compile_fomt
from .diagnostics import format_diagnostic


def main():
    parser = argparse.ArgumentParser(description="Проверка файла команд FOMT")
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file
    try:
        text = path.read_text(encoding="utf-8-sig")
        profile = RecognitionProfile.from_settings(Settings.load())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    result = compile_fomt(text, str(path), profile=profile)
    lines = text.splitlines()
    for diagnostic in result.diagnostics:
        print(format_diagnostic(diagnostic, lines), file=sys.stderr)
    if result.program is None:
        return 1
    contexts = result.program.contexts
    print(
        f"FOMT {result.program.version} · Контекстов {len(contexts)}, правил {sum(len(c.rules) for c in contexts.values())}"
    )
    for context in contexts.values():
        for specific, general in context.priorities:
            high, low = context.rules[specific], context.rules[general]
            print(
                f"{context.name} · правило строки {high.span.line} точнее правила строки {low.span.line}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
