import argparse
import sys
from pathlib import Path

from . import compile_fomt
from .model import Diagnostic, SourceSpan


def format_diagnostic(diagnostic: Diagnostic, lines: list[str]) -> str:
    def excerpt(span: SourceSpan, title: str) -> str:
        location = f"{span.source}:{span.line}:{span.column}"
        line = lines[span.line - 1] if span.line <= len(lines) else ""
        start = len(line[: span.column - 1].expandtabs())
        end = len(line[: span.end_column - 1].expandtabs())
        marker = " " * start + "^" * max(1, end - start)
        return f"{location} {title}\n  | {line.expandtabs()}\n  | {marker}"

    parts = [excerpt(diagnostic.span, f"{diagnostic.code} {diagnostic.message}")]
    for span in diagnostic.related:
        parts.append(
            excerpt(
                span,
                "Конфликтующее правило"
                if diagnostic.code.startswith("E6")
                else "Первое объявление",
            )
        )
    for span in diagnostic.definitions:
        parts.append(excerpt(span, "Определение"))
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Проверка файла команд FOMT")
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    result = compile_fomt(text, str(path))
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
