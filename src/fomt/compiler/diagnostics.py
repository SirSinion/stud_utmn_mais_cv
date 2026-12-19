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
