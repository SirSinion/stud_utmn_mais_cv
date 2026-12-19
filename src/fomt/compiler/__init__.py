"""Компиляция FOMT без камеры и исполнителей ОС."""

from types import MappingProxyType
from typing import Mapping

from fomt.runtime.gesture_matcher import RecognitionProfile

from .actions import ACTIONS, ActionDescriptor
from .analysis import alternatives, analyze
from .lexer import CompileError, tokenize
from .model import (
    CompilationResult,
    Context,
    Diagnostic,
    FOMTProgram,
    Gesture,
    SourceSpan,
)
from .parser import Parser


def compile_fomt(
    text: str,
    source: str = "<input>",
    *,
    actions: Mapping[str, ActionDescriptor] = ACTIONS,
    profile: RecognitionProfile = RecognitionProfile(),
) -> CompilationResult:
    diagnostics = []
    names = {}
    contexts = {}
    header = None
    rules = []
    for line_number, line in enumerate(text.splitlines(), 1):
        try:
            tokens = tokenize(line, source, line_number)
            if not tokens[0].text:
                continue
            parser = Parser(tokens, names, actions)
            if header is not None:
                if parser.accept("}"):
                    parser.finish()
                    name, mode, timeout, span = header
                    if name in contexts:
                        diagnostics.append(
                            Diagnostic(
                                "E303",
                                f"Повторный контекст {name}",
                                span,
                                (contexts[name].span,),
                            )
                        )
                    else:
                        contexts[name] = Context(
                            name, mode, timeout, tuple(rules), span
                        )
                    header = None
                    rules = []
                else:
                    rule = parser.rule()
                    if not alternatives(rule.gesture.fingers, profile):
                        parser.error("Невыполнимое условие F", "E508", tokens[0])
                    rules.append(rule)
            elif parser.accept("let"):
                if contexts:
                    parser.error("Объявления let должны идти до контекстов")
                name = parser.name()
                if name in names:
                    raise CompileError(
                        "E303",
                        f"Повторное имя {name}",
                        parser.span,
                        (names[name][1][0],),
                    )
                parser.take("=")
                value = (
                    parser.gesture() if parser.current.text == "[" else parser.fingers()
                )
                parser.finish()
                if not alternatives(
                    value.fingers if isinstance(value, Gesture) else value, profile
                ):
                    parser.error("Невыполнимое условие F", "E508", tokens[0])
                names[name] = value, (parser.span, *parser.definitions)
            else:
                header = (*parser.context(), parser.span)
        except CompileError as exc:
            diagnostics.append(exc.diagnostic)
        except RecursionError:
            diagnostics.append(
                Diagnostic("E202", "Слишком глубокая вложенность условий", parser.span)
            )
    if header is not None:
        diagnostics.append(
            Diagnostic("E203", "Не закрыт контекст " + header[0], header[3])
        )
    if not diagnostics:
        diagnostics.extend(analyze(contexts, profile, SourceSpan(source, 1, 1, 1)))
    program = None
    if not any(d.level == "ERROR" for d in diagnostics):
        program = FOMTProgram(MappingProxyType(contexts), profile)
    return CompilationResult(program, tuple(diagnostics))
