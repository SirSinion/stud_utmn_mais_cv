"""Построчный разбор. Позиции начинаются с единицы, конец не включён."""

import re
from typing import NamedTuple

from .model import Diagnostic, SourceSpan

NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_TOKEN = re.compile(
    rf"{NAME.pattern}|{NUMBER.pattern}|=>|\.\.|<=|>=|[][(){{}}@,.=:~*!+&|<>-]|(?P<invalid>\S)"
)


class Token(NamedTuple):
    text: str
    span: SourceSpan


class CompileError(Exception):
    def __init__(self, code, message, span, related=()):
        self.diagnostic = Diagnostic(code, message, span, related)


def tokenize(line: str, source: str, number: int) -> list[Token]:
    code = line.partition("#")[0].rstrip()
    tokens = []
    for match in _TOKEN.finditer(code):
        span = SourceSpan(source, number, match.start() + 1, match.end() + 1)
        text = match[0]
        if match.lastgroup == "invalid":
            raise CompileError("E101", f"Недопустимый символ {text!r}", span)
        tokens.append(Token(text, span))
    end = len(code) + 1
    tokens.append(Token("", SourceSpan(source, number, end, end)))
    return tokens
