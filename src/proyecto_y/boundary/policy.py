"""Decide si el contexto puede salir de la PC."""

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from proyecto_y.boundary import patterns
from proyecto_y.boundary.classifier import LocalClassifier
from proyecto_y.boundary.config import (
    BoundaryConfig,
    Rule,
    builtin_actions,
    regex_marked,
)
from proyecto_y.domain.messages import Message, Role, ToolResultPart, ToolUsePart
from proyecto_y.domain.streaming import CancelToken

CONFIRMATION_SECONDS = 120.0


class UserDecision(StrEnum):
    SEND = "enviar"
    LOCAL = "local"
    CANCEL = "cancelar"


@dataclass(frozen=True, slots=True)
class ConfirmationResponse:
    decision: UserDecision
    remember: bool = False


@dataclass(frozen=True, slots=True)
class ConfirmationRequest:
    destination: str
    marks: tuple[patterns.Mark, ...]
    n_messages: int
    estimated_tokens: int
    message_time: str = ""
    allows_remembering: bool = False


Confirmer = Callable[[int, ConfirmationRequest], Awaitable[ConfirmationResponse]]


class BoundaryPolicy:
    def __init__(self, config: BoundaryConfig, classifier: LocalClassifier | None) -> None:
        self._config = config
        self._classifier = classifier
        self._actions = builtin_actions(config)
        self._regex = regex_marked(config)

    @property
    def mode(self) -> str:
        return self._config.mode

    @property
    def rules(self) -> tuple[Rule, ...]:
        return self._config.rules

    def remember_kind(self, kind: str) -> None:
        if kind not in patterns.BUILTIN_TYPES:
            raise ValueError(f"solo se recuerdan los tipos integrados, no {kind!r}")
        self._actions[kind] = "denegar"

    async def evaluate(
        self, messages: Sequence[Message], cancel: CancelToken | None = None
    ) -> tuple[patterns.Mark, ...]:
        marks: list[patterns.Mark] = []
        for index, message in enumerate(messages):
            mark_index = -1 if message.role is Role.SYSTEM else index
            for text in _outgoing_texts(message):
                marks.extend(self._set_mark(text, mark_index))
        if marks:
            return tuple(marks)

        if self._classifier is None:
            return (_down("no hay modelo local con el que clasificar"),)
        for index, message in enumerate(messages):
            if message.role is Role.SYSTEM:
                continue
            verdict = await self._classifier.classify(message, cancel)
            if verdict is None:
                return (*marks, _down("el clasificador local no respondio", index))
            if verdict.marking:
                marks.append(
                    patterns.Mark(
                        kind="clasificador",
                        hidden_datum="",
                        excerpt="",
                        reason=verdict.reason or "el clasificador local lo marco",
                        message_index=index,
                    )
                )
        return tuple(marks)

    def _set_mark(self, text: str, index: int) -> list[patterns.Mark]:
        marks: list[patterns.Mark] = []

        mark_by_regex: list[tuple[str, str, str, int, int]] = []
        regex_spans: list[tuple[int, int]] = []
        for name, pattern, action in self._regex:
            first: tuple[int, int] | None = None
            for found in pattern.finditer(text):
                regex_spans.append((found.start(), found.end()))
                if first is None:
                    first = (found.start(), found.end())
                    mark_by_regex.append((name, action, found.group(0), *first))

        located = patterns.findings(text)
        builtin_spans = [(beginning, end) for _, beginning, end, _ in located]

        marks.extend(
            patterns.detect_builtin(
                text,
                message_index=index,
                conversation_actions=self._actions,
                additional_spans=regex_spans,
                precomputed_findings=located,
            )
        )

        for name, action, group, s, e in mark_by_regex:
            others = [
                *builtin_spans,
                *(sp for sp in regex_spans if sp != (s, e)),
            ]
            marks.append(
                patterns.Mark(
                    kind=f"regex:{name}",
                    hidden_datum=patterns.cover(group),
                    excerpt=patterns.excerpt(text, s, e, others),
                    reason=f"regex propia «{name}»",
                    action=action,
                    message_index=index,
                )
            )
        return marks


def _outgoing_texts(message: Message) -> list[str]:
    texts = [message.plain_text()]
    for part in message.content:
        if isinstance(part, ToolResultPart):
            texts.append(part.content)
        elif isinstance(part, ToolUsePart):
            texts.append(json.dumps(part.input, ensure_ascii=False))
    return [text for text in texts if text]


def _down(reason: str, index: int = -1) -> patterns.Mark:
    return patterns.Mark(
        kind="clasificador_caido",
        hidden_datum="",
        excerpt="",
        reason=reason,
        message_index=index,
    )
