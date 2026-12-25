"""Estima tokens, siempre por lo alto."""

from collections.abc import Sequence

from proyecto_y.domain.messages import (
    ImagePart,
    Message,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)

CHARS_PER_TOKEN = 2.0

DENSE_CHARS_PER_TOKEN = 1.2

DENSITY_THRESHOLD = 12

OVERHEAD_PER_MESSAGE = 8

OVERHEAD_PER_REQUEST = 8

TOKENS_PER_IMAGE = 1600

IMAGE_SPANS: tuple[tuple[int, int], ...] = ((64_000, 400), (512_000, 1100))


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    separators = text.count(" ") + text.count("\n") + text.count("\t")
    dense = separators * DENSITY_THRESHOLD < len(text)
    divider = DENSE_CHARS_PER_TOKEN if dense else CHARS_PER_TOKEN
    return int(len(text) / divider) + 1


def _image_tokens(data: bytes) -> int:
    for boundary_limit, tokens in IMAGE_SPANS:
        if len(data) < boundary_limit:
            return tokens
    return TOKENS_PER_IMAGE


def estimate_tokens(messages: Sequence[Message]) -> int:
    total = OVERHEAD_PER_REQUEST
    for message in messages:
        total += OVERHEAD_PER_MESSAGE
        for part in message.content:
            match part:
                case TextPart():
                    total += estimate_text_tokens(part.text)
                case ImagePart():
                    total += _image_tokens(part.data)
                case ToolUsePart():
                    total += estimate_text_tokens(part.name + str(part.input))
                case ToolResultPart():
                    total += estimate_text_tokens(part.content)
    return total
