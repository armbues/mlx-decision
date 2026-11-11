"""Render one question into the prompt GLiDE's decoders read.

Written from the prompts the releases produce (their text and token ids on
the parity set), not from their code. One sequence per question: a user
turn with the state as context, the question and its options under
letter codes, then the assistant turn with an empty thought and the
opening of the answer, ``Answer: (``. The answer is read at that last
token. The chat template's output is written out here, with thinking on.
"""

import json

from ...errors import DecisionError
from ...types import Choice, Noul, Score

CLOSING_LINE = "Think it through briefly, then answer with the option letter only."
ANSWER = "<think>\n\n</think>\n\nAnswer: ("
NOUL_DEFAULTS = {"true": "Yes", "false": "No"}


def describe(value: object) -> str:
    """A state or choice description: strings verbatim, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _instructions(value: object) -> str:
    """No instructions show as nothing; an object as one ``key: value`` line per entry."""
    if value is None:
        return ""
    if isinstance(value, dict):
        return "\n".join(f"{key}: {describe(item)}" for key, item in value.items())
    return describe(value)


def options(question: Noul | Choice | Score) -> tuple[list[str], list[str]]:
    """Option ids (as in the answer) and the text the prompt lists for each.

    A choice's descriptions are written as states are; noul criteria and
    score levels that are not strings as Python writes them.
    """
    if isinstance(question, Choice):
        keys = list(question.criteria)
        return keys, [
            key if value is None else describe(value) for key, value in question.criteria.items()
        ]
    if isinstance(question, Score):
        return [str(i) for i in range(len(question.criteria))], [
            str(level) for level in question.criteria
        ]
    criteria = question.criteria or {}
    # An empty or missing description falls back to Yes / No.
    keys = list(NOUL_DEFAULTS)
    return keys, [str(criteria.get(key) or NOUL_DEFAULTS[key]) for key in keys]


def render(
    state: object,
    question: Noul | Choice | Score,
    codes: list[str],
    images: int = 0,
    where: str = "question",
) -> str:
    """The prompt text for one question, ready to tokenize (no special tokens added)."""
    keys, texts = options(question)
    if len(keys) > len(codes):
        raise DecisionError(
            f"this model answers questions with at most {len(codes)} options",
            param=f"{where}.criteria",
        )
    # An option whose text is its id is listed by the id alone.
    lines = [
        f"({code}) {key}" if text == key else f"({code}) {key}: {text}"
        for code, key, text in zip(codes, keys, texts, strict=False)
    ]
    user = (
        f"Context:\n{describe(state)}\n\n"
        f"Question: {_instructions(question.instructions)}\n\n"
        "Options:\n" + "\n".join(lines)
    ).rstrip()
    return f"<|im_start|>user\n{user}\n\n{CLOSING_LINE}<|im_end|>\n<|im_start|>assistant\n{ANSWER}"
