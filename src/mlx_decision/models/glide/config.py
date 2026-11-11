"""GLiDE's decision config: the prompt format it names and its midloop.

The midloop (``midloop`` in ``decision_config.json``, the 9B's) runs blocks
of middle layers more than once in the one pass, each pass a damped Euler
step. Only the parameter-free form the published models use is known here;
anything else is refused, naming the setting.
"""

import json
from dataclasses import dataclass
from pathlib import Path

PROMPT_FORMAT = "quick-empty-think-medium-v1"
# ``a`` and ``b`` name one block when ``blocks`` is missing; ``gamma`` is
# written but has no part in the step.
MIDLOOP_KEYS = frozenset(
    {"strategy", "conv", "blocks", "passes", "n_gate", "n_lora", "gamma", "a", "b"}
)


@dataclass(frozen=True)
class Midloop:
    """Blocks of layers (first and last index, inclusive), in order, and how
    many passes each runs (1: the plain pass)."""

    blocks: tuple[tuple[int, int], ...]
    passes: int


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def read_midloop(config: dict, layers: int | None = None) -> Midloop | None:
    """The midloop of a decision config, None without one; ``layers`` (the
    backbone's count) bounds the blocks. Raises ValueError naming what is
    not supported."""
    midloop = config.get("midloop")
    if midloop is None:
        return None
    if not isinstance(midloop, dict):
        raise ValueError("the midloop is not a JSON object")
    unknown = sorted(set(midloop) - MIDLOOP_KEYS)
    if unknown:
        raise ValueError(f"the midloop has settings no family here applies ({', '.join(unknown)})")
    strategy = midloop.get("strategy", "euler")
    if strategy != "euler":
        raise ValueError(f"the midloop strategy {strategy!r} is not supported (only 'euler')")
    conv = midloop.get("conv", "A")
    if conv != "A":
        raise ValueError(f"the midloop conv {conv!r} is not supported (only 'A')")
    for name in ("n_gate", "n_lora"):
        value = midloop.get(name) or 0
        if value != 0:
            raise ValueError(
                f"a midloop with parameters ({name} {value}) is not supported, only the "
                "parameter-free one"
            )
    gamma = midloop.get("gamma", 1)
    if gamma != 1 or isinstance(gamma, bool):
        raise ValueError(f"the midloop gamma {gamma!r} is not supported (only 1)")
    passes = midloop.get("passes") or 1
    if not _whole(passes) or passes < 1:
        raise ValueError("the midloop's passes must be a whole number of at least 1")
    blocks = midloop.get("blocks")
    if blocks is None:
        blocks = [[midloop.get("a"), midloop.get("b")]]
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("the midloop's blocks must be a list of [first, last] layers")
    pairs = []
    for block in blocks:
        if (
            not isinstance(block, list)
            or len(block) != 2
            or not all(_whole(i) for i in block)
            or not 0 <= block[0] <= block[1]
        ):
            raise ValueError(f"the midloop block {block!r} is not a [first, last] pair of layers")
        pairs.append((block[0], block[1]))
    pairs.sort(key=lambda pair: pair[1])
    for before, after in zip(pairs, pairs[1:], strict=False):
        if after[0] <= before[1]:
            raise ValueError(f"the midloop blocks {list(before)} and {list(after)} overlap")
    if layers is not None and pairs[-1][1] >= layers:
        raise ValueError(f"the midloop block {list(pairs[-1])} goes past the last layer")
    return Midloop(tuple(pairs), passes)


def layer_count(path: Path) -> int:
    """The backbone's layer count from ``config.json`` (flat or under ``text_config``)."""
    config = json.loads((path / "config.json").read_text())
    return config.get("text_config", config)["num_hidden_layers"]
