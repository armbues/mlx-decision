"""The readout shared by the families that answer from the last hidden state.

pplx, d3, GLiDE, Base Labs, Nemotron, H2O and d1 read a question's answer from the hidden
state at its last token: one row per scored token (H2O: the option labels'
rows of the tied embeddings; Base Labs: the answer codes' rows of the LM
head, or of the tied embeddings without a stored head; d1: the rows of
the tokens that stand for each option; pplx and d3: their readout's
rows), the best token's logit per option, divided by a temperature
and normalized. ``Features`` hold what goes in, so a readout can be fitted
without running the model again, and a fitted ``Readout`` (rows and a bias
per option) can stand in for the release's rows:

    p = softmax(max over each option's rows (rows @ hidden) / temperature + bias)
"""

from dataclasses import dataclass

import mlx.core as mx


@dataclass
class Features:
    """What a question's readout reads: ``hidden`` (float32, ``[width]``),
    ``rows`` (float32, ``[tokens, width]``), each option's rows in ``groups``
    (indices into ``rows``), the family's temperature for the question and
    whether the request was cut to fit the input limit."""

    option_ids: list[str]
    hidden: mx.array
    rows: mx.array
    groups: list[list[int]]
    temperature: float
    truncated: bool = False


@dataclass
class Readout:
    """Fitted rows (laid out like the features' rows) and one bias per option,
    used for a question with the same options."""

    option_ids: list[str]
    rows: mx.array
    bias: mx.array


def singletons(count: int) -> list[list[int]]:
    """Groups of one row per option, in order."""
    return [[index] for index in range(count)]


def option_logits(features: Features, readout: Readout | None = None) -> mx.array:
    """Each option's logit, temperature and bias applied (bias only with ``readout``)."""
    rows, bias = features.rows, None
    if readout is not None:
        if readout.option_ids != features.option_ids:
            raise ValueError("the readout is for other options")
        if readout.rows.shape != rows.shape or readout.bias.shape != (len(features.groups),):
            raise ValueError(
                f"the readout's rows {readout.rows.shape} and bias {readout.bias.shape} do "
                f"not fit {rows.shape} and {len(features.groups)} options"
            )
        rows, bias = readout.rows, readout.bias
    return group_logits(rows, features.hidden, features.groups, features.temperature, bias)


def group_logits(
    rows: mx.array,
    hidden: mx.array,
    groups: list[list[int]],
    temperature: float,
    bias: mx.array | None = None,
) -> mx.array:
    """Each option's logit from ``rows`` and ``hidden`` (``[width]``, or ``[n, width]``
    for a batch, giving ``[n, options]``): the best row of each option's group,
    divided by ``temperature``, plus ``bias``."""
    batch = hidden.ndim == 2
    logits = rows @ (hidden.T if batch else hidden)
    if groups != singletons(len(groups)):
        # Each group padded with its own first row, which leaves its maximum alone.
        width = max(len(group) for group in groups)
        index = [group + [group[0]] * (width - len(group)) for group in groups]
        logits = logits[mx.array(index)].max(axis=1)
    if batch:
        logits = logits.T
    logits = logits / temperature
    return logits if bias is None else logits + bias


def read_out(features: Features, readout: Readout | None = None) -> list[float]:
    """The options' probabilities, from the release's rows or ``readout``'s."""
    values = mx.softmax(option_logits(features, readout))
    mx.eval(values)
    return values.tolist()


def pick(readouts: dict[str, Readout] | None, question_id: str, option_ids: list[str]):
    """The readout for a question, if there is one for its options.

    A fitted folder names a readout's options in the question's order (a
    noul's true, false), while its rows and biases are in the family's order
    (pplx and d3 read a noul false, true), as they were fitted: the same
    options in another order are that readout, named in the family's order."""
    readout = (readouts or {}).get(question_id)
    if readout is None or sorted(readout.option_ids) != sorted(option_ids):
        return None
    if readout.option_ids == option_ids:
        return readout
    return Readout(list(option_ids), readout.rows, readout.bias)
