# Copyright 2026 H2O.ai, Inc. (the H2O-Lightning authors).
# Portions copyright (c) 2026 Nood Co (github.com/blockbrain-ai) and contributors.
#
# Ported from H2O-Lightning-4B (https://huggingface.co/h2oai/h2o-lightning-4b,
# revision 0035e3cf8c9945d227c49a55e5eef725090cd0e5, tag v2.0.6), file
# reserved_control_escape.py: CONTROL_SPELLINGS and quote_controls; file
# h2o_lightning_shim.py: quote_untrusted, render_state, render_instructions, criterion_text,
# options_of, user_turn, chat_messages and chat_text; option_buckets and
# bucket_t; letter_logprobs, wide_logprobs, probabilities, commit_noul and
# format_answer; truncate_state, image_state_tokens and state_cap; and the default path of
# Shim.decide_questions (reread_twice in its trained layout with
# average_reads, the image re-read with merge_reread and image_reread_pair,
# apply_calhead, idk_option and abstain_answer, commit_floor_last,
# common_prefix_len), under the Apache License 2.0. See
# LICENSES/h2o-lightning-Apache-2.0.txt. The prompt contract and the readout
# (the user turn's layout with its letter lines and closing line, the
# letter readout, its 1e-12 floor, the temperature as p^(1/T)) are the
# release's portions from Cygnet (https://github.com/blockbrain-ai/cygnet-recipe,
# commit 74f9555), under the MIT License. See LICENSES/cygnet-MIT.txt.
#
# Modified for mlx-decision: questions arrive as mlx-decision's request
# types; vLLM's reads are passes of the MLX backbone (the letter mask as a
# softmax over the letters' logits, the residual captured in the same pass);
# the release's default mode's settings are fixed here and the "I don't
# know" rule is off unless asked for; errors name the offending field.
"""H2O-Lightning-4B v2.0: the Cygnet prompt, a letter readout and the release's default path.

Each question is its own prompt: the system turn, then the user turn (the
images, the state, the instructions and one ``A. <criterion>`` line per
option, then ``Answer with exactly one letter:``), then the generation
prompt with an empty thinking block. The user turn's text has the
tokenizer's control spellings (``<|im_end|>``, ``<|vision_start|>``, ...)
quoted before it is tokenized, so a state cannot forge a turn boundary or
an image slot; the state is cut first, to leave room for the request's
images. Read two-way by default (the
full-attention layers see the whole prompt both ways, as the release's vLLM
build does), the answer is the softmax over the option letters' logits at
the last token (over 26 options: the vocabulary's probabilities of the
labels' tokens, summed per label and renormalised), floored at 1e-12.

Then the release's default path, in its order:
- each answer at its per-type temperature (by option count for choices;
  with images the image temperature, by option count, for every type);
- the text re-read: a choice or yes/no answer under 0.90 is read again
  with the user turn written twice and the two reads averaged, when the
  request's prompts are at most 2,000 tokens with their shared head counted
  once;
- the image re-read: with images, an answer under 0.80 is read again with
  the images at twice the pixel budget and the two reads averaged;
- the calibration head (``calhead``) on choice and yes/no answers read
  two-way: a per-question temperature from the answer and the residual
  stream of four layers at the first read's last token, taken from that
  pass;
- the "I don't know" rule, when asked for (``idk_below``);
- the yes/no floor, last.
So an answer depends on the request's other questions, as the release's
does: the re-read's gate and the head's token count are the request's.
"""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from ...backbones.qwen3_5.load import has_vision_weights, load_text_model
from ...backbones.qwen3_5.tokenizer import load_tokenizer
from ...backend import BackendOutput, Capabilities
from ...errors import DecisionError
from ...types import Choice, Noul, Request
from ..qwen import (
    IMAGE_PAD,
    count_image_tokens,
    image_config,
    image_features,
    image_inputs,
    image_pixel_limit,
    open_images,
    precision,
    prepare,
)
from .calhead import Head, features, to_t1
from .prompt import cut_state

CONTRACT = "cygnet"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WIDE_MAX = 255
FLOOR = 1e-12
QUESTION_TYPES = ("choice", "noul", "score")
NOUL_DEFAULTS = ("the statement holds", "it does not")
NOUL_POSITIVE_NAMES = (
    "true",
    "yes",
    "valid",
    "accept",
    "correct",
    "supported",
    "entailed",
    "positive",
    "pass",
)
ASK = "Answer with the letter of exactly one option, and nothing else:"
SHORT_ASK = "Answer with one letter:"
CHAT = {
    "system": "<|im_start|>system\n{content}<|im_end|>\n",
    "user": "<|im_start|>user\n{content}<|im_end|>\n",
    "generation": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
}
VISION_SLOT = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_MARKERS = ("<|vision_start|>", IMAGE_PAD, "<|vision_end|>")
# Untrusted text has each of these written with "<" and ">" as the JSON
# escapes \u003c and \u003e (the release's list, its tokenizer's spellings).
CONTROL_SPELLINGS = (
    "</think>", "</tool_call>", "</tool_response>", "<think>", "<tool_call>",
    "<tool_response>", "<tts_pad>", "<tts_text_bos>", "<tts_text_bos_single>",
    "<tts_text_eod>", "<|audio_end|>", "<|audio_pad|>", "<|audio_start|>",
    "<|box_end|>", "<|box_start|>", "<|endoftext|>", "<|file_sep|>", "<|fim_middle|>",
    "<|fim_pad|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|im_end|>", "<|im_start|>",
    "<|image_pad|>", "<|object_ref_end|>", "<|object_ref_start|>", "<|quad_end|>",
    "<|quad_start|>", "<|repo_name|>", "<|video_pad|>", "<|vision_end|>",
    "<|vision_pad|>", "<|vision_start|>",
)  # fmt: skip
CONTROL_PATTERN = re.compile(
    "|".join(re.escape(x) for x in sorted(CONTROL_SPELLINGS, key=len, reverse=True))
)
# The text re-read: the user turn written twice, this line between the copies.
READ_AGAIN = "\n\nRead the same input again before answering:\n"
IDK_LABELS = (
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "dont know",
    "idk",
    "not sure",
    "i'm not sure",
    "i am not sure",
    "unsure",
    "no idea",
)

# The release's default mode (its "decision-index" profile's settings, which
# its default mode adds the "I don't know" rule to).
MAX_INPUT_TOKENS = 131072  # MAX_LEN in the release's serve.sh
MAX_STATE_TOKENS = 126976
STATE_HEADROOM = 4096  # tokens of the context kept free of the state
MIN_INPUT_TOKENS = 4096  # the shim's smallest context
REREAD_BELOW = 0.9
REREAD_MAX_TOKENS = 2000
REREAD_TYPES = ("choice", "noul")
IMAGE_REREAD_BELOW = 0.8
IMAGE_REREAD_PIXELS = 3276800
# The most tokens one image takes in a read: one per 32 x 32 pixels at the
# larger of the image budget (the vision tower's own limit when it has none)
# and the image re-read's, plus <|vision_start|> and <|vision_end|>.
IMAGE_TOKEN_PIXELS = 32 * 32
IMAGE_MARKER_TOKENS = 2
IMAGE_SERVER_MAX_PIXELS = 16777216
VOCAB_CHUNK = 32768  # rows of the output embeddings per step of a wide read


# ------------------------------------------------------------------- settings


def option_buckets(spec: dict, what: str) -> list[tuple[int, int, float]]:
    """A temperature per option-count bucket: keys "N", "N-M", "N+" or ">=N"
    (and "default"), as the release reads them."""
    out, default = [], None
    for key, t in spec.items():
        if str(key).strip() == "default":
            default = float(t)
            continue
        m = re.fullmatch(r"\s*(?:>=\s*(\d+)|(\d+)\s*(?:-\s*(\d+)|(\+))?)\s*", str(key))
        if not m:
            raise ValueError(f"temperature bucket {key!r} for {what}: use N, N-M, N+ or >=N")
        lo = int(m.group(1) or m.group(2))
        hi = WIDE_MAX if (m.group(1) or m.group(4)) else int(m.group(3) or lo)
        if hi < lo:
            raise ValueError(f"temperature bucket {key!r} for {what} is empty")
        out.append((lo, hi, float(t)))
    singles = {lo for lo, hi, _ in out if lo == hi}
    if len(singles) != sum(1 for lo, hi, _ in out if lo == hi):
        raise ValueError(f"temperature buckets for {what} name one count twice")
    split = []
    for lo, hi, t in out:  # a range keeps only the counts no single key names
        if lo == hi or not any(lo <= s <= hi for s in singles):
            split.append((lo, hi, t))
            continue
        a = lo
        for n in range(lo, hi + 2):
            if n > hi or n in singles:
                if a < n:
                    split.append((a, n - 1, t))
                a = n + 1
    out = sorted(split)
    if default is not None:
        seen = [n for lo, hi, _ in out for n in range(lo, hi + 1)]
        if len(seen) != len(set(seen)):
            raise ValueError(f"temperature buckets for {what} overlap")
        gaps, n = [], 1
        for lo, hi, _ in [*out, (WIDE_MAX + 1, WIDE_MAX + 1, None)]:
            if n < lo:
                gaps.append((n, lo - 1, default))
            n = max(n, hi + 1)
        return sorted(out + gaps)
    if not out:
        raise ValueError(f"temperature buckets for {what} are empty")
    covered = [n for lo, hi, _ in out for n in range(lo, min(hi, 26) + 1)]
    if sorted(covered) != list(range(out[0][0], 27)) or out[0][0] > 2 or out[-1][1] < WIDE_MAX:
        raise ValueError(f"temperature buckets for {what} must cover 2 to 26 once and end open")
    return out


def bucket_t(buckets: list[tuple[int, int, float]], n: int) -> float:
    return next((t for lo, hi, t in buckets if lo <= n <= hi), buckets[0][2])


def temperature_table(value, what: str) -> list[tuple[int, int, float]]:
    """One temperature, or one per option-count bucket."""
    table = (
        option_buckets(value, what) if isinstance(value, dict) else [(1, WIDE_MAX, float(value))]
    )
    if not all(math.isfinite(t) and 0.05 <= t <= 20.0 for _, _, t in table):
        raise ValueError(f"the temperatures for {what} must be in [0.05, 20]")
    return table


@dataclass(frozen=True)
class ImageSettings:
    max_images: int
    max_pixels: int
    temperatures: list[tuple[int, int, float]]


@dataclass(frozen=True)
class CygnetConfig:
    """What v2.0's ``serve_config.json`` sets for answering."""

    system: str | None
    ask: str | None
    trim: bool
    own_texts: bool
    temperatures: dict[str, list[tuple[int, int, float]]]
    noul_floor: float
    floor_last: bool  # noul_floor_stage "after_calibrator"
    image: ImageSettings | None
    labels: list[str]
    groups: list[list[int]] | None  # each label's token ids (the wide contract)
    noul_fallback: bool
    two_way: bool  # attention_mode "bidirectional"
    idk_labels: tuple[str, ...]
    head: tuple[str, str | None] | None  # the calibration head's file and pinned MD5

    @classmethod
    def read(cls, path: Path) -> "CygnetConfig":
        file = path / "serve_config.json"
        config = json.loads(file.read_text())
        p = config.get("prompt") or {}

        def refuse(what: str, value) -> ValueError:
            return ValueError(f"{file}: {what} {value!r} is not supported")

        if p.get("contract") != CONTRACT:
            raise refuse("prompt.contract", p.get("contract"))
        if not p.get("chat_template", True):
            raise refuse("prompt.chat_template", p.get("chat_template"))
        if p.get("enable_thinking", False):
            raise refuse("prompt.enable_thinking", p.get("enable_thinking"))
        if p.get("prefill", ""):
            raise refuse("prompt.prefill", p.get("prefill"))
        trim = bool(p.get("trim", False))
        system = p.get("system")
        if not isinstance(system, str) or not system.strip():
            raise ValueError(
                f"{file}: prompt.system must be the system prompt the model was trained with"
            )
        override = p.get("system_override")
        if override:
            system = None if override == "none" else override
        elif trim:
            system = None
        ask = p.get("ask") or None
        if ask == "none":
            ask = ""
        temperature = config.get("temperature")
        if temperature is None:
            raise ValueError(f"{file} has no temperature")
        by = (
            dict(temperature)
            if isinstance(temperature, dict)
            else dict.fromkeys(QUESTION_TYPES, temperature)
        )
        if set(by) != set(QUESTION_TYPES):
            raise ValueError(f"{file}: a temperature per type needs {QUESTION_TYPES}")
        temperatures = {k: temperature_table(by[k], k) for k in QUESTION_TYPES}
        floor = float(config.get("noul_floor") or 0)
        if floor and not 0.5 < floor < 1:
            raise ValueError(f"{file}: noul_floor must be between 0.5 and 1, or 0 (off)")
        stage = str(config.get("noul_floor_stage", "answer"))
        if stage not in ("answer", "after_calibrator"):
            raise refuse("noul_floor_stage", stage)
        image = None
        if isinstance(block := config.get("image"), dict):
            t = block.get("temperature")
            if t is None:
                raise ValueError(f"{file}: the image block has no temperature")
            image = ImageSettings(
                max_images=int(block.get("max_images", 4)),
                max_pixels=int(block.get("max_pixels") or 0),
                temperatures=temperature_table(t, "image"),
            )
            if not 1 <= image.max_images <= 16:
                raise ValueError(f"{file}: image.max_images must be between 1 and 16")
        labels, groups = list(LETTERS), None
        if (wide := config.get("wide_labels")) is not None:
            labels = [str(x[0]) for x in wide]
            groups = [[int(i) for i in x[1]] for x in wide]
            if (
                not len(LETTERS) < len(labels) <= WIDE_MAX
                or labels[: len(LETTERS)] != list(LETTERS)
                or len(set(labels)) != len(labels)
            ):
                raise ValueError(f"{file}: wide_labels must start with A to Z and be distinct")
            flat = [i for g in groups for i in g]
            if any(not g for g in groups) or len(set(flat)) != len(flat):
                raise ValueError(f"{file}: every wide label needs token ids of its own")
        mode = str(config.get("attention_mode", "causal")).strip().lower()
        mode = {"two-way": "bidirectional", "one-way": "causal"}.get(mode, mode)
        if mode not in ("causal", "bidirectional"):
            raise refuse("attention_mode", config.get("attention_mode"))
        idk = config.get("idk") or {}
        head = None
        # The calibrator of the release's default reading.
        chosen = (config.get("calibrator") or {}).get("decision_index", "temperature")
        if chosen == "residual":
            entry = (config.get("calibrators") or {}).get("residual")
            if not entry or not entry.get("file"):
                raise ValueError(f"{file}: calibrator residual without its calibrators entry")
            head = (str(entry["file"]), entry.get("md5"))
        elif chosen != "temperature":
            raise refuse("calibrator", chosen)
        return cls(
            system=system,
            ask=ask,
            trim=trim,
            own_texts=bool(p.get("noul_fallback_own_texts", False)),
            temperatures=temperatures,
            noul_floor=floor,
            floor_last=stage == "after_calibrator",
            image=image,
            labels=labels,
            groups=groups,
            noul_fallback=bool(config.get("noul_fallback", groups is not None)),
            two_way=mode == "bidirectional",
            idk_labels=tuple(str(x).lower() for x in (idk.get("labels") or IDK_LABELS)),
            head=head,
        )


def is_cygnet(path: Path) -> bool:
    """A v2.0 folder: ``serve_config.json`` with the Cygnet prompt contract."""
    file = path / "serve_config.json"
    try:
        config = json.loads(file.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and (config.get("prompt") or {}).get("contract") == CONTRACT


# --------------------------------------------------------------------- prompt


def render_state(state, trim: bool) -> str:
    """A string verbatim; anything else as compact JSON in the trimmed prompt,
    else as JSON with indent 1."""
    if isinstance(state, str):
        return state
    if trim:
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(state, ensure_ascii=False, indent=1)


def render_instructions(value) -> str:
    value = value or ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def criterion_text(value) -> str:
    return value if isinstance(value, str) else f"{value}"


def options_of(question, max_options: int, noul_fallback: bool, own_texts: bool, where: str):
    """(option names, criteria texts), in the request's order."""
    criteria = question.criteria
    if isinstance(question, Noul):
        has_true = isinstance(criteria, dict) and any(str(k).lower() == "true" for k in criteria)
        if not has_true:
            if not noul_fallback:
                raise DecisionError("a yes/no question needs a 'true' criterion here", param=where)
            c = criteria or {}
            if own_texts and c:
                # Only "false" (our wire format takes "true" and "false"): one option.
                raise DecisionError(
                    "a yes/no question needs both criteria or neither", param=f"{where}.criteria"
                )
            t, f = c.get("yes"), c.get("false", c.get("no"))
            return ["true", "false"], [
                criterion_text(t) if t not in (None, "") else NOUL_DEFAULTS[0],
                criterion_text(f) if f not in (None, "") else NOUL_DEFAULTS[1],
            ]
        items = list(criteria.items())
    elif isinstance(question, Choice):
        items = list(criteria.items())
    else:
        items = [(str(i), v) for i, v in enumerate(criteria)]
    if len(items) > max_options:
        raise DecisionError(
            f"{len(items)} options; this model reads at most {max_options}",
            param=f"{where}.criteria",
        )
    names = [str(k) for k, _ in items]
    return names, [str(k) if v is None or v == "" else criterion_text(v) for k, v in items]


def quote_controls(text: str) -> str:
    """The text with every control spelling's "<" and ">" as \\u003c and \\u003e."""
    return CONTROL_PATTERN.sub(
        lambda m: m.group(0).replace("<", r"\u003c").replace(">", r"\u003e"), text
    )


def user_turn(state_text: str, instructions: str, descs, trim: bool, ask, labels) -> str:
    lines = [state_text.rstrip(), "", instructions.rstrip(), ""] + ([] if trim else ["Options:"])
    lines += [f"{labels[i]}. {d}" for i, d in enumerate(descs)]
    if ask != "":
        lines += ["", ask or (SHORT_ASK if trim else ASK)]
    return "\n".join(lines)


def chat_text(system: str | None, user: str, images: int = 0) -> str:
    """The chat template's text with the generation prompt and thinking off;
    each message's content trimmed whole, the images ahead of the user text."""
    text = "" if system is None else CHAT["system"].replace("{content}", system.strip())
    content = (VISION_SLOT * images + user.strip()).strip()
    return text + CHAT["user"].replace("{content}", content) + CHAT["generation"]


def common_prefix_len(seqs: list[list[int]]) -> int:
    """The longest common prefix of several token id lists; 0 for fewer than two."""
    if len(seqs) < 2:
        return 0
    n = min(len(x) for x in seqs)
    for i in range(n):
        if any(x[i] != seqs[0][i] for x in seqs[1:]):
            return i
    return n


# -------------------------------------------------------------------- answers


def probabilities(logprobs: list[float], temperature: float) -> list[float]:
    """softmax(log-probabilities / T): p^(1/T) renormalised."""
    v = [x / max(float(temperature), 1e-3) for x in logprobs]
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def commit_noul(p_yes: float, floor: float) -> float:
    """A yes/no probability less sure than ``floor`` moves to it, on its side
    (a tie goes to yes); 0 turns it off."""
    if not floor or max(p_yes, 1.0 - p_yes) >= floor:
        return p_yes
    return floor if p_yes >= 0.5 else 1.0 - floor


def positive_index(names: list[str]) -> int:
    """The yes/no option read as P(yes): "true", else the first positive name."""
    low = [str(n).lower() for n in names]
    if "true" in low:
        return low.index("true")
    return next((i for i, n in enumerate(low) if n in NOUL_POSITIVE_NAMES), 0)


@dataclass
class Answer:
    """One question's answer: P(yes) for a yes/no question, else a probability
    per option in the request's order."""

    kind: str
    names: list[str]
    p: list[float]  # choice, score: per option; noul: [P(yes)]

    @property
    def top(self) -> float:
        """A yes/no answer's max(P, 1 - P), else the largest share."""
        if self.kind == "noul":
            return max(self.p[0], 1.0 - self.p[0])
        s = sum(self.p)
        return max(self.p) / s if s > 0 else 0.0

    def values(self) -> list[float]:
        """As the calibration head reads it: [P(yes), 1 - P(yes)], or per option."""
        return [self.p[0], 1.0 - self.p[0]] if self.kind == "noul" else list(self.p)

    def output(self) -> dict[str, float]:
        if self.kind == "noul":
            return {"true": self.p[0], "false": 1.0 - self.p[0]}
        return dict(zip(self.names, self.p, strict=True))


def form(
    kind: str, names: list[str], logprobs: list[float], temperature: float, floor: float
) -> Answer:
    """An answer from a read's log-probabilities (in ``names``' order)."""
    if kind == "noul":
        t = positive_index(names)
        order = [t] + [j for j in range(len(names)) if j != t]
        p = probabilities([logprobs[j] for j in order], temperature)
        return Answer(kind, names, [commit_noul(float(p[0]), floor)])
    return Answer(kind, names, probabilities(logprobs, temperature))


def log_list(p: list[float]) -> list[float]:
    return [math.log(max(x, 1e-300)) for x in p]


def average_reads(
    kind, names, first: list[float], again: list[float], temperature, floor
) -> Answer:
    """The text re-read's answer: the mean of the two reads' tempered
    probabilities (a yes/no question's P(yes)), formed again at T = 1."""
    pa, pb = probabilities(first, temperature), probabilities(again, temperature)
    if kind == "noul":
        t = positive_index(names)
        py = (pa[t] + pb[t]) / 2.0
        lp = [math.log(max(1.0 - py, 1e-300))] * len(names)
        lp[t] = math.log(max(py, 1e-300))
        return form("noul", names, lp, 1.0, floor)
    return form(
        kind, names, log_list([(a + b) / 2.0 for a, b in zip(pa, pb, strict=True)]), 1.0, floor
    )


def idk_option(names: list[str], descs: list[str], labels) -> str | None:
    """The one option whose text or name means "I don't know", if exactly one does."""

    def norm(x) -> str:
        return " ".join(str(x or "").replace("’", "'").lower().split()).strip(" .!?\"'()[]")

    hits = [n for n, d in zip(names, descs, strict=True) if norm(d) in labels or norm(n) in labels]
    return hits[0] if len(hits) == 1 else None


def abstain(answer: Answer, idk: str, below: float) -> Answer:
    """When the real options' renormalised top is under ``below``, the "I don't
    know" option gets ``below`` and each real option its share of the rest."""
    real = {n: p for n, p in zip(answer.names, answer.p, strict=True) if n != idk}
    s = sum(real.values())
    shares = {n: (p / s if s > 0 else 1.0 / len(real)) for n, p in real.items()}
    if max(shares.values()) >= below:
        return answer
    p = [below if n == idk else (1.0 - below) * shares[n] for n in answer.names]
    return Answer(answer.kind, answer.names, p)


# --------------------------------------------------------------------- reading


@dataclass
class Item:
    """One question's prompt."""

    question_id: str
    kind: str
    names: list[str]
    descs: list[str]
    user: str  # the user turn's text, stripped
    text_ids: list[int]  # the prompt's tokens, one pad per image
    ids: list[int]  # with each image's pad expanded


@dataclass
class Read:
    """One read of a prompt: its tokens, the options' log-probabilities and,
    for a letter read, the residual stream the head reads (float16)."""

    ids: list[int]
    logprobs: list[float]
    residual: np.ndarray | None = None


@dataclass
class Trace:
    """How a request was answered, question by question."""

    first: dict[str, Read] = field(default_factory=dict)
    reread: dict[str, Read] = field(default_factory=dict)
    image_reread: dict[str, Read] = field(default_factory=dict)
    head: dict[str, tuple[list[float], float]] = field(default_factory=dict)  # x16, z
    answers: dict[str, Answer] = field(default_factory=dict)
    input_tokens: int = 0
    cut: bool = False


@dataclass
class Prompts:
    """A request's prompts: its questions', its opened images and their first
    pixel budget, whether the state was cut, the input tokens."""

    items: list[Item]
    opened: list
    pixels: "Pixels | None"
    cut: bool
    input_tokens: int


@dataclass
class Pixels:
    """A request's images at one pixel budget: their token counts and, once
    decoded, their patches and vision features."""

    budget: int
    tokens: list[int]
    prepared: list = field(default_factory=list)
    features: mx.array | None = None


class CygnetBackend:
    """H2O-Lightning-4B v2.0 (the Cygnet contract)."""

    def __init__(
        self,
        name: str,
        backbone,
        tokenizer,
        config: CygnetConfig,
        max_input_tokens: int,
        path: Path | None = None,
        head: Head | None = None,
        reading: str | None = None,
        idk_below: float = 0.0,
        noul_floor: float | None = None,
    ):
        from .model import reading_of

        if reading is None:
            reading = default_reading(config)
        self.reading = reading_of(reading)
        self.name = name
        self.backbone = backbone
        if backbone is not None:
            backbone.language_model.model.causal = self.reading == "one-way"
        self.tokenizer = tokenizer
        self.config = config
        self.path = path
        # The release reads one-way without the residual capture, so without its head.
        self.head = head if self.reading == "two-way" else None
        self.idk_below = idk_below
        self.noul_floor = config.noul_floor if noul_floor is None else float(noul_floor)
        groups = config.groups or [[tokenizer.token_to_id(letter)] for letter in LETTERS]
        if any(len(g) != 1 or g[0] is None for g in groups[: len(LETTERS)]):
            raise ValueError("the option letters must be one token each")
        self.groups = groups
        self.vision = None
        self._rows = None
        self._rows_layer = None
        self.capabilities = _capabilities(config, max_input_tokens, path, self.reading)

    # ---------------------------------------------------------------- model

    def load_vision(self):
        if self.vision is None:
            from ...backbones.qwen3_5.vision import load_vision_model

            self.vision = load_vision_model(self.path)
        return self.vision

    def letter_rows(self) -> mx.array:
        """The letters' output embedding rows (float32), read again when the
        output layer is replaced."""
        model = self.backbone.language_model
        layer = model.output_embedding_layer()
        if layer is not self._rows_layer:
            ids = mx.array([g[0] for g in self.groups[: len(LETTERS)]])
            self._rows = model.output_embedding_rows(ids).astype(mx.float32)
            mx.eval(self._rows)
            self._rows_layer = layer
        return self._rows

    def pass_last(self, ids: list[int], pixels: Pixels | None, capture: bool):
        """One pass over a prompt: the last token's final hidden state (float32)
        and, with ``capture``, the head's layers' residual stream there."""
        layers = {index: None for index in self.head.layers} if capture and self.head else None
        tokens = mx.array(ids)[None]
        if pixels is not None and pixels.prepared:
            vision = self.load_vision()
            if pixels.features is None:
                pixels.features = image_features(vision, pixels.prepared)
            embeddings, positions = image_inputs(
                self.backbone, vision, self.tokenizer, ids, pixels.prepared, pixels.features
            )
            hidden = self.backbone(tokens, embeddings[None], positions, capture=layers)
        else:
            hidden = self.backbone(tokens, capture=layers)
        last = hidden[0, -1].astype(mx.float32)
        residual = None
        if layers is not None:
            residual = mx.concatenate([layers[i][0].astype(mx.float16) for i in self.head.layers])
            mx.eval(last, residual)
            residual = np.array(residual)
        else:
            mx.eval(last)
        return last, residual

    def read(self, ids: list[int], n: int, pixels: Pixels | None, capture: bool = False) -> Read:
        """The options' log-probabilities at the prompt's last token: the
        letters' softmax for 26 options or fewer (with the residual when
        ``capture``), else the vocabulary's probabilities of the labels'
        tokens summed per label; renormalised and floored at 1e-12."""
        if n <= len(LETTERS):
            last, residual = self.pass_last(ids, pixels, capture)
            logits = self.letter_rows()[:n] @ last
            letter = logits - mx.logsumexp(logits)
            acc = [math.exp(float(v)) for v in np.array(letter)]
        else:
            last, _ = self.pass_last(ids, pixels, False)
            residual = None
            acc = self.wide_probabilities(last, n)
        total = sum(acc)
        return Read(ids, [math.log(max(a / total, FLOOR)) for a in acc], residual)

    def wide_probabilities(self, last: mx.array, n: int) -> list[float]:
        """Each of the first ``n`` labels' probability over the vocabulary (its
        tokens' summed), the logits in float32."""
        model = self.backbone.language_model
        vocab = model.args.vocab_size
        lse = None
        for start in range(0, vocab, VOCAB_CHUNK):
            rows = model.output_embedding_rows(mx.arange(start, min(start + VOCAB_CHUNK, vocab)))
            part = mx.logsumexp(rows.astype(mx.float32) @ last)
            lse = part if lse is None else mx.logaddexp(lse, part)
        groups = self.groups[:n]
        flat = [i for g in groups for i in g]
        rows = model.output_embedding_rows(mx.array(flat)).astype(mx.float32)
        logp = np.array(rows @ last - lse)
        out, k = [], 0
        for g in groups:
            out.append(sum(math.exp(float(v)) for v in logp[k : k + len(g)]))
            k += len(g)
        return out

    # -------------------------------------------------------------- prompts

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def image_state_tokens(self) -> int:
        """The most prompt tokens one image takes in any read of this model."""
        budget = self.config.image.max_pixels if self.config.image else 0
        pixels = max(budget or IMAGE_SERVER_MAX_PIXELS, IMAGE_REREAD_PIXELS)
        return -(-pixels // IMAGE_TOKEN_PIXELS) + IMAGE_MARKER_TOKENS

    def state_cap(self, images: int = 0) -> int:
        """The most state tokens a prompt shows: the release's cap, kept under
        the context with room for the request's images."""
        room = self.capabilities.max_input_tokens - STATE_HEADROOM
        if images:
            need = images * self.image_state_tokens()
            room -= need
            if room < 1:
                raise DecisionError(
                    f"{images} images take up to {need} tokens: no room is left for the "
                    f"state in the {self.capabilities.max_input_tokens}-token context",
                    param="images",
                )
        return min(MAX_STATE_TOKENS, room)

    def items(self, request: Request, image_tokens: list[int]) -> tuple[list[Item], bool]:
        """Every question's prompt, and whether the state was cut."""
        config = self.config
        text = render_state(request.state, config.trim)
        state, cut = cut_state(text, self.state_cap(len(image_tokens)), self.encode, self.decode)
        items = []
        for question_id, question in request.questions.items():
            where = f"questions.{question_id}"
            names, descs = options_of(
                question, len(config.labels), config.noul_fallback, config.own_texts, where
            )
            instructions = render_instructions(question.instructions)
            user = user_turn(state, instructions, descs, config.trim, config.ask, config.labels)
            user = quote_controls(user.strip())
            text_ids = self.encode(chat_text(config.system, user, len(image_tokens)))
            ids = self.expand(text_ids, image_tokens, request, where)
            items.append(Item(question_id, question.type, names, descs, user, text_ids, ids))
        return items, cut

    def expand(self, ids: list[int], image_tokens: list[int], request: Request, where: str):
        """Each image's pad as that many pad tokens."""
        if not image_tokens:
            return ids
        start, pad, end = (self.tokenizer.token_to_id(t) for t in IMAGE_MARKERS)
        count = len(image_tokens)
        if (ids.count(start), ids.count(pad), ids.count(end)) != (count, count, count):
            state_ids = self.encode(render_state(request.state, self.config.trim))
            raise DecisionError(
                f"the text contains image markers ({', '.join(IMAGE_MARKERS)}), "
                "which cannot be used in a request with images",
                param="state" if {start, pad, end} & set(state_ids) else where,
            )
        expanded, tokens = [], iter(image_tokens)
        for token in ids:
            expanded += [pad] * next(tokens) if token == pad else [token]
        return expanded

    def pixels(self, opened: list, budget: int) -> Pixels:
        config = image_config(self.path, budget or None)
        return Pixels(budget, [count_image_tokens(image, index, config) for index, image in opened])

    def decode_images(self, opened: list, pixels: Pixels) -> None:
        config = image_config(self.path, pixels.budget or None)
        pixels.prepared = [prepare(image, index, config) for index, image in opened]

    def t_for(self, kind: str, n: int, images: bool) -> float:
        if images:
            return bucket_t(self.config.image.temperatures, n)
        return bucket_t(self.config.temperatures[kind], n)

    # ------------------------------------------------------------ the path

    def prompts(self, request: Request) -> Prompts:
        """Every question's prompt as the release builds it, without reading."""
        config = self.config
        limit = self.capabilities.max_input_tokens
        opened = []
        if request.images:
            if config.image is None or not self.capabilities.supports_images:
                raise DecisionError("this model reads text only", param="images")
            if len(request.images) > config.image.max_images:
                raise DecisionError(
                    f"{len(request.images)} images; this model reads at most "
                    f"{config.image.max_images} per request",
                    param="images",
                )
            opened = open_images(request.images)
        pixels = self.pixels(opened, config.image.max_pixels) if opened else None
        items, cut = self.items(request, pixels.tokens if opened else [])
        for item in items:
            if len(item.ids) > limit:
                raise DecisionError(
                    f"the question with its state needs {len(item.ids)} tokens "
                    f"(after cutting the state); the limit is {limit}",
                    param=f"questions.{item.question_id}",
                )
        # The input: every prompt, the shared head (the images' tokens too) once.
        shared = 0
        if len(items) > 1:
            shared = common_prefix_len([item.text_ids for item in items])
            if opened:
                shared += len(items[0].ids) - len(items[0].text_ids)
        input_tokens = sum(len(item.ids) for item in items) - shared * (len(items) - 1)
        return Prompts(items, opened, pixels, cut, input_tokens)

    def trace(self, request: Request, finish: bool = True) -> Trace:
        """Answer a request on the release's default path, keeping each step."""
        config = self.config
        prompts = self.prompts(request)
        items, opened, first_pixels = prompts.items, prompts.opened, prompts.pixels
        images = bool(opened)
        if images:
            self.decode_images(opened, first_pixels)
        floor_read = 0.0 if config.floor_last or not finish else self.noul_floor
        out = Trace(cut=prompts.cut, input_tokens=prompts.input_tokens)
        answers = out.answers
        for item in items:
            n = len(item.names)
            read = self.read(item.ids, n, first_pixels, capture=True)
            out.first[item.question_id] = read
            t = self.t_for(item.kind, n, images)
            answers[item.question_id] = form(item.kind, item.names, read.logprobs, t, floor_read)
        pairs = {}  # the head's re-read features: (first answer, the re-read's own)
        if not images:
            self.text_reread(items, answers, out, pairs, floor_read)
        else:
            self.image_reread(items, opened, answers, out, pairs, floor_read)
        if self.head is not None:
            self.calibrate(items, answers, out, pairs, images, finish)
        if self.idk_below:
            for item in items:
                if item.kind != "choice" or len(item.names) < 2:
                    continue
                idk = idk_option(item.names, item.descs, config.idk_labels)
                if idk is not None:
                    answers[item.question_id] = abstain(
                        answers[item.question_id], idk, self.idk_below
                    )
        if config.floor_last and finish:
            for answer in answers.values():
                if answer.kind == "noul":
                    answer.p = [commit_noul(answer.p[0], self.noul_floor)]
        return out

    def text_reread(self, items, answers, out: Trace, pairs, floor_read) -> None:
        """Unsure choice and yes/no answers read again with the user turn
        twice, when the request is short enough; the reads averaged."""
        unsure = [
            item
            for item in items
            if item.kind in REREAD_TYPES and answers[item.question_id].top < REREAD_BELOW
        ]
        if not unsure:
            return
        prompts = [item.text_ids for item in items]
        total = sum(len(x) for x in prompts) - common_prefix_len(prompts) * (len(prompts) - 1)
        if total > REREAD_MAX_TOKENS:
            return
        limit = self.capabilities.max_input_tokens
        for item in unsure:
            doubled = item.user + READ_AGAIN + item.user
            ids = self.encode(chat_text(self.config.system, doubled))
            if len(ids) > limit:
                continue  # over the context: the first answer stands
            n = len(item.names)
            again = self.read(ids, n, None)
            out.reread[item.question_id] = again
            t = self.t_for(item.kind, n, False)
            first = out.first[item.question_id]
            own = form(item.kind, item.names, again.logprobs, t, floor_read)
            pairs[item.question_id] = (answers[item.question_id], own)
            answers[item.question_id] = average_reads(
                item.kind, item.names, first.logprobs, again.logprobs, t, floor_read
            )

    def image_reread(self, items, opened, answers, out: Trace, pairs, floor_read) -> None:
        """Unsure answers read again with the images at twice the pixel budget."""
        unsure = [item for item in items if answers[item.question_id].top < IMAGE_REREAD_BELOW]
        if not unsure:
            return
        limit = self.capabilities.max_input_tokens
        pixels = None
        for item in unsure:
            if pixels is None:
                pixels = self.pixels(opened, IMAGE_REREAD_PIXELS)
            ids = self.expand(item.text_ids, pixels.tokens, None, item.question_id)
            if len(ids) > limit:
                continue  # over the context: the first answer stands
            if not pixels.prepared:
                self.decode_images(opened, pixels)
            n = len(item.names)
            again = self.read(ids, n, pixels)
            out.image_reread[item.question_id] = again
            t = self.t_for(item.kind, n, True)
            first = out.first[item.question_id]
            own = form(item.kind, item.names, again.logprobs, t, floor_read)
            pairs[item.question_id] = (answers[item.question_id], own)
            mean = [
                (a + b) / 2.0
                for a, b in zip(
                    probabilities(first.logprobs, t), probabilities(again.logprobs, t), strict=True
                )
            ]
            answers[item.question_id] = form(item.kind, item.names, log_list(mean), 1.0, floor_read)

    def calibrate(self, items, answers, out: Trace, pairs, images: bool, finish: bool) -> None:
        """The calibration head on choice and yes/no answers whose first read
        has a residual (26 options or fewer)."""
        for item in items:
            qid, answer = item.question_id, answers[item.question_id]
            residual = out.first[qid].residual
            if item.kind not in REREAD_TYPES or residual is None:
                continue
            p = answer.values()
            if len(p) < 2:
                continue
            t = self.t_for(item.kind, len(item.names), images)
            p1 = to_t1(p, t)
            reads = None
            if qid in pairs:
                reads = (pairs[qid][0].values(), pairs[qid][1].values())
            x = features(p1, item.kind == "noul" and not images, images, out.input_tokens, t, reads)
            q, z = self.head.apply(p1, x, residual)
            out.head[qid] = (x, z)
            if item.kind == "noul":
                floor = self.noul_floor if finish else 0.0
                answers[qid] = Answer("noul", item.names, [commit_noul(q[0], floor)])
            else:
                answers[qid] = Answer(item.kind, item.names, q)

    def score(self, request: Request, readouts=None, finish: bool = True) -> BackendOutput:
        """``finish=False`` leaves out the yes/no floor."""
        if readouts:
            raise ValueError(f"{self.name} has no readout to replace")
        out = self.trace(request, finish)
        return BackendOutput(
            probabilities={qid: answer.output() for qid, answer in out.answers.items()},
            input_tokens=out.input_tokens,
            truncated=out.cut,
        )


def default_reading(config: CygnetConfig) -> str:
    return "two-way" if config.two_way else "one-way"


def _capabilities(
    config: CygnetConfig, max_input_tokens: int, path: Path | None, reading: str
) -> Capabilities:
    images = config.image is not None and path is not None and has_vision_weights(path)
    return Capabilities(
        max_input_tokens=max_input_tokens,
        max_choice_options=len(config.labels),
        max_score_levels=len(config.labels),
        truncates_input=True,
        max_state_tokens=min(MAX_STATE_TOKENS, max_input_tokens - STATE_HEADROOM),
        supports_images=images,
        max_image_pixels=image_pixel_limit(path, config.image.max_pixels or None)
        if images
        else None,
        max_images=config.image.max_images if images else None,
        reading=reading,
    )


def input_limit(max_input_tokens: int | None) -> int:
    if max_input_tokens is None:
        return MAX_INPUT_TOKENS
    if not MIN_INPUT_TOKENS <= max_input_tokens <= MAX_INPUT_TOKENS:
        raise ValueError(
            f"max_input_tokens must be between {MIN_INPUT_TOKENS} and {MAX_INPUT_TOKENS} "
            "for this release"
        )
    return max_input_tokens


def check_options(config: CygnetConfig, reading: str | None, idk_below: float | None) -> None:
    from .model import reading_of

    if reading is not None:
        reading_of(reading)
    if idk_below is not None and not 0.0 <= idk_below <= 1.0:
        raise ValueError("idk_below must be a probability from 0 (off) to 1")


def capabilities(path: Path, options: dict) -> Capabilities:
    from .model import reading_of

    config = CygnetConfig.read(path)
    check_options(config, options.get("reading"), options.get("idk_below"))
    reading = reading_of(options.get("reading") or default_reading(config))
    result = _capabilities(config, input_limit(options.get("max_input_tokens")), path, reading)
    if options.get("vision") and not result.supports_images:
        raise ValueError(f"{path} has no vision weights or image settings")
    return result


def load(
    path: Path,
    max_input_tokens: int | None = None,
    noul_floor: float | None = None,
    vision: bool = False,
    reading: str | None = None,
    idk_below: float | None = None,
) -> CygnetBackend:
    """Load v2.0 (see ``models.h2o.model.load``)."""
    limit = input_limit(max_input_tokens)
    config = CygnetConfig.read(path)
    check_options(config, reading, idk_below)
    head = None
    if config.head is not None:
        name, md5 = config.head
        if not (path / name).exists():
            raise FileNotFoundError(f"{path}: {name} (the calibration head) is missing")
        head = Head.read(path / name, md5)
    backbone = load_text_model(path, lm_head=False)
    if not backbone.language_model.args.tie_word_embeddings:
        raise ValueError(f"{path}: the letter readout needs tied embeddings")
    if head is not None:
        args = backbone.language_model.args
        if head.dim != args.hidden_size or head.layers[-1] >= args.num_hidden_layers:
            raise ValueError(f"{path}: the calibration head does not fit this model's layers")
    backend = CygnetBackend(
        path.resolve().name,
        backbone,
        load_tokenizer(path),
        config,
        limit,
        path,
        head,
        reading,
        idk_below or 0.0,
        noul_floor,
    )
    backend.precision = precision(path, backbone)
    if vision:
        if not backend.capabilities.supports_images:
            raise ValueError(f"{path} has no vision weights or image settings")
        backend.load_vision()
    return backend
