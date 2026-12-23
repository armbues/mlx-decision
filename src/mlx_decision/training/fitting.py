"""``fit``: a base model and labelled data in, a fitted model folder out.

The run goes through stages, each reported as events: check (data, kind,
memory), before (the base scores the holdout), features (the base
scores the training part), train (the kind's own training, when it has
one), calibrate, after (the fitted model's holdout answers), write. The
holdout only scores the report; the training part splits into fit and dev
(dev picks settings and fits the closing calibration). Nothing is written
until the end, so a cancelled or failed run leaves no folder behind.
"""

import hashlib
import json
import shutil
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx

from .. import __version__
from ..backend import Readable
from ..data.dataset import digest_file, read_for
from ..data.format import Example, image_files, training_splits
from ..errors import DecisionError
from ..fitted import (
    Fit,
    FitQuestion,
    FittedBackend,
    base_options,
    base_reference,
    fingerprint,
    is_embedded,
    open_folder,
    option_ids,
    partial_folder,
)
from ..fitted import write as write_fitted
from ..hub import resolve_model_path
from ..memory import ModelTooLargeError, check_fits, gb, required_bytes
from ..model import DecisionModel, load
from ..registry import FITTED, check_options, detect_family, static_capabilities
from ..state_images import lift_images
from ..types import parse_request
from . import plan
from .calibrate import fit_calibration
from .events import Cancelled, Event
from .scoring import Clock, Scored, records, rehead, reread, score, source_summary, summary

# Disk left free beside the hidden states a head fit stores.
DISK_MARGIN = 2 * 10**9
# Below these, a fit is warned about (it still runs).
MIN_EXAMPLES = 50
MIN_PER_OPTION = 10

# The closing calibration: ``full`` (a temperature, and a bias per option when
# every example asks the question the same way), ``temperature`` (no biases),
# ``none`` (no calibration written) or ``auto``: ``temperature`` after a kind
# that trains (readout, head, finetune: they learn the options' biases on the
# fit part, and biases fitted again on the smaller dev part only cost); for a
# calibration alone (fitted on the whole training part) ``full`` when it holds
# at least BIAS_MIN_PER_OPTION examples of every option of the question, else
# ``temperature``.
CALIBRATIONS = plan.CALIBRATIONS
BIAS_MIN_PER_OPTION = 10


@dataclass(frozen=True)
class FitResult:
    """A finished fit: the folder written, its kinds and the report (also in the
    folder as ``training.json``)."""

    path: Path
    kinds: list[str]
    report: dict[str, Any]

    @property
    def metrics(self) -> dict[str, dict]:
        """Per question id, the holdout's metrics before and after the fit."""
        return self.report["questions"]

    @property
    def sources(self) -> dict[str, dict]:
        """For data from a mix, per source dataset: ``held_out`` and per
        question id its metrics before and after (empty otherwise)."""
        return self.report.get("sources", {})


@dataclass
class Data:
    """Examples with the SHA-256 of their data and where they came from (the
    file, or the dataset folder and its split)."""

    examples: list[Example]
    sha256: str
    source: str | None


def read_data(data: str | Path | list[Example], purpose: str = "train") -> Data:
    """Examples from a file, a dataset folder (its split for ``purpose``:
    ``train``, ``report`` or ``evaluate``) or as given, with their hash."""
    if isinstance(data, (str, Path)):
        read = read_for(data, purpose)
        return Data(read.examples, read.sha256, read.description)
    examples = list(data)
    lines = "".join(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in examples)
    digest = hashlib.sha256(lines.encode())
    for example in examples:
        for image in image_files(example.request):
            digest_file(digest, image)
    return Data(examples, digest.hexdigest(), None)


def _has_images(example: Example) -> bool:
    if example.request.get("images"):
        return True
    try:
        return bool(lift_images(example.request.get("state"))[1])
    except DecisionError:
        return False  # the model's check names it


def refuse_images(model: str | Path, examples: list[Example], options: dict) -> None:
    """Refuse data with images for a model that reads none (Laya, Julia, d1-3B),
    before it loads."""
    found = next((example for example in examples if _has_images(example)), None)
    if found is None:
        return
    path = resolve_model_path(model)
    if static_capabilities(path, **options).supports_images:
        return
    name = str(model).rstrip("/").rsplit("/", 1)[-1]
    raise DecisionError(
        f"the data holds images (example {found.id} first) and {name} does not read "
        "images; use a model that does, or data without them"
    )


@dataclass
class _Base:
    """The model a fit starts from: a fitted model's base when given one."""

    path: Path
    reference: dict[str, str]
    fingerprint: str
    family: Any
    name: str
    fitted: Any = None  # the FittedFolder it came from, if any


def _base(model: str | Path) -> _Base:
    path = resolve_model_path(model)
    if detect_family(path) is FITTED:
        folder = open_folder(path)  # its fit is replaced, its base kept
        reference = folder.marker["base"]
        if is_embedded(reference):  # an export's weights: named by where they are
            reference = {"path": str(folder.base.resolve())}
        return _Base(folder.base, reference, folder.marker["fingerprint"], folder.family,
                     folder.base_name, folder)  # fmt: skip
    reference = base_reference(model, path)
    name = reference["repo_id"].rsplit("/", 1)[-1] if "repo_id" in reference else path.name
    return _Base(path, reference, fingerprint(path), detect_family(path), name)


def _questions(examples: list[Example]) -> dict[str, list[tuple[Example, Any]]]:
    """Each labelled question id with the examples asking it (parsed questions)."""
    asked: dict[str, list[tuple[Example, Any]]] = {}
    for example in examples:
        parsed = parse_request(example.request).questions
        for question_id in example.labels:
            asked.setdefault(question_id, []).append((example, parsed[question_id]))
    return asked


# What each kind that changes a part all questions share trains.
SHARED_PARTS = {
    "finetune": "the encoder",
    "head": "the decision head",
    "lora": "the network (through its adapters)",
}


def outside_warnings(kinds: list[str], head_only: bool = False) -> list[str]:
    """A fit that changes what every question goes through also changes the
    answers to questions outside its data, which keep their old calibration
    (readout and calibrate fits are per question and leave them alone)."""
    kind = kinds[0]
    if kind not in SHARED_PARTS:
        return []
    part = "the marker head" if kind == "finetune" and head_only else SHARED_PARTS[kind]
    degree = " (less than after a finetune)" if kind == "lora" else ""
    return [
        f"{kind} trains {part}, which every question goes through: answers to questions "
        f"outside this data change too{degree}, without a new calibration; to keep a "
        "question as it is, add data for it, e.g. as a source of a mix"
    ]


def _warnings(training: list[Example]) -> list[str]:
    """What makes a fit on ``training`` unreliable: few examples, rare options."""
    warnings = []
    if len(training) < MIN_EXAMPLES:
        warnings.append(
            f"only {len(training)} training examples ({MIN_EXAMPLES} or more recommended)"
        )
    for question_id, asked in _questions(training).items():
        counts = Counter(example.labels[question_id] for example, _ in asked)
        options = dict.fromkeys(o for _, question in asked for o in option_ids(question))
        rare = [f"{o} ({counts[o]})" for o in options if counts[o] < MIN_PER_OPTION]
        if rare:
            listed = ", ".join(rare[:5]) + (f" and {len(rare) - 5} more" if len(rare) > 5 else "")
            warnings.append(
                f"question {question_id!r}: fewer than {MIN_PER_OPTION} training examples "
                f"for {listed}"
            )
    return warnings


def label_counts(examples: list[Example]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {}
    for example in examples:
        for question_id, label in example.labels.items():
            counts.setdefault(question_id, Counter())[label] += 1
    return {qid: dict(sorted(c.items())) for qid, c in counts.items()}


def _question_kinds(examples: list[Example]) -> dict[str, tuple]:
    """Each labelled question's type and options, as the first example that
    labels it asks it: a choice's option ids, a score's level count."""
    kinds: dict[str, tuple] = {}
    for example in examples:
        for question_id in example.labels:
            if question_id in kinds:
                continue
            question = example.request["questions"][question_id]
            kind = question.get("type")
            criteria = question.get("criteria")
            if kind == "choice":
                options: tuple = (
                    tuple(sorted(criteria)) if isinstance(criteria, dict | list) else ()
                )
            elif kind == "score":
                options = (len(criteria) if isinstance(criteria, list) else 0,)
            else:
                options = ()
            kinds[question_id] = (kind, options)
    return kinds


def report_mismatch(
    train: list[Example],
    report: list[Example],
    train_name: str,
    report_name: str,
    more: bool = False,
) -> str | None:
    """Why ``report`` cannot score a fit on ``train``: other labelled questions,
    or the same question with another type or other options; None when it can.
    ``more``: the report may label questions the training data does not (a
    mix's report split, with its held-out sources' questions)."""
    ours, theirs = _question_kinds(train), _question_kinds(report)
    if set(ours) != set(theirs) and not (more and set(ours) <= set(theirs)):
        return (
            f"{report_name} labels other questions than {train_name}: "
            f"{', '.join(sorted(theirs)) or 'none'} against {', '.join(sorted(ours))}"
        )
    for question_id in sorted(ours):
        (kind, options), (their_kind, their_options) = ours[question_id], theirs[question_id]
        if kind != their_kind:
            return (
                f"question {question_id} is a {kind} in {train_name} "
                f"but a {their_kind} in {report_name}"
            )
        if options != their_options:
            if kind == "score":
                return (
                    f"question {question_id} has {options[0]} levels in {train_name} "
                    f"but {their_options[0]} in {report_name}"
                )
            return (
                f"question {question_id} has other options in {report_name} "
                f"({', '.join(their_options)}) than in {train_name} ({', '.join(options)})"
            )
    return None


def shared_states(train: list[Example], report: list[Example]) -> int:
    """How many examples of ``report`` have a state (with the same images, as
    their files or data URLs) that is also in ``train``: examples the report
    would score although the fit learned from them."""

    def key(example: Example) -> str:
        images = example.request.get("images") or []
        return json.dumps([example.request.get("state"), images], sort_keys=True, default=str)

    seen = {key(example) for example in train}
    return sum(1 for example in report if key(example) in seen)


def check_calibration(calibration: str, kinds: list[str]) -> list[str]:
    """The kinds a run goes through with the ``calibration`` choice (``none``
    drops the closing ``calibrate``); ``ValueError`` for an unknown choice or
    ``none`` with nothing else to fit."""
    if calibration not in CALIBRATIONS:
        raise ValueError(
            f"the calibration is one of {', '.join(CALIBRATIONS)}, not {calibration!r}"
        )
    if calibration != "none":
        return kinds
    if kinds == ["calibrate"]:
        raise ValueError(
            "a calibrate fit with no calibration would change nothing; pick another method "
            "or another calibration"
        )
    return [kind for kind in kinds if kind != "calibrate"]


def _uses_bias(calibration: str, labels: list[str], options: list[str], trained: bool) -> bool:
    """Whether the closing calibration fits per-option biases for a question whose
    calibration examples have ``labels`` (the hard ones, soft labels' most
    likely); ``trained``: after a kind that trains."""
    if calibration == "full":
        return True
    if calibration == "temperature" or trained:
        return False
    counts = Counter(labels)
    return min(counts[option] for option in options) >= BIAS_MIN_PER_OPTION


def _calibrations(
    scored: list[Scored], fit: Fit, calibration: str = "full", trained: bool = False
) -> tuple[Fit, dict[str, str]]:
    """A calibration per fitted question (same id, type and options) on ``scored``,
    added to ``fit``; biases where every example asks it the same way and the
    ``calibration`` choice wants them (see ``CALIBRATIONS``; ``trained``: after
    a kind that trains). Also which one
    each question id got: ``full`` (with biases) or ``temperature``."""
    used: dict[str, str] = {}
    groups: dict[tuple, tuple[FitQuestion, list[tuple[Scored, str]]]] = {}
    for item in scored:
        if item.raw is None:
            continue
        for question_id in item.example.labels:
            fitted_question = FitQuestion.of(question_id, item.request.questions[question_id])
            key = (question_id, fitted_question.type, tuple(fitted_question.options))
            groups.setdefault(key, (fitted_question, []))[1].append((item, question_id))
    for fitted_question, rows in groups.values():
        options = fitted_question.options
        probabilities = [[item.raw[qid][o] for o in options] for item, qid in rows]
        labels = [item.example.gold(qid, options) for item, qid in rows]
        wordings = {
            json.dumps(item.request.questions[qid].model_dump(), sort_keys=True, default=str)
            for item, qid in rows
        }
        hard = [item.example.labels[qid] for item, qid in rows]
        bias = len(wordings) == 1 and _uses_bias(calibration, hard, options, trained)
        fit.calibrations[fit.add(fitted_question)] = fit_calibration(probabilities, labels, bias)
        # A question asked in several ways (or with other options) gets a calibration
        # per way; it counts as full when any of them has biases.
        if used.get(fitted_question.id) != "full":
            used[fitted_question.id] = "full" if bias else "temperature"
    return fit, used


@dataclass
class _Rows:
    """A fitted question's readout inputs: the first example's features (whose
    rows, groups and temperature every example must share) and each part's
    hidden states and golds (``Example.gold``)."""

    question: FitQuestion
    features: Any  # the first example's Features
    parts: dict[str, tuple[list, list]]
    varies: bool = False

    def same(self, other) -> bool:
        first = self.features
        return (
            other.option_ids == first.option_ids
            and other.groups == first.groups
            and other.temperature == first.temperature
            and other.rows.shape == first.rows.shape
            and bool(mx.array_equal(other.rows, first.rows))
        )


def _readouts(fit_part: list[Scored], dev_part: list[Scored], emit, cancelled, rest: float):
    """A readout per fitted question, trained on the fit part's features and picked
    on dev's; the fit and a report per question."""
    from .readout import fit_readout, search_steps

    questions: dict[tuple, _Rows] = {}
    for part, scored in (("fit", fit_part), ("dev", dev_part)):
        for item in scored:
            if item.features is None:
                continue  # refused
            for question_id in item.example.labels:
                fitted_question = FitQuestion.of(question_id, item.request.questions[question_id])
                features = item.features[question_id]
                key = (question_id, fitted_question.type, tuple(fitted_question.options))
                entry = questions.setdefault(
                    key, _Rows(fitted_question, features, {"fit": ([], []), "dev": ([], [])})
                )
                entry.varies = entry.varies or not entry.same(features)
                entry.parts[part][0].append(features.hidden)
                # The rows are in the family's order of the options.
                entry.parts[part][1].append(item.example.gold(question_id, features.option_ids))
    fit = Fit([])
    report = []
    total = search_steps() * len(questions)
    started = time.perf_counter()
    offset = 0
    for entry in questions.values():
        question = entry.question
        (fit_hidden, fit_labels), (dev_hidden, dev_labels) = entry.parts.values()
        row: dict[str, Any] = {
            "question": question.id,
            "options": question.options,
            "fit": len(fit_labels),
            "dev": len(dev_labels),
        }
        reason = None
        if entry.varies:
            reason = "its examples score other tokens (the options are worded differently)"
        elif not fit_labels or not dev_labels:
            reason = "it needs examples in both the fit and the dev part"
        if reason is not None:
            emit(Event("train", message=f"warning: no readout for {question.id!r}: {reason}"))
            report.append(row | {"skipped": reason})
            offset += search_steps()
            continue

        def on_step(done: int, offset=offset) -> None:
            step = offset + done
            elapsed = time.perf_counter() - started
            eta = round(elapsed / step * (total - step) + rest, 1)
            emit(Event("train", step, total, eta_s=eta))

        features = entry.features
        readout, picked = fit_readout(
            features.option_ids,
            features.rows,
            features.groups,
            features.temperature,
            (mx.stack(fit_hidden), fit_labels),
            (mx.stack(dev_hidden), dev_labels),
            on_step,
            cancelled,
        )
        offset += search_steps()
        if readout is not None:
            fit.readouts[fit.add(question)] = readout
        report.append(row | picked.as_json())
        emit(Event("train", metrics=row | picked.as_json(), message=f"readout for {question.id!r}"))
    return fit, report


def _finetune(
    model, splits, epochs, head_only, seed, emit, cancelled, rest: float, early_stop: bool
):
    """Fine-tune the loaded model in place on the fit part (dev picks the epoch)."""
    from ..backend import Trainable
    from .finetune import Item, train

    backend = model.backend
    if not isinstance(backend, Trainable):
        raise ValueError(f"{backend.name} cannot be fine-tuned")

    refusals: list[DecisionError] = []

    def items(examples: list[Example]) -> list[Item]:
        result = []
        for example in examples:
            try:
                by_question = backend.items(model.check(example.request))
            except DecisionError as error:
                refusals.append(error)
                continue  # refused, as scoring would
            for question_id in example.labels:
                item = by_question[question_id]
                result.append(Item(item, example.gold(question_id, item.option_ids)))
        return result

    emit(Event("train", message="preparing the training examples"))
    fit_items, dev_items = items(splits.fit), items(splits.dev)
    if not fit_items and refusals:
        first = refusals[0]
        where = f" ({first.param})" if first.param else ""
        raise ValueError(
            f"no training examples to fine-tune on: {backend.name} refused all "
            f"{len(splits.fit)} training examples, the first with: {first.message}{where}"
        )
    on_step, on_epoch = _reporters(emit, rest)
    return train(
        backend,
        fit_items,
        dev_items,
        epochs=epochs,
        head_only=head_only,
        seed=seed,
        on_step=on_step,
        on_epoch=on_epoch,
        cancelled=cancelled,
        early_stop=early_stop,
    )


def _quantized(path: Path) -> bool:
    """Whether a model folder holds quantized weights (a converted copy)."""
    from ..registry import MARKER_FILE

    found = path / "config.json"
    config = json.loads(found.read_text()) if found.exists() else {}
    marker = path / MARKER_FILE
    mixed = json.loads(marker.read_text()).get("mixed") if marker.exists() else None
    return bool(config.get("quantization") or mixed)


def _start_readouts(origin: _Base) -> Fit | None:
    """The fitted base's question kinds (its readouts), when the base is a fitted model."""
    if origin.fitted is None:
        return None
    from ..fitted import read_fit

    return read_fit(origin.fitted.path, origin.fitted.marker)


def _lora(model, splits, origin: _Base, settings: dict, seed, emit, cancelled, rest: float,
          early_stop: bool, stopped=None, discarded=None, check_step=None):  # fmt: skip
    """Adapters and the fitted questions' readouts trained on the fit part (dev
    picks the check); the network holds the kept check's adapters afterwards.
    A family that answers from a head (Clef) trains it in the readouts'
    place, starting from a fitted base's head when the base is a head fit.
    ``settings``: epochs, learning rate, rank. While it trains, ``stopped()``
    ends the training and keeps the best dev check (the report's ``stopped``
    says where), and only ``discarded()`` cancels; before, both do
    (``cancelled``). ``check_step(tokens)`` checks the memory again with the
    largest step's counted tokens before the first step (it raises when the
    run does not fit)."""
    from ..backend import Adaptable, HeadAdaptable
    from ..models.readout import Readout
    from . import lora

    backend = model.backend
    if not isinstance(backend, Adaptable):
        raise ValueError(f"{backend.name} cannot be fitted with lora")
    heads = isinstance(backend, HeadAdaptable)
    start = None if heads else _start_readouts(origin)
    fit = Fit([])
    rows: list = []
    biases: list = []
    first: dict[int, Any] = {}
    varies: set[int] = set()
    refusals: list[DecisionError] = []

    def items(examples: list[Example]) -> list:
        result = []
        for example in examples:
            check_cancel_()
            try:
                request = model.check(example.request)
                passes = backend.training_passes(request)
            except DecisionError as error:
                refusals.append(error)
                continue  # refused, as scoring would
            for passed in passes:
                golds = {}
                for question_id, features in passed.questions.items():
                    if question_id not in example.labels:
                        continue
                    if heads:  # the head scores it: no rows of its own
                        gold = example.gold(question_id, features.option_ids)
                        golds[question_id] = (0, gold)
                        continue
                    question = FitQuestion.of(question_id, request.questions[question_id])
                    index = fit.add(question)
                    if index == len(rows):
                        found = _matching(start, question, features)
                        rows.append(found.rows if found is not None else features.rows)
                        width = len(features.groups)
                        biases.append(found.bias if found is not None else mx.zeros(width))
                        first[index] = features
                    elif not _same_rows(first[index], features):
                        varies.add(index)
                    golds[question_id] = (index, example.gold(question_id, features.option_ids))
                if golds:
                    result.append(lora.Item(passed, golds))
        return result

    def check_cancel_() -> None:
        if cancelled is not None and cancelled():
            raise Cancelled()

    emit(Event("train", message="preparing the training examples"))
    fit_items, dev_items = items(splits.fit), items(splits.dev)
    for index in sorted(varies):
        question = fit.questions[index]
        reason = "its examples score other tokens (the options are worded differently)"
        emit(Event("train", message=f"warning: {question.id!r} is not trained: {reason}"))
    if varies:
        fit_items, dev_items = (
            [
                lora.Item(item.passed, kept)
                for item in part
                if (kept := {q: g for q, g in item.golds.items() if g[0] not in varies})
            ]
            for part in (fit_items, dev_items)
        )
    if not fit_items:
        first_refusal = refusals[0] if refusals else None
        why = f": {first_refusal.message}" if first_refusal is not None else ""
        raise ValueError(f"no training examples to fit adapters on{why}")
    trained_passes = [item.passed for item in fit_items + dev_items]
    counted = plan.step_tokens(
        max((p.length for p in trained_passes if not p.images), default=0),
        max((p.length for p in trained_passes if p.images), default=0),
    )
    if check_step is not None:
        check_step(counted)
    rank = settings["rank"]
    head_start = None
    if heads:
        head_start = _fitted_head(origin)
        if head_start is not None:
            backend.load_head(head_start)
            emit(Event("train", message=f"the head starts from {origin.fitted.path.name}'s"))
    adapter_count = lora.add_adapters(backend, rank, seed=seed)
    trainee = lora.Trainee(backend.network(), rows, biases, backend.head if heads else None)
    on_step, on_epoch = _reporters(emit, rest)
    try:
        trained = lora.train(
            backend,
            trainee,
            fit_items,
            dev_items,
            epochs=settings["epochs"],
            learning_rate=settings["learning_rate"],
            seed=seed,
            early_stop=early_stop,
            on_step=on_step,
            on_epoch=on_epoch,
            on_check=_check_reporter(emit),
            cancelled=cancelled if stopped is None else discarded,
            stopped=stopped,
        )
    except Cancelled:
        if stopped is not None and stopped() and not (discarded is not None and discarded()):
            emit(Event("train", message="stopped before the first dev check: nothing to keep"))
        raise
    if trained.interrupted is not None:
        where, kept = trained.interrupted, trained.kept
        emit(
            Event(
                "train",
                metrics={"stopped": where, "kept": kept},
                message=f"stopped at step {where['step']:,}: finishing from the dev check at "
                f"step {kept['step']:,} (stop again to discard the run)",
            )
        )
    for index, (row, bias) in enumerate(trained.readouts):
        if index not in varies:
            fit.readouts[index] = Readout(list(first[index].option_ids), row, bias)
    report = {
        "epochs": trained.epochs,
        "checks": trained.checks,
        "kept": trained.kept,
        "stopped_early": trained.stopped,
        **({"stopped": trained.interrupted} if trained.interrupted is not None else {}),
        "rank": rank,
        "scale": lora.scale_for(rank),
        "learning_rate": settings["learning_rate"],
        "targets": "mlp",
        "adapter_parameters": adapter_count,
        "trainable_parameters": trained.parameters,
        "examples": trained.examples,
        "seconds_per_example": round(trained.seconds / max(trained.passes, 1), 5),
        "step_tokens": counted,
    }
    tensors = {f"lora.{name}": value for name, value in trained.adapters.items()}
    tensors["lora.scale"] = mx.array(lora.scale_for(rank), dtype=mx.float32)
    if heads:
        from mlx.utils import tree_flatten

        head = dict(tree_flatten(backend.head.parameters()))
        tensors |= {f"head.{name}": value for name, value in head.items()}
        report["head_parameters"] = sum(value.size for value in head.values())
        report["head_start"] = "fitted" if head_start is not None else "release"
    return fit, tensors, report


def _fitted_head(origin: _Base) -> Path | None:
    """The fitted base's ``fit.safetensors`` when the base is a head fit: its head
    is where a LoRA fit's starts. (A LoRA fit's head belongs to its adapters,
    which a new fit does not keep, so it starts from the release's.)"""
    if origin.fitted is None:
        return None
    from ..fitted import FIT_FILE

    kinds = origin.fitted.kinds
    return origin.fitted.path / FIT_FILE if "head" in kinds and "lora" not in kinds else None


def _matching(start: Fit | None, question: FitQuestion, features):
    """The fitted base's readout for ``question``, if it has one that fits ``features``."""
    if start is None or question not in start.questions:
        return None
    found = start.readouts.get(start.questions.index(question))
    if found is None or found.rows.shape != features.rows.shape:
        return None
    return found


def _same_rows(first, other) -> bool:
    return (
        other.option_ids == first.option_ids
        and other.groups == first.groups
        and other.temperature == first.temperature
        and other.rows.shape == first.rows.shape
        and bool(mx.array_equal(other.rows, first.rows))
    )


def _reporters(emit, rest: float):
    """``on_step`` and ``on_epoch`` callbacks of an epoch-based kind, as events;
    ``rest`` is the seconds left after training."""
    started = time.perf_counter()

    def on_step(step: int, total: int, loss: float) -> None:
        elapsed = time.perf_counter() - started
        eta = round(elapsed / step * (total - step) + rest, 1)
        emit(Event("train", step, total, metrics={"loss": round(loss, 4)}, eta_s=eta))

    def on_epoch(row: dict) -> None:
        message = f"epoch {row['epoch']}: loss {row['loss']}"
        if row.get("dev_loss") is not None:
            message += f", dev loss {row['dev_loss']}"
        if row.get("stopped"):
            message += "; stopping early (dev loss rose)"
        emit(Event("train", metrics=row, message=message))

    return on_step, on_epoch


def _check_reporter(emit):
    """``on_check`` of a LoRA fit, as an event: the dev loss at one of its checks."""

    def on_check(check: dict) -> None:
        message = (
            f"dev check {check['check']} at step {check['step']:,} "
            f"({check['epochs']:g} epochs): dev loss {check['dev_loss']}"
        )
        if check["best"]:
            message += ", the best so far"
        if check["stopped"]:
            message += "; stopping early (two checks in a row worse than the best)"
        metrics = {
            "check": check["check"],
            "checked_step": check["step"],
            "epochs": check["epochs"],
            "dev_loss": check["dev_loss"],
            "best": check["best"],
        }
        emit(Event("train", metrics=metrics, message=message))

    return on_check


def _size(count: int) -> str:
    return f"{count / 1e9:.1f} GB" if count >= 1e9 else f"{max(count / 1e6, 0.1):.1f} MB"


def states_folder(output: Path) -> Path:
    """Where a fit to ``output`` keeps the hidden states while it trains."""
    return output.parent / f".{output.name}.states"


def leftovers(output: str | Path) -> tuple[Path, Path]:
    """What a fit to ``output`` writes on the way and removes (or renames into
    place) at its end: a process stopped mid-run leaves these behind."""
    output = Path(output)
    return partial_folder(output), states_folder(output)


def _store(model, output: Path, examples: list[Example], emit):
    """A store for the hidden states of ``examples`` beside ``output``, once their
    size is known (and shown) and the disk has room for it."""
    from .head import StateStore

    size = 0
    for example in examples:
        try:
            size += model.backend.head_size(model.check(example.request))
        except DecisionError:
            continue  # refused: nothing stored
    folder = states_folder(output)
    folder.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder.parent).free
    if size + DISK_MARGIN > free:
        raise ValueError(
            f"the hidden states need about {_size(size)} on disk in {folder.parent}, "
            f"where {_size(free)} are free"
        )
    emit(
        Event(
            "check",
            metrics={"states_gb": round(size / 1e9, 2)},
            message=f"storing the hidden states: about {_size(size)} in {folder}, "
            "removed afterwards",
        )
    )
    return StateStore(folder)


def _head(
    backend,
    store,
    fit_part: list[Scored],
    dev_part: list[Scored],
    epochs,
    seed,
    emit,
    cancelled,
    early_stop,
):
    """Train the head in place on the fit part's stored states (dev picks the epoch)."""
    from ..backend import HeadTrainable
    from .head import Item, train

    if not isinstance(backend, HeadTrainable):
        raise ValueError(f"{backend.name} has no head to fit")

    def items(scored: list[Scored]) -> list[Item]:
        result = []
        for item in scored:
            if item.state is None:
                continue  # refused
            questions = store.inputs[item.state].questions
            index = {question.question_id: i for i, question in enumerate(questions)}
            labels = {
                index[question_id]: item.example.gold(
                    question_id, questions[index[question_id]].option_ids
                )
                for question_id in item.example.labels
            }
            result.append(Item(item.state, labels))
        return result

    on_step, on_epoch = _reporters(emit, 1.0)
    return train(
        backend,
        store,
        items(fit_part),
        items(dev_part),
        epochs=epochs,
        seed=seed,
        on_step=on_step,
        on_epoch=on_epoch,
        cancelled=cancelled,
        early_stop=early_stop,
    )


def _compact(metrics: dict[str, dict]) -> dict[str, dict]:
    keys = ("accuracy", "macro_f1", "ece", "mae", "log_loss")
    return {key: metrics[key] for key in keys if metrics.get(key) is not None}


@dataclass
class Prepared:
    """What a fit starts from, read and checked before any model loads: the
    base, the data (and validation data), the splits and the data's warnings."""

    origin: _Base
    source: Data
    held: Data | None
    splits: Any
    warnings: list[str]
    load_options: dict

    @property
    def family(self) -> str:
        return self.origin.family.name

    def estimate(self, kinds: list[str], head_only: bool) -> plan.Estimate:
        """Peak memory and disk of a run with ``kinds``."""
        return plan.estimate(kinds, self.origin.path, self.load_options, self.splits, head_only)

    def extra(self, kinds: list[str], head_only: bool, step: int | None = None) -> int:
        """Memory the kinds need beyond the model's weights; ``step`` is a LoRA
        fit's largest step in tokens once its passes are counted (else guessed)."""
        every = self.splits.holdout + self.splits.fit + self.splits.dev
        questions = plan.labelled(every)
        tokens = kept = 0
        path, options = self.origin.path, self.load_options
        if "head" in kinds:
            tokens = max(plan.head_tokens(every, path, options), default=0)
        if "lora" in kinds:
            tokens = plan.lora_step_tokens(every, path, options) if step is None else step
            _, kept = plan.lora_tokens(self.splits.fit + self.splits.dev, path, options)
        return max(
            plan.kind_bytes(kind, path, options, head_only, questions, tokens, kept)
            for kind in kinds
        )


def _sources(before: dict, after: dict, training: list[Example]) -> dict[str, dict]:
    """A mix's report per source: ``held_out`` (no training example came from
    it) and per question its metrics before and after."""
    trained = {example.source for example in training}
    after_by_source = source_summary(after)
    return {
        name: {
            "held_out": name not in trained,
            "questions": {
                question_id: {"before": metrics, "after": after_by_source[name][question_id]}
                for question_id, metrics in questions.items()
            },
        }
        for name, questions in source_summary(before).items()
    }


def report_data(data, validation, holdout: float | None):
    """What scores a fit's report, as ``(validation, holdout)``: either as given;
    with neither, a dataset folder's report split if it has one, else a fifth
    of the data (as ``training fit --data FOLDER`` does)."""
    if validation is None and holdout is None and not isinstance(data, list):
        from ..data.dataset import report_split

        validation = report_split(data)
    return validation, plan.DEFAULT_HOLDOUT if holdout is None else holdout


def prepare(
    base: str | Path,
    data: str | Path | list[Example],
    *,
    validation: str | Path | list[Example] | None = None,
    holdout: float | None = None,
    seed: int = 0,
    load_options: dict | None = None,
) -> Prepared:
    """Read the data and find the base, as a fit's check stage does (no model
    loads); ``validation`` and ``holdout`` as in ``fit``. A base no fit takes
    (H2O-Lightning v2.0) is refused."""
    load_options = dict(load_options or {})
    validation, holdout = report_data(data, validation, holdout)
    source = read_data(data)
    held = read_data(validation, "report") if validation is not None else None
    origin = _base(base)
    if origin.family.name == "h2o":
        from ..models.h2o import cygnet
        from ..models.h2o.model import V2_NOT_FITTED

        if cygnet.is_cygnet(origin.path):
            raise ValueError(V2_NOT_FITTED)
    check_options(origin.family, load_options)
    if origin.fitted is not None and load_options.get("reading") is None:
        # A fit is replaced in the reading it was made in, unless another is asked for.
        load_options = base_options(origin.fitted, load_options)
    refuse_images(origin.path, source.examples + (held.examples if held else []), load_options)
    splits = training_splits(
        source.examples,
        holdout=holdout,
        validation=held.examples if held is not None else None,
        seed=seed,
    )
    warnings = _warnings(splits.fit + splits.dev)
    return Prepared(origin, source, held, splits, warnings, load_options)


def check_memory(
    prepared: Prepared, kinds: list[str], head_only: bool, step: int | None = None
) -> int:
    """Refuse a run over the working set, naming the smaller runs that would fit;
    returns the bytes it needs. ``step``: a LoRA fit's counted step tokens."""
    origin = prepared.origin
    try:
        return check_fits(
            origin.path,
            prepared.load_options,
            name=origin.name,
            extra=prepared.extra(kinds, head_only, step),
            source=str(origin.path),
            extra_for="training",
            override=None,
        )
    except ModelTooLargeError as error:
        smaller = []
        if "finetune" in kinds and not head_only:
            smaller.append(("training the head alone (--head-only", kinds, True))
        if "lora" in kinds:  # the family's own kind: a readout fit, Clef's head fit
            main = plan.MAIN_KIND.get(origin.family.name, "readout")
            lighter = [kind if kind != "lora" else main for kind in kinds]
            smaller.append((f"a {main} fit (--method {main}", lighter, False))
        if kinds != ["calibrate"]:
            smaller.append(("a calibration alone (--method calibrate", ["calibrate"], False))
        weights = required_bytes(origin.path, prepared.load_options)
        fitting = [
            f"{what}, about {gb(weights + prepared.extra(other, only))})"
            for what, other, only in smaller
            if weights + prepared.extra(other, only) <= error.available
        ]
        if not fitting:
            raise
        message = f"{error} What would fit: {' or '.join(fitting)}."
        raise ModelTooLargeError(message, error.required, error.available) from None


def fit(
    base: str | Path,
    data: str | Path | list[Example],
    *,
    output: str | Path,
    method: str = "auto",
    validation: str | Path | list[Example] | None = None,
    holdout: float | None = None,
    seed: int = 0,
    epochs: int | None = None,
    head_only: bool = False,
    early_stop: bool = True,
    calibration: str = "auto",
    learning_rate: float | None = None,
    rank: int | None = None,
    on_event: Callable[[Event], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    stop: Callable[[], bool] | None = None,
    overwrite: bool = False,
    **load_options,
) -> FitResult:
    """Fit ``base`` (a model folder or repo id, or a fitted model, whose fit is
    replaced) on labelled ``data`` (a JSON lines file or examples) and write the
    fitted model to ``output``.

    ``method`` is a kind (``calibrate``, ``readout``, ``head``, ``finetune``)
    or ``auto``, the family's usual kind; a run ends with the closing
    ``calibration`` (``auto``, ``full``, ``temperature`` or ``none``).
    ``validation`` scores the report instead of a ``holdout`` share of the
    data (seeded with ``seed``, stratified by label); with neither, a
    dataset folder's report split scores it, else a fifth of the data. ``epochs`` is for the
    kinds that train in epochs (at most: with ``early_stop`` an epoch worse on
    dev than the best before it ends the training; the best is kept either
    way); ``head_only`` fine-tunes the marker head without the encoder.
    ``calibration`` is the closing calibration (``auto``, ``full``,
    ``temperature`` or ``none``, see ``CALIBRATIONS``; ``none`` with
    ``method="calibrate"`` is refused). ``on_event`` receives the progress;
    ``cancel()`` (a callable, or a ``threading.Event``) stops the run at the
    next step with ``Cancelled``. ``stop()`` (the same) ends a ``lora`` fit's
    training at the next step once it has checked its dev loss, and the run
    finishes from the best check (calibration, scoring, the folder; the
    report's ``training.stopped`` says where); before the first check, and
    for the other kinds, it cancels. ``load_options`` go to the base's loader.

    Raises ``DataError`` for unusable data (naming the line), ``ValueError``
    for a kind the family does not take, ``ModelTooLargeError`` when the run
    would not fit in memory and ``FileExistsError`` for an existing
    ``output`` (unless ``overwrite``).
    """
    started = time.perf_counter()
    seconds: dict[str, float] = {}
    stage_start = started
    discarded = getattr(cancel, "is_set", cancel)
    stopped = getattr(stop, "is_set", stop)
    keeping = False  # a stop ended the training with a dev check kept: the run finishes

    def cancelled() -> bool:
        """The run is to end with nothing written: ``cancel``, or a ``stop``
        with nothing to keep."""
        if discarded is not None and discarded():
            return True
        return stopped is not None and stopped() and not keeping

    def emit(event: Event) -> None:
        if on_event is not None:
            on_event(event)

    def check_cancel() -> None:
        if cancelled():
            raise Cancelled()

    def finish_stage(stage: str) -> None:
        nonlocal stage_start
        now = time.perf_counter()
        seconds[stage] = round(seconds.get(stage, 0.0) + now - stage_start, 2)
        stage_start = now

    # Check: everything that can fail before the model loads.
    emit(Event("check", message="reading the data"))
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists (pass overwrite to replace it)")
    validation, holdout = report_data(data, validation, holdout)
    prepared = prepare(
        base, data, validation=validation, holdout=holdout, seed=seed, load_options=load_options
    )
    source, held, origin, splits = prepared.source, prepared.held, prepared.origin, prepared.splits
    load_options = prepared.load_options
    if origin.path.resolve().is_relative_to(output.resolve()):
        # An export's weights are inside it: replacing the folder would remove them.
        raise ValueError(
            f"{output} holds the weights this fit starts from ({origin.path}); "
            "write the fitted model to another folder"
        )
    kinds = check_calibration(calibration, plan.resolve(origin.family.name, method))
    if head_only and "finetune" not in kinds:
        raise ValueError("head_only applies to finetune")
    if (learning_rate is not None or rank is not None) and "lora" not in kinds:
        raise ValueError("learning_rate and rank apply to lora")
    if "lora" in kinds and _quantized(origin.path):
        raise ValueError(
            f"{origin.name} is a quantized copy; a lora fit trains on unquantized weights "
            "(fit the model it was converted from)"
        )
    if rank is not None and rank < 1:
        raise ValueError(f"rank must be 1 or more, not {rank}")
    if learning_rate is not None and not learning_rate > 0:
        raise ValueError(f"learning_rate must be more than 0, not {learning_rate}")
    training = splits.fit + splits.dev
    warnings = prepared.warnings + outside_warnings(kinds, head_only)
    for warning in warnings:
        emit(Event("check", message=f"warning: {warning}"))
    trainer = kinds[0] if kinds[0] != "calibrate" else None
    if epochs is None:
        epochs = plan.EPOCHS.get(trainer or "", 3)
    estimate = prepared.estimate(kinds, head_only)
    check_memory(prepared, kinds, head_only)
    emit(
        Event(
            "check",
            metrics={
                "examples": len(source.examples),
                "holdout": len(splits.holdout),
                "fit": len(splits.fit),
                "dev": len(splits.dev),
                "labels": label_counts(training),
                "kinds": kinds,
                "method": method,
                "lora_offered": origin.family.name in plan.LORA_FAMILIES,
                "family": origin.family.name,
                "estimate": estimate.as_json(),
                "source": source.source,
                "validation": held.source if held is not None else None,
            },
            message=f"loading {origin.name}",
        )
    )
    check_cancel()
    model: DecisionModel = load(origin.path, check_memory=False, **load_options)
    model.backend.name = origin.name
    finish_stage("check")

    # Scoring passes: the holdout, then the training part (calibrate alone, and
    # the readout and head fits, which read the kept features or stored states
    # again) or, after fine-tuning, dev and the holdout again.
    reads, stores = trainer == "readout", trainer == "head"
    # The kinds that change the network: dev and the holdout are scored again.
    again = trainer in ("finetune", "lora")
    passes = splits.holdout + (splits.dev + splits.holdout if again else training)
    clock = Clock(sum(plan.request_tokens(example) for example in passes))

    def scoring(stage: str, examples: list[Example], features: bool = reads) -> list[Scored]:
        def on_step(done: int, example: Example) -> None:
            clock.step(plan.request_tokens(example))
            emit(Event(stage, done, len(examples), eta_s=clock.eta()))

        clock.start()
        try:
            return score(model, examples, on_step, cancelled, features=features, store=store)
        finally:
            clock.stop()
            finish_stage(stage)

    store = _store(model, output, passes, emit) if stores else None
    try:
        holdout_scored = scoring("before", splits.holdout)
        unfitted = FittedBackend(origin.name, model.backend, Fit([]), origin.reference)
        before_records = records(holdout_scored, unfitted.adjust)
        before = summary(before_records)
        emit(Event("before", metrics=before))
        tensors: dict = {}
        training_report = None
        adapter_meta = None
        fit_ = Fit([])
        if not again:
            training_scored = scoring("features", training)
            if all(item.raw is None for item in training_scored):
                reason = training_scored[0].refused if training_scored else "no examples"
                raise ValueError(f"{origin.name} answered none of the training examples ({reason})")
            calibration_scored, after_scored = training_scored, holdout_scored
        if reads:
            fit_part, dev_part = (
                training_scored[: len(splits.fit)],
                training_scored[len(splits.fit) :],
            )
            fit_, questions_report = _readouts(fit_part, dev_part, emit, cancelled, rest=1.0)
            finish_stage("train")
            training_report = {"questions": questions_report}
            # The fitted rows read the kept features: dev fits the calibration, the
            # holdout scores the report.
            reader = FittedBackend(output.name, model.backend, fit_, origin.reference)
            calibration_scored = reread(dev_part, reader.readouts)
            after_scored = reread(holdout_scored, reader.readouts)
        elif trainer == "head":
            fit_part, dev_part = (
                training_scored[: len(splits.fit)],
                training_scored[len(splits.fit) :],
            )
            trained = _head(
                model.backend, store, fit_part, dev_part, epochs, seed, emit, cancelled, early_stop
            )
            finish_stage("train")
            tensors = trained.tensors
            training_report = {
                "epochs": trained.epochs,
                "best_epoch": trained.best,
                "stopped_early": trained.stopped,
            }
            # The trained head reads the stored states: dev fits the calibration, the
            # holdout scores the report.
            calibration_scored = rehead(dev_part, store, model.backend)
            after_scored = rehead(holdout_scored, store, model.backend)
        elif trainer == "lora":
            from . import lora

            rest = clock.eta() or 0.0
            settings = {
                "epochs": epochs,
                "learning_rate": lora.LEARNING_RATE if learning_rate is None else learning_rate,
                "rank": lora.RANK if rank is None else rank,
            }
            guessed = prepared.extra(kinds, head_only)

            def check_step(tokens: int) -> None:
                needed = check_memory(prepared, kinds, head_only, step=tokens)
                if prepared.extra(kinds, head_only, step=tokens) > guessed:
                    emit(
                        Event(
                            "train",
                            message=f"the largest training step holds {tokens:,} tokens, more "
                            f"than estimated: about {gb(needed)} at the peak",
                        )
                    )

            fit_, tensors, training_report = _lora(
                model, splits, origin, settings, seed, emit, cancelled, rest, early_stop,
                stopped=stopped, discarded=discarded, check_step=check_step,
            )  # fmt: skip
            keeping = "stopped" in training_report
            adapter_meta = {
                "rank": settings["rank"],
                "scale": training_report["scale"],
                "targets": "mlp",
            }
            finish_stage("train")
            # The adapted network and the trained readouts (or head): dev fits
            # the calibration, the holdout scores the report.
            if isinstance(model.backend, Readable):
                reader = FittedBackend(output.name, model.backend, fit_, origin.reference)
                calibration_scored = reread(scoring("calibrate", splits.dev, True), reader.readouts)
                after_scored = reread(scoring("after", splits.holdout, True), reader.readouts)
            else:
                calibration_scored = scoring("calibrate", splits.dev)
                after_scored = scoring("after", splits.holdout)
            training_scored = calibration_scored  # what the report counts: dev, as trained
        elif trainer is not None:
            # After training, dev and the holdout are scored again at the speed the
            # holdout was scored before.
            rest = clock.eta() or 0.0
            trained = _finetune(
                model, splits, epochs, head_only, seed, emit, cancelled, rest, early_stop
            )
            finish_stage("train")
            tensors = trained.tensors
            training_report = {
                "head_only": head_only,
                "epochs": trained.epochs,
                "best_epoch": trained.best,
                "stopped_early": trained.stopped,
            }
            # The trained model: dev fits the calibration, the holdout scores the report.
            calibration_scored = scoring("calibrate", splits.dev)
            after_scored = scoring("after", splits.holdout)
            training_scored = calibration_scored  # what the report counts: dev, as trained
    finally:
        if store is not None:
            store.remove()

    check_cancel()
    used: dict[str, str] = {}
    if calibration == "none":
        emit(Event("calibrate", message="no closing calibration (calibration none)"))
    else:
        emit(Event("calibrate", message="fitting the calibration"))
        fit_, used = _calibrations(calibration_scored, fit_, calibration, trainer is not None)
    fit_.kinds = kinds
    finish_stage("calibrate")

    fitted = FittedBackend(output.name, model.backend, fit_, origin.reference)
    after_records = records(after_scored, fitted.adjust)
    after = summary(after_records)
    questions = {
        question_id: {"before": before[question_id], "after": after[question_id]}
        for question_id in before
    }
    sources = _sources(before_records, after_records, training)
    emit(Event("after", metrics=questions))
    finish_stage("after")

    check_cancel()
    emit(Event("write", message=f"writing {output}"))
    options = {
        "method": method,
        "kinds": kinds,
        "seed": seed,
        "holdout": holdout if held is None else None,
        "validation": (held.source or "examples") if held is not None else None,
        "epochs": epochs,
        "head_only": head_only,
        "early_stop": early_stop,
        "calibration": calibration,
        **(
            {"learning_rate": training_report["learning_rate"], "rank": adapter_meta["rank"]}
            if adapter_meta
            else {}
        ),
        "load_options": {
            key: value if isinstance(value, (bool, int, float, str, type(None))) else str(value)
            for key, value in load_options.items()
        },
    }
    report = {
        "version": __version__,
        "base": {
            **origin.reference,
            "name": origin.name,
            "family": origin.family.name,
            "precision": getattr(model.backend, "precision", None),
        },
        "options": options,
        "data": {
            "file": source.source,
            "sha256": source.sha256,
            "examples": len(source.examples),
            "holdout": len(splits.holdout),
            "fit": len(splits.fit),
            "dev": len(splits.dev),
            "labels": label_counts(training),
            "refused": sum(item.raw is None for item in holdout_scored + training_scored),
            "truncated": sum(item.truncated for item in holdout_scored + training_scored),
        },
        "estimate": estimate.as_json(),
        "warnings": warnings,
        "questions": questions,
        **({"sources": sources} if sources else {}),
        "training": training_report,
        "calibration": {"choice": calibration, "questions": used},
        "calibrations": [
            {
                "question": question.id,
                "options": question.options,
                "temperature": round(fit_.calibrations[i].temperature, 6),
                "bias": fit_.calibrations[i].bias,
            }
            for i, question in enumerate(fit_.questions)
            if i in fit_.calibrations
        ],
        "seconds": seconds,
    }
    fit_.meta = {
        "metrics": {
            question_id: {
                "n": entry["before"]["n"],
                "before": _compact(entry["before"]),
                "after": _compact(entry["after"]),
            }
            for question_id, entry in questions.items()
        },
        "seed": seed,
        "calibration": {"choice": calibration, "questions": used},
        "data": source.sha256,
        "version": __version__,
        **({"lora": adapter_meta} if adapter_meta else {}),
        # H2O-Lightning and Nemotron: the mode the features were read in, served so.
        **({"reading": reading} if (reading := getattr(model.backend, "reading", None)) else {}),
    }
    finish_stage("write")
    report["seconds"]["total"] = round(time.perf_counter() - started, 2)
    path = write_fitted(
        output,
        family=origin.family.name,
        base=origin.reference,
        base_fingerprint=origin.fingerprint,
        fit=fit_,
        tensors=tensors,
        report=report,
        overwrite=overwrite,
    )
    emit(Event("done", metrics=questions, message=f"wrote {path}"))
    return FitResult(path, kinds, report)
