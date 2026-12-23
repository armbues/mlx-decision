"""The ``mlx-decision`` command."""

import functools
import json
import os
import re
import sys
from contextlib import ExitStack, nullcontext, suppress
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from .errors import DecisionError, PlatformError

app = typer.Typer(
    help="Run and fine-tune decision models on Apple Silicon.\n\n"
    "Defaults for some flags (-m, --default-model, --memory-budget, --host, --port) can "
    "be set in ~/.mlx-decision/config.toml; MLX_DECISION_HOME moves the folder. With "
    "models_dir set there, -m takes the name of a model in that folder.",
    no_args_is_help=True,
    add_completion=False,
)

QUESTION_ID = re.compile(r"[\w.\-]+")
BAR_WIDTH = 24
LEGEND_WIDTH = 48


def show_version(value: bool) -> None:
    if value:
        from . import __version__

        typer.echo(f"mlx-decision {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=show_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    pass


def fail(message: str) -> None:
    RUN.end("error", message)  # with --events, the run's last line
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(1)


class EventRun:
    """The ``--events`` run of this process: whether it prints events, and whether
    its last line (``done``, ``error`` or ``cancelled``) is out. Whatever ends
    the run, it ends with one such line (``end``)."""

    def __init__(self) -> None:
        self.on = False
        self.ended = False

    def start(self, on: bool) -> None:
        self.on, self.ended = on, False

    def end(self, stage: str, message: str) -> None:
        """Print the last line, unless events are off or it is out already."""
        if self.on and not self.ended:
            echo_event(stage_event(stage, message))


RUN = EventRun()


def ends_with_an_event(command):
    """For a command with ``--events``: a run that stops some other way than by
    its own last line still ends with one, ``cancelled`` for Ctrl-C (or exit
    130), ``error`` for a failure. A run its arguments refuse (exit 2) prints
    nothing."""

    @functools.wraps(command)
    def run(*args, **kwargs):
        RUN.start(bool(kwargs.get("events")))
        try:
            return command(*args, **kwargs)
        except KeyboardInterrupt:
            RUN.end("cancelled", "stopped")
            raise
        except typer.Exit as stop:
            if stop.exit_code == 130:
                RUN.end("cancelled", "stopped")
            elif stop.exit_code:
                RUN.end("error", "the run failed")
            raise
        except typer.TyperException:
            raise  # wrong usage: refused, not run
        except Exception as error:
            RUN.end("error", str(error) or type(error).__name__)
            raise
        finally:
            RUN.on = False

    return run


DEBUG_VARIABLE = "MLX_DECISION_DEBUG"


def entry() -> None:
    """``mlx-decision``: the commands, with an unexpected failure shown as
    ``error: ...`` (exit 1) instead of a traceback; ``MLX_DECISION_DEBUG=1``
    shows the traceback."""
    try:
        app(prog_name="mlx-decision")
    except Exception as error:
        if os.environ.get(DEBUG_VARIABLE) == "1":
            raise
        message = str(error) or type(error).__name__
        typer.echo(f"error: {message} (MLX_DECISION_DEBUG=1 shows where)", err=True)
        sys.exit(1)


def renamed(new_value, old_value, new: str, old: str):
    """A flag's value under its new name or its old, hidden one, which still works
    and warns on stderr (never as an event); both at once is an error."""
    if old_value is None:
        return new_value
    if new_value is not None:
        raise typer.BadParameter(f"{old} is the old name of {new}: pass one", param_hint=new)
    typer.echo(f"warning: {old} is now {new}; the old name works until 2.0", err=True)
    return old_value


def read_config():
    """The config file's values; its warnings go to stderr, an error ends the command."""
    from .config import ConfigError, load

    try:
        config = load()
    except ConfigError as error:
        fail(str(error))
    for warning in config.warnings:
        typer.echo(f"warning: {warning}", err=True)
    return config


def config_default(config) -> str | None:
    """The model a one-model command loads without -m (None: the file names none)."""
    from .config import ConfigError

    try:
        return config.default_reference()
    except ConfigError as error:
        fail(str(error))


def model_reference(model: str, config) -> str:
    """-m's value as a reference: a folder of that name, else the model of that name
    in models_dir or models, else as it is (a path or repo id the loader checks)."""
    from .config import is_bare_name

    if not is_bare_name(model) or Path(model).exists():
        return model
    if (reference := config.lookup(model)) is not None:
        return reference
    if names := config.model_names():
        fail(f"no model named {model} in {config.places()}; there are: {', '.join(names)}")
    return model


def model_or_default(model: str | None, config, picker: bool = False) -> str:
    """-m (a name looked up), else the config file's default model, else (with
    ``picker``, in a terminal) the model picked in a menu."""
    if model is None:
        model = config_default(config)
    if model is None and picker and stdin_is_terminal():
        from .picker import choices, pick

        if options := choices(config):
            model = pick(options)
            if model is None:
                fail("cancelled")
    if model is None:
        names = config.model_names()
        listed = f"; models: {', '.join(names)}" if names else ""
        fail(f"pass -m MODEL (or set default_model in {config.path}){listed}")
    return model_reference(model, config)


def config_models(config) -> list[str]:
    """The models a many-model command uses without -m."""
    from .config import ConfigError

    try:
        return config.model_references()
    except ConfigError as error:
        fail(str(error))


def split_id(value: str, flag: str, required: bool) -> tuple[str | None, str]:
    """Split ``id=rest``; the id is optional for a noul."""
    head, sep, rest = value.partition("=")
    if sep and QUESTION_ID.fullmatch(head.strip()):
        return head.strip(), rest.strip()
    if required:
        raise typer.BadParameter(
            f"expected ID=OPTION,OPTION,... but got {value!r}", param_hint=flag
        )
    return None, value.strip()


def shorthand_questions(nouls: list[str], choices: list[str], scores: list[str]) -> dict:
    questions: dict[str, dict] = {}

    def add(question_id: str, question: dict, flag: str) -> None:
        if question_id in questions:
            raise typer.BadParameter(f"question id {question_id!r} given twice", param_hint=flag)
        questions[question_id] = question

    for index, value in enumerate(nouls, 1):
        question_id, text = split_id(value, "--noul", required=False)
        add(question_id or f"noul_{index}", {"type": "noul", "instructions": text}, "--noul")
    for flag, kind, values in (("--choice", "choice", choices), ("--score", "score", scores)):
        for value in values:
            question_id, rest = split_id(value, flag, required=True)
            options = [option.strip() for option in rest.split(",") if option.strip()]
            if kind == "choice":
                if repeated := sorted({o for o in options if options.count(o) > 1}):
                    raise typer.BadParameter(
                        f"option {repeated[0]!r} given twice in {question_id!r}", param_hint=flag
                    )
                add(question_id, {"type": kind, "criteria": dict.fromkeys(options)}, flag)
            else:
                add(question_id, {"type": kind, "criteria": options}, flag)
    return questions


def build_questions(questions_file: Path | None, shorthand: dict) -> dict[str, Any]:
    """The request body from a questions file and shorthand flags, without a state."""
    from .types import decode_json

    body: dict[str, Any] = {}
    if questions_file is not None:
        try:
            data = decode_json(questions_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as error:
            fail(f"cannot read questions from {questions_file}: {error}")
        except DecisionError as error:
            fail(f"cannot read questions from {questions_file}: {error.message}")
        body = dict(data) if isinstance(data, dict) and "questions" in data else {"questions": data}
        if isinstance(data, dict) and {"splits", "answers", "columns"} & set(data):
            body = {"questions": data["questions"]}  # a dataset folder's dataset.json
    if shorthand:
        questions = body.setdefault("questions", {})
        if not isinstance(questions, dict):
            fail("the questions file must hold a JSON object")
        if clash := sorted(set(questions) & set(shorthand)):
            fail(f"question id given twice: {', '.join(clash)}")
        questions.update(shorthand)
    if "questions" not in body:
        fail("no questions: give --questions FILE or --noul/--choice/--score")
    return body


def undescribed_choices(model, questions: Any) -> list[str]:
    """Choice questions with an option left undescribed, if the model is Julia.

    Julia reads an option only through its description and answers much
    worse with bare ids or one-word labels (docs/MODELS.md, Julia).
    """
    if model.info()["family"] != "julia" or not isinstance(questions, dict):
        return []
    return [
        question_id
        for question_id, question in questions.items()
        if isinstance(question, dict)
        and question.get("type") == "choice"
        and isinstance(question.get("criteria"), dict)
        and any(value is None or value == "" for value in question["criteria"].values())
    ]


def describe_options_hint(question_ids: list[str], how: str) -> str:
    return (
        f"hint: {', '.join(question_ids)}: Julia answers much worse without option "
        f"descriptions; describe each option in a short phrase of what it covers ({how})"
    )


RUN_DESCRIBE_HOW = 'in a -q file: "billing": "Billing and payment disputes"'
CHAT_DESCRIBE_HOW = "/edit ID, then 'billing: Billing and payment disputes'"


def parse_state(state: str, state_json: bool) -> Any:
    if not state_json:
        return state
    from .types import decode_json

    return decode_json(state, "the state", param="state")


def build_request(
    questions_file: Path | None,
    shorthand: dict,
    state: str | None,
    state_file: Path | None,
    state_json: bool,
) -> dict[str, Any]:
    body = build_questions(questions_file, shorthand)
    if state is not None and state_file is not None:
        fail("give either --state or --state-file, not both")
    if state_file is not None:
        try:
            state = state_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            fail(f"cannot read the state: {error}")
    if state is None and "state" not in body:
        if sys.stdin.isatty():
            fail("no state: give --state, --state-file, or pipe it to stdin")
        state = sys.stdin.read()
    if state is not None:
        try:
            body["state"] = parse_state(state, state_json)
        except DecisionError as error:
            fail(f"--state-json: {error.message}")
    return body


def answer_states(model, defaults: dict[str, Any], lines) -> None:
    """One response body per request line, in order; a bad line gives an error body.

    Each line is a request body (text, or bytes decoded as UTF-8); fields it
    leaves out (usually the questions) come from ``defaults``.
    """
    from .types import decode_json

    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            if isinstance(line, bytes):
                try:
                    line = line.decode("utf-8")
                except UnicodeDecodeError as error:
                    raise DecisionError(f"not valid UTF-8: {error}") from None
            request = decode_json(line)
            if not isinstance(request, dict):
                raise DecisionError('a line must be a request body: {"state": ...}')
            result = model.decide_request({**defaults, **request})
        except DecisionError as error:
            # The API's error body, plus the input line it belongs to.
            detail = {"message": error.message, "type": "invalid_request_error"}
            detail["param"] = error.param
            if error.code:
                detail["code"] = error.code
            typer.echo(json.dumps({"error": detail, "line": number}, ensure_ascii=False))
            continue
        if result.truncated:
            typer.echo(f"note: line {number}: the state was truncated", err=True)
        typer.echo(json.dumps(result.to_wire(), ensure_ascii=False))


def bar(probability: float) -> str:
    return "█" * round(probability * BAR_WIDTH)


def short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= LEGEND_WIDTH else text[: LEGEND_WIDTH - 1] + "…"


def format_result(result) -> str:
    """A readable summary: one block per question, then model and usage."""
    lines = []
    for question_id, answer in result.answers.items():
        if answer.type == "noul":
            verdict = "yes" if answer.noul >= 0.5 else "no"
            lines.append(f"{question_id} (noul): {verdict}, p(yes) {answer.noul:.3f}")
            lines.append(f"  {bar(answer.noul)}")
        elif answer.type == "choice":
            lines.append(
                f"{question_id} (choice): {answer.choice}, confidence {answer.confidence:.2f}"
            )
            width = max(len(option) for option in answer.probabilities)
            for option, p in sorted(answer.probabilities.items(), key=lambda item: -item[1]):
                lines.append(f"  {option:<{width}}  {p:.3f}  {bar(p)}")
        else:
            # Levels counted from 1, as people rate; --json keeps the API's 0-based value.
            top = len(answer.probabilities)
            lines.append(
                f"{question_id} (score): {answer.score + 1:.2f} on 1-{top}, "
                f"confidence {answer.confidence:.2f}"
            )
            for level, p in answer.probabilities.items():
                legend = short(answer.legend[level])
                lines.append(f"  {int(level) + 1:>2}  {p:.3f}  {bar(p):<{BAR_WIDTH}}  {legend}")
        lines.append("")
    footer = f"{result.model} · {result.usage.input_tokens} input tokens"
    if result.truncated:
        footer += " · state truncated to fit the input limit"
    lines.append(footer)
    return "\n".join(lines)


# Options shared by run and chat.
ModelOption = Annotated[
    str | None,
    typer.Option(
        "--model",
        "-m",
        help="Model folder, Hugging Face repo id, or a model's name in models_dir. Default: "
        "default_model in the config file.",
    ),
]
QuestionsOption = Annotated[
    Path | None,
    typer.Option("--questions", "-q", help="JSON file: a questions map, or a whole request body."),
]
NoulOption = Annotated[
    list[str] | None, typer.Option("--noul", help="A yes/no question: '[ID=]text'. Repeatable.")
]
ChoiceOption = Annotated[
    list[str] | None,
    typer.Option("--choice", help="A choice: 'ID=option,option,...'. Repeatable."),
]
ScoreOption = Annotated[
    list[str] | None,
    typer.Option("--score", help="A score: 'ID=lowest,...,highest'. Repeatable."),
]
StateJsonOption = Annotated[
    bool, typer.Option("--state-json", help="Parse the state as JSON (object, array, ...).")
]
JsonOption = Annotated[
    bool,
    typer.Option("--json", help="Print each response body as JSON."),
]
ImageOption = Annotated[
    list[Path] | None,
    typer.Option(
        "--image",
        help="An image file to ask about, with every state. Repeatable.",
    ),
]

MaxImageOption = Annotated[
    float | None,
    typer.Option(
        "--max-image-mp",
        min=0,
        help="Shrink larger images to this many megapixels (1 MP = 2^20 pixels = 1,024 "
        "tokens; Clef, pplx, d3, Base Labs and d1 LFM3). Default: Clef 2, pplx v1.2 and v1.3, "
        "d3 and d1 LFM3 their releases' 1.56, Base Labs its releases' 16, pplx v1.1 4. 0 = no "
        "cap "
        "beyond the model's own, as in Cloudflare's reference.",
    ),
]


MaxInputOption = Annotated[
    int | None,
    typer.Option(
        "--max-input-tokens",
        min=16,
        help="Input limit in tokens; longer states are cut (or refused by models that do not "
        "cut; pplx v1.2 answers a longer request in parts). Default: the model's own (Clef "
        "16,384; pplx v1.3 32,768 per question, v1.2 32,768 per request, v1.1 8,192; d3 "
        "32,768; GLiDE 40,000; Base Labs 16,384; Nemotron 32,768; H2O-Lightning 40,960, v2.0 "
        "131,072; d1 LFM3 32,768 per set of 16 questions; d1 32,768; Laya 512 or 1,024; Julia "
        "8,192). d3, GLiDE, Base Labs and pplx v1.2 and v1.3 take up to 262,144, Nemotron up to "
        "131,072, d1 LFM3 up to 128,000, Laya and Julia up to 8,192; pplx v1.1, "
        "H2O-Lightning and d1 only a lower limit.",
    ),
]


PrefixCacheOption = Annotated[
    float | None,
    typer.Option(
        "--prefix-cache",
        min=0,
        metavar="GB",
        help="Memory for kept states (Clef, Base Labs, H2O-Lightning, d1): a request whose "
        "state came "
        "recently, with other questions, computes only the questions. Default 2; 0 turns "
        "it off.",
    ),
]


NoulFloorOption = Annotated[
    float | None,
    typer.Option(
        "--noul-floor",
        min=0,
        max=0.999,
        help="Yes/no answers less sure than this are reported at it, on their side "
        "(H2O-Lightning; default: the release's own: none from v1.4, 0.801 for v1.2.3). "
        "0 turns it off, for routing uncertain answers elsewhere.",
    ),
]


class Reading(StrEnum):
    """The reading modes of H2O-Lightning (from v1.4) and of Nemotron."""

    two_way = "two-way"
    one_way = "one-way"
    accuracy = "accuracy"
    throughput = "throughput"


ReadingOption = Annotated[
    Reading | None,
    typer.Option(
        "--reading",
        case_sensitive=False,
        help="How a model reads a prompt. Nemotron: accuracy (the default; the state is read "
        "again with each question) or throughput (the state is read once, so faster for "
        "many questions about one long state). H2O-Lightning from v1.4: two-way (the "
        "release's default; the full-attention layers read each question's whole prompt "
        "both ways) or one-way (causal, as v1.2.3; the state's computed prefix is shared, "
        "so faster for many questions about one long state).",
    ),
]


FitReadingOption = Annotated[
    Reading | None,
    typer.Option(
        "--reading",
        case_sensitive=False,
        help="How the base reads a prompt while it is fitted, as for `run` (Nemotron: accuracy "
        "or throughput; H2O-Lightning from v1.4: two-way or one-way). The fitted model "
        "answers in that reading only. Default: the model's own default.",
    ),
]


IdkBelowOption = Annotated[
    float | None,
    typer.Option(
        "--idk-below",
        min=0,
        max=1,
        help="H2O-Lightning v2.0's \"I don't know\" rule (off by default): a choice question "
        'with exactly one option meaning "I don\'t know" gets that option, at this '
        "probability, when the other options' top share is under it (0.8 is the release's).",
    ),
]


NoMemoryCheckOption = Annotated[
    bool,
    typer.Option(
        "--no-memory-check",
        help="Load the model even if its weights plus 10% exceed the GPU's recommended "
        "working set (refused by default, as it would swap).",
    ),
]


def load_options(
    max_image_mp: float | None,
    max_input_tokens: int | None,
    prefix_cache: float | None = None,
    noul_floor: float | None = None,
    reading: Reading | str | None = None,
    idk_below: float | None = None,
) -> dict[str, Any]:
    """Load options for the flags that were given."""
    options = image_options(max_image_mp)
    if max_input_tokens is not None:
        options["max_input_tokens"] = max_input_tokens
    if prefix_cache is not None:
        options["prefix_cache_gb"] = prefix_cache
    if noul_floor is not None:
        options["noul_floor"] = noul_floor
    if reading is not None:
        options["reading"] = Reading(reading).value
    if idk_below is not None:
        options["idk_below"] = idk_below
    return options


def image_options(max_image_mp: float | None) -> dict[str, Any]:
    """Load options for ``--max-image-mp``; none when the flag is not given."""
    if max_image_mp is None:
        return {}
    return {"max_image_pixels": round(max_image_mp * 2**20) if max_image_mp else None}


def add_images(body: dict[str, Any], images: list[Path] | None) -> dict[str, Any]:
    """Append ``--image`` files to the body's images, checking that they exist."""
    if images:
        for path in images:
            if not path.is_file():
                fail(f"--image: no such file: {path}")
        body["images"] = list(body.get("images") or []) + [str(path) for path in images]
    return body


@app.command()
def run(
    model: ModelOption = None,
    questions: QuestionsOption = None,
    noul: NoulOption = None,
    choice: ChoiceOption = None,
    score: ScoreOption = None,
    state: Annotated[
        str | None,
        typer.Option("--state", "-s", help="The state as text. Default: read stdin."),
    ] = None,
    state_file: Annotated[
        Path | None, typer.Option("--state-file", help="Read the state from a file.")
    ] = None,
    state_json: StateJsonOption = False,
    image: ImageOption = None,
    max_image_mp: MaxImageOption = None,
    max_input_tokens: MaxInputOption = None,
    prefix_cache: PrefixCacheOption = None,
    noul_floor: NoulFloorOption = None,
    reading: ReadingOption = None,
    idk_below: IdkBelowOption = None,
    no_memory_check: NoMemoryCheckOption = False,
    states: Annotated[
        str | None,
        typer.Option(
            "--states",
            help="Many requests: a JSON lines file ('-' for stdin), one request body per "
            'line, e.g. {"state": "..."}; questions from -q or flags apply where a '
            "line has none. Prints one response body per line.",
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Answer questions about a state."""
    from .model import load
    from .types import parse_request

    model = model_or_default(model, read_config(), picker=True)
    shorthand = shorthand_questions(noul or [], choice or [], score or [])
    if states is not None:
        if state is not None or state_file is not None or state_json:
            fail(
                "--states reads whole requests from one file; "
                "drop --state/--state-file/--state-json"
            )
        # Questions and images from flags are defaults; lines may bring their own.
        body = build_questions(questions, shorthand) if questions or shorthand else {}
        body.pop("state", None)
        add_images(body, image)
        try:
            # Bytes, so that a line that is not UTF-8 is reported, not repaired.
            source = (
                nullcontext(getattr(sys.stdin, "buffer", sys.stdin))
                if states == "-"
                else open(states, "rb")  # noqa: SIM115
            )
        except OSError as error:
            fail(f"cannot read the states: {error}")
        with source as lines:
            try:
                if "questions" in body:
                    parse_request({**body, "state": ""})
                loaded = load(
                    model,
                    check_memory=not no_memory_check,
                    **load_options(
                        max_image_mp,
                        max_input_tokens,
                        prefix_cache,
                        noul_floor,
                        reading,
                        idk_below,
                    ),
                )
            except (DecisionError, FileNotFoundError, ValueError, PlatformError) as error:
                fail(str(error))
            if bare := undescribed_choices(loaded, body.get("questions")):
                typer.echo(describe_options_hint(bare, RUN_DESCRIBE_HOW), err=True)
            warn_unfitted(loaded, body)
            answer_states(loaded, body, lines)
        return
    body = add_images(build_request(questions, shorthand, state, state_file, state_json), image)
    try:
        parse_request(body)  # catch request errors before loading
        loaded = load(
            model,
            check_memory=not no_memory_check,
            **load_options(
                max_image_mp, max_input_tokens, prefix_cache, noul_floor, reading, idk_below
            ),
        )
        if bare := undescribed_choices(loaded, body.get("questions")):
            typer.echo(describe_options_hint(bare, RUN_DESCRIBE_HOW), err=True)
        warn_unfitted(loaded, body)
        result = loaded.decide_request(body)
    except (DecisionError, FileNotFoundError, ValueError, PlatformError) as error:
        fail(str(error))
    if as_json:
        if result.truncated:
            typer.echo("note: the state was truncated to fit the model's input limit", err=True)
        typer.echo(json.dumps(result.to_wire(), indent=2, ensure_ascii=False))
    else:
        typer.echo(format_result(result))


@app.command()
def chat(
    model: ModelOption = None,
    questions: QuestionsOption = None,
    noul: NoulOption = None,
    choice: ChoiceOption = None,
    score: ScoreOption = None,
    state_json: StateJsonOption = False,
    as_json: JsonOption = False,
    image: ImageOption = None,
    max_image_mp: MaxImageOption = None,
    max_input_tokens: MaxInputOption = None,
    prefix_cache: PrefixCacheOption = None,
    noul_floor: NoulFloorOption = None,
    reading: ReadingOption = None,
    idk_below: IdkBelowOption = None,
    no_memory_check: NoMemoryCheckOption = False,
) -> None:
    """Load a model once, then answer states typed one after another.

    Without questions, a builder asks for them first. Between states, /help
    lists the commands that show, add, edit, remove and save questions.
    """
    from .model import load
    from .types import parse_request

    if not sys.stdin.isatty():
        fail("chat needs a terminal; for many states in a script use: run --states FILE")
    model = model_or_default(model, read_config(), picker=True)
    shorthand = shorthand_questions(noul or [], choice or [], score or [])
    body: dict[str, Any] = {}
    if questions is not None or shorthand:
        body = build_questions(questions, shorthand)
        body.pop("state", None)
    add_images(body, image)
    try:
        if "questions" in body:
            parse_request({**body, "state": ""})  # catch question errors before loading
        loaded = load(
            model,
            check_memory=not no_memory_check,
            **load_options(
                max_image_mp, max_input_tokens, prefix_cache, noul_floor, reading, idk_below
            ),
        )
        if body.get("images"):
            loaded.check({"state": "", "questions": {"q": {"type": "noul"}}, **body})
    except (DecisionError, FileNotFoundError, ValueError, PlatformError) as error:
        fail(str(error))
    count = len(body.get("questions", {}))
    typer.echo(f"{loaded.name} loaded, {count} question{'s' * (count != 1)}.", err=True)
    if bare := undescribed_choices(loaded, body.get("questions")):
        typer.echo(describe_options_hint(bare, CHAT_DESCRIBE_HOW), err=True)
    start_chat(loaded, body, state_json, as_json)


def warn_unfitted(model, body: dict[str, Any]) -> None:
    """Warn about questions a fitted model was not fitted on (answered without the fit's
    calibration and readouts)."""
    from .fitted import unfitted_warnings

    for message in unfitted_warnings(model, body):
        typer.echo(f"warning: {message}", err=True)


def start_chat(model, body: dict[str, Any], state_json: bool, as_json: bool) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.output import create_output

    from .interactive import Session

    # Prompts go to the terminal even when stdout is redirected.
    with create_app_session(output=create_output(always_prefer_tty=True)):
        Session(model, body, state_json, as_json).run()


def size_range(sizes: list[str]) -> str:
    """The smallest to the largest of sizes like "843 MB" or "52 GB": "1.2-52 GB"."""
    scale = {"MB": 1, "GB": 1000}

    def megabytes(size: str) -> float:
        number, unit = size.split()
        return float(number) * scale[unit]

    low, high = min(sizes, key=megabytes), max(sizes, key=megabytes)
    if low == high:
        return low
    if low.split()[1] == high.split()[1]:
        return f"{low.split()[0]}-{high}"
    return f"{low}-{high}"


# The longest repo id the first ``download`` menu shows: a longer one would push
# its size past the edge of the terminal, where the menu cuts the line.
MENU_ID_LENGTH = 24


def family_line(family) -> str:
    """A family's entry in the first ``download`` menu (columns padded by the caller):
    its number of models, or its only model's repo id if that is short; the sizes."""
    models = family.known_models
    count = f"{len(models)} model{'s' if len(models) > 1 else ''}"
    if len(models) == 1 and len(models[0].repo_id) <= MENU_ID_LENGTH:
        count = models[0].repo_id
    return f"{count}, {size_range([model.size for model in models])}"


def pick_repo() -> str | None:
    """The families with their models, then the picked family's models; or a typed id.

    The first menu lists the families plus "Other...", where an id is typed;
    a family with one model is its model. In the second, "Back" and Escape
    return to the first; Escape there cancels (None).
    """
    from prompt_toolkit import prompt
    from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
    from prompt_toolkit.shortcuts import choice

    from .interactive import MENU_BINDINGS, cancel_menu
    from .registry import families

    back = "\0back"
    escape_cancels = KeyBindings()
    escape_cancels.add("escape", eager=True)(cancel_menu)
    escape_goes_back = KeyBindings()

    @escape_goes_back.add("escape", eager=True)
    def _(event) -> None:
        event.app.exit(result=back)

    listed = [family for family in families() if family.listing and family.known_models]
    # Name, maker and summary in columns; the models (a count or the one repo id) last.
    columns = [
        (family.listing.title, family.listing.maker, family.listing.summary, family_line(family))
        for family in listed
    ]
    widths = [max(len(row[i]) for row in columns) for i in range(3)]
    options = [
        (family.name, "  ".join(part.ljust(w) for part, w in zip(row, [*widths, 0], strict=True)))
        for family, row in zip(listed, columns, strict=True)
    ]
    default = None
    try:
        while True:
            name = choice(
                "Model family:",
                options=[*options, ("", "Other...")],
                default=default,
                key_bindings=merge_key_bindings([MENU_BINDINGS, escape_cancels]),
            )
            if not name:
                return prompt("Hugging Face repo id (org/name): ").strip() or None
            family = next(family for family in listed if family.name == name)
            models = family.known_models
            if len(models) == 1:
                return models[0].repo_id
            width = max(len(model.repo_id) for model in models)
            picked = choice(
                f"{family.listing.title} model:",
                options=[
                    *(
                        (
                            model.repo_id,
                            f"{model.repo_id:<{width}}  {model.size:>6}  {model.description}",
                        )
                        for model in models
                    ),
                    (back, "Back"),
                ],
                key_bindings=merge_key_bindings([MENU_BINDINGS, escape_goes_back]),
            )
            if picked != back:
                return picked
            default = name
    except (KeyboardInterrupt, EOFError):
        return None


def ask_models_dir() -> Path | None:
    """The folder where models go (each in a folder of its own), or None for the
    Hub cache.

    Raises ``typer.Exit`` when the prompt is cancelled.
    """
    from prompt_toolkit import prompt
    from prompt_toolkit.completion import PathCompleter

    typer.echo(
        "Where should models go? A folder keeps each model in a folder of its own, and "
        "-m takes their names; the answer is saved as models_dir in the config file.",
        err=True,
    )
    try:
        parent = prompt(
            "Models folder (empty: the Hugging Face cache): ",
            completer=PathCompleter(only_directories=True, expanduser=True),
        ).strip()
    except (KeyboardInterrupt, EOFError):
        typer.echo("cancelled", err=True)
        raise typer.Exit(130) from None
    return Path(parent).expanduser() if parent else None


def models_parent(config, terminal: bool) -> tuple[Path | None, bool]:
    """Where ``download`` puts the model's folder: models_dir, else (asked once in a
    terminal and saved to the config file) the answer; None for the Hub cache. The
    flag says whether the folder is models_dir, so -m takes the model's name."""
    from .config import HF_CACHE, ConfigError, set_models_dir

    if isinstance(config.models_dir, Path):
        return config.models_dir, True
    if config.models_dir == HF_CACHE or not terminal:
        return None, False
    parent = ask_models_dir()
    try:
        line = set_models_dir(parent, config.path)
    except ConfigError as error:
        typer.echo(f"warning: {error}", err=True)
        return parent, False
    typer.echo(f"saved {line} in {config.path}; change it there", err=True)
    return parent, parent is not None


def pick_bits(check) -> int:
    """A menu of full size and the quantized sizes; 0 is full size.

    The default is the largest size that fits (the smallest when none
    does). Raises ``typer.Exit`` when the menu is cancelled.
    """
    from prompt_toolkit.shortcuts import choice

    from .download import QUANTIZED_BITS, format_size
    from .interactive import MENU_BINDINGS

    def label(text: str, bits: int) -> str:
        return text if check.fits(bits) else f"{text}  (does not fit in this Mac's GPU working set)"

    options = [(0, label(f"full size  {format_size(check.size_bytes)}", 0))] + [
        (bits, label(f"{bits}-bit      about {format_size(check.quantized_bytes(bits))}", bits))
        for bits in QUANTIZED_BITS
    ]
    best = check.fitting_bits()
    try:
        return choice(
            "Store the model:",
            options=options,
            default=QUANTIZED_BITS[-1] if best is None else best,
            key_bindings=MENU_BINDINGS,
        )
    except (KeyboardInterrupt, EOFError):
        typer.echo("cancelled", err=True)
        raise typer.Exit(130) from None


def stdin_is_terminal() -> bool:
    return sys.stdin.isatty()


@app.command()
@ends_with_an_event
def download(
    repo_id: Annotated[
        str | None,
        typer.Argument(help="Hugging Face repo id, e.g. Cloudflare/clef-flash. Default: a menu."),
    ] = None,
    local_dir: Annotated[
        Path | None,
        typer.Option(
            help="Download into this folder. Default: a folder named after the repo in "
            "models_dir of the config file, or the Hugging Face cache when models_dir is "
            '"hf-cache"; when it is unset, a terminal asks once and saves the answer '
            "there, and otherwise the model goes into the cache."
        ),
    ] = None,
    bits: Annotated[
        int | None,
        typer.Option(
            help="Store the model quantized to 8 or 4 bits instead of at full size; "
            "the full-size weights are fetched one file at a time and deleted after "
            "quantizing. Default in a terminal: asks (8-bit when the model does not fit "
            "in memory at full size).",
        ),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Download even if no model family can load it, and without asking about "
            "the terms of use some models note.",
        ),
    ] = False,
    events: Annotated[
        bool,
        typer.Option(
            "--events",
            help='Print the progress as JSON lines on stdout: {"stage": "check"}, '
            '"download" (bytes as steps), then "done" with the folder in "metrics", or '
            '"error" or "cancelled". Asks nothing (as --yes). With MLX_DECISION_WATCH_STDIN=1 '
            "it stops when a pipe on stdin closes.",
        ),
    ] = False,
) -> None:
    """Download a model from the Hugging Face Hub (HF_TOKEN for private or gated ones).

    Ctrl-C stops the download and removes what it fetched into a new folder.
    """
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    from .download import QUANTIZED_BITS, check_repo, download_quantized, format_size, leftovers
    from .download import download as fetch
    from .events import Cancelled, Event, Steps
    from .hub import http_errors
    from .registry import get_family
    from .training.console import interrupt_cancels
    from .watchdog import in_thread, quit_now

    def say(text: str) -> None:
        """A note or warning: an event with --events, else a line on stderr."""
        if events:
            echo_event(Event("check", message=text))
        else:
            typer.echo(text, err=True)

    def stop(message: str) -> None:
        if events:
            echo_event(stage_event("error", message))
        fail(message)

    if bits is not None and bits not in QUANTIZED_BITS:
        raise typer.BadParameter("must be 8 or 4", param_hint="--bits")
    yes = yes or events
    terminal = stdin_is_terminal() and not events
    parent, by_name = models_parent(read_config(), terminal) if local_dir is None else (None, False)
    if repo_id is None:
        if not terminal:
            stop("give a repo id, e.g. mlx-decision download Cloudflare/clef-flash")
        repo_id = pick_repo()
        if repo_id is None:  # Escape or Ctrl-C in the menu
            typer.echo("cancelled", err=True)
            raise typer.Exit(130)
    if events:
        echo_event(Event("check", message=f"checking {repo_id}"))
    try:
        check = check_repo(repo_id)
        if check.family is None:
            say(f"warning: {repo_id}: {check.reason}")
            if not yes:
                from prompt_toolkit.shortcuts import confirm

                if not terminal or not confirm("Download it anyway?"):
                    stop("not downloaded (use --yes to download anyway)")
        if check.family is not None and (licence := get_family(check.family).licence):
            say(f"note: {licence}")
            if terminal and not yes:
                from prompt_toolkit.shortcuts import confirm

                if not confirm("Download it under these terms?"):
                    stop("not downloaded")
        if bits is not None and not check.convertible:
            stop(f"{repo_id}: {check.family or 'these'} models cannot be stored quantized")
        if bits is None and check.convertible:
            if terminal:
                bits = pick_bits(check) or None
            elif not check.fits():
                best = check.fitting_bits()
                hint = (
                    f"--bits {best} stores it quantized"
                    if best
                    else f"not even at {QUANTIZED_BITS[-1]} bits"
                )
                say(
                    f"warning: {repo_id} does not fit in this Mac's GPU working set at full "
                    f"size; {hint}"
                )
    except RepositoryNotFoundError:
        stop(f"{repo_id}: not found on the Hub (or private: set HF_TOKEN)")
    except (HfHubHTTPError, *http_errors(), OSError, ValueError) as error:
        stop(f"{repo_id}: {str(error).splitlines()[0]}")
    if parent is not None:
        local_dir = parent / repo_id.rsplit("/", 1)[-1]
    target = f" to {local_dir}" if local_dir else ""
    total = check.size_bytes  # every file is fetched at full size, also to quantize
    if bits is None:
        size = format_size(check.size_bytes)
        line = f"downloading {repo_id} ({size}){target} ..."
    else:
        size = format_size(check.quantized_bytes(bits))
        line = (
            f"downloading {repo_id} as {bits}-bit (about {size}){target}; "
            "fetching one weight file at a time ..."
        )
    steps = Steps("download", total, echo_event)
    if events:
        metrics = {"family": check.family, "bytes": total} | ({"bits": bits} if bits else {})
        echo_event(Event("check", metrics=metrics, message=line))
    else:
        typer.echo(line, err=True)

    def on_file(number: int, count: int, name: str) -> None:
        if events:
            echo_event(Event("download", message=f"{number}/{count} {name}"))
        else:
            typer.echo(f"{number}/{count} {name}", err=True)

    on_bytes = steps.add if events else None

    def work() -> Path:
        if bits is None:
            return fetch(repo_id, local_dir, check.files, check.revision, on_bytes, draw=not events)
        return download_quantized(check, bits, local_dir, on_file, on_bytes, draw=not events)

    left = leftovers(repo_id, local_dir, bits, check.revision)
    with interrupt_cancels(sys.stderr) as cancel, watched(events, cancel, left):
        try:
            path = in_thread(work, cancel)
        except Cancelled:
            if events:
                echo_event(stage_event("cancelled", "nothing was kept"))
            say_cancelled("cancelled; nothing was kept")
            quit_now(130, left)
        except RepositoryNotFoundError:
            stop(f"{repo_id}: not found on the Hub (or private: set HF_TOKEN)")
        except (HfHubHTTPError, *http_errors(), OSError, ValueError) as error:
            stop(f"{repo_id}: {str(error).splitlines()[0]}")
    if local_dir is not None:
        from .download import record_source

        record_source(Path(path), repo_id, check.revision)
    if events:
        if steps.done < total:  # files that were there already
            steps.at(total)
        metrics = {"path": str(path), "family": check.family}
        echo_event(Event("done", metrics=metrics, message=f"downloaded {repo_id} to {path}"))
        return
    typer.echo(f"downloaded {repo_id} to {path}", err=True)
    if check.family is not None:  # none could load it, as the warning said
        model = str(local_dir) if local_dir else repo_id
        if by_name:
            model = local_dir.name  # -m finds it in models_dir
        typer.echo(f"try it: mlx-decision chat -m {model}", err=True)


HostOption = Annotated[
    str | None,
    typer.Option(help="Address to bind to. Default: host in the config file, else 127.0.0.1."),
]
PortOption = Annotated[
    int | None,
    typer.Option(
        min=0, max=65535, help="Port to listen on. Default: port in the config file, else 8000."
    ),
]


ServedModelsOption = Annotated[
    list[str],
    typer.Option(
        "--model",
        "-m",
        help="Model folder, Hugging Face repo id, a model's name in models_dir, or a "
        "folder of models (each subfolder a model named after it). Repeat for several. "
        "Default: models_dir and models in the config file.",
    ),
]
DefaultModelOption = Annotated[
    str | None,
    typer.Option(
        help="Model for requests that name none or an unknown one (such as the Jev SDK's "
        "jev-latest). Default: default_model in the config file when it is one of the "
        "models, else the only model; with several and no default, such requests get "
        "a 422.",
    ),
]
MemoryBudgetOption = Annotated[
    float | None,
    typer.Option(
        min=0,
        metavar="GB",
        help="Memory for loaded models; the least recently used are unloaded to stay "
        "within it. Default: memory_budget_gb in the config file, else the GPU's "
        "recommended working set.",
    ),
]
ApiKeyOption = Annotated[
    str | None,
    typer.Option(
        envvar="MLX_DECISION_API_KEY",
        help="Require 'Authorization: Bearer KEY' on /v1/* (API clients send "
        "TYPESAFE_API_KEY this way). Use a long random key; a client that sends wrong "
        "keys in a row has to wait.",
        show_envvar=True,
    ),
]


def log_to_stderr() -> None:
    """Show the package's log lines (loads and unloads) on stderr; uvicorn
    configures only its own loggers."""
    import logging

    package_logger = logging.getLogger("mlx_decision")
    if not package_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)


@app.command()
def server(
    model: ServedModelsOption = None,
    default_model: DefaultModelOption = None,
    memory_budget: MemoryBudgetOption = None,
    host: HostOption = None,
    port: PortOption = None,
    max_image_mp: MaxImageOption = None,
    max_input_tokens: MaxInputOption = None,
    prefix_cache: PrefixCacheOption = None,
    noul_floor: NoulFloorOption = None,
    reading: ReadingOption = None,
    idk_below: IdkBelowOption = None,
    no_memory_check: NoMemoryCheckOption = False,
    api_key: ApiKeyOption = None,
) -> None:
    """Serve models over HTTP (Jev-compatible API: POST /v1/systemone).

    Also the OpenAI API's structured output (POST /v1/chat/completions and
    /v1/responses) for JSON schemas a decision model can fill: choices,
    yes/no, bounded integers.

    The request's "model" field picks the model. Models load on their first
    request (the default model at startup) and are unloaded, least recently
    used first, when the next one would exceed the memory budget.
    """
    import uvicorn

    from .pool import ModelPool, discover
    from .server import create_app

    log_to_stderr()
    config = read_config()
    references = [model_reference(m, config) for m in model or []] or config_models(config)
    if not references:
        fail(f"pass -m MODEL (or set models_dir or models in {config.path})")
    memory_budget = config.resolve(memory_budget, "memory_budget_gb")
    host = config.resolve(host, "host", "127.0.0.1")
    port = config.resolve(port, "port", 8000)
    options = load_options(
        max_image_mp, max_input_tokens, prefix_cache, noul_floor, reading, idk_below
    )
    budget = round(memory_budget * 1e9) if memory_budget is not None else None
    try:
        # Fail here, not inside the server: folders, options, the default model's size.
        specs = discover(
            references,
            options,
            on_skip=lambda path, reason: typer.echo(f"skipped {reason}", err=True),
        )
        if default_model is None:
            default_model = config.default_name([spec.name for spec in specs])
        pool = ModelPool(
            specs, default=default_model, budget=budget, check_memory=not no_memory_check
        )
        if pool.default is not None:
            pool.size(pool.default)
    except (FileNotFoundError, ValueError) as error:
        fail(str(error))
    names = ", ".join(pool.names)
    if pool.default is None:
        typer.echo(
            f"models: {names}; no default model: requests must name one in 'model' (or "
            f"start with --default-model NAME)",
            err=True,
        )
    elif len(pool.names) > 1:
        typer.echo(f"models: {names}; default {pool.default}", err=True)
    if api_key:
        typer.echo("API key required on /v1/*", err=True)
    import asyncio

    from .gpu import Gpu

    gpu = Gpu(pool)
    try:  # here, so a model that does not load ends the command with its error
        asyncio.run(gpu.start())
    except Exception as error:
        gpu.close()
        fail(f"{pool.default} could not be loaded: {error}")
    app = create_app(gpu, api_key=api_key, host=host, port=port)
    uvicorn.run(app, host=host, port=port, log_level="info")


@app.command()
def web(
    model: ServedModelsOption = None,
    default_model: Annotated[
        str | None,
        typer.Option(
            help="Model to load at startup and to answer requests that name none. Default: "
            "default_model in the config file when it is one of the models; without one, "
            "nothing loads until a request names a model.",
        ),
    ] = None,
    memory_budget: MemoryBudgetOption = None,
    host: HostOption = None,
    port: PortOption = None,
    workspace: Annotated[
        Path | None,
        typer.Option(
            file_okay=False,
            help="Folder for the Studio's question sets, history, data and models. Default: "
            "workspace in the config file, else the folder of the config file "
            "(~/.mlx-decision).",
        ),
    ] = None,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Do not open the Studio in the browser.")
    ] = False,
    max_image_mp: MaxImageOption = None,
    max_input_tokens: MaxInputOption = None,
    prefix_cache: PrefixCacheOption = None,
    noul_floor: NoulFloorOption = None,
    reading: ReadingOption = None,
    idk_below: IdkBelowOption = None,
    no_memory_check: NoMemoryCheckOption = False,
    api_key: ApiKeyOption = None,
    dev: Annotated[
        bool,
        typer.Option(
            "--dev",
            hidden=True,
            help="For developing the Studio: serve its page files uncached and reload "
            "open tabs when one changes.",
        ),
    ] = False,
) -> None:
    """Open the Studio in the browser: the Playground, and the Jev API as server has it.

    One process serves the Studio's pages and the Jev-compatible API
    (POST /v1/systemone; also OpenAI's structured output) with one model
    pool. Models: those -m or the
    config file names, the Studio's own in the workspace's models/ and the
    known families' downloads in the Hugging Face cache.
    """
    from .config import home
    from .pool import ModelPool
    from .studio import create_studio
    from .studio import server as studio_server
    from .studio.catalog import Catalog, studio_models
    from .studio.routes.status import address
    from .studio.security import Session, check_bind, is_loopback

    log_to_stderr()
    config = read_config()
    from .studio.settings import setting_sources

    sources = setting_sources(
        config,
        {
            "models": model,
            "default_model": default_model,
            "memory_budget_gb": memory_budget,
            "host": host,
            "port": port,
            "workspace": workspace,
        },
    )
    host = config.resolve(host, "host", "127.0.0.1")
    port = config.resolve(port, "port", 8000)
    try:
        check_bind(host, api_key)
    except ValueError as error:
        fail(str(error))
    folder = Path(config.resolve(workspace, "workspace", home())).expanduser()
    if folder.exists() and not folder.is_dir():
        fail(f"--workspace {folder} is not a folder")
    references = [model_reference(m, config) for m in model or []] or config_models(config)
    options = load_options(
        max_image_mp, max_input_tokens, prefix_cache, noul_floor, reading, idk_below
    )
    memory_budget = config.resolve(memory_budget, "memory_budget_gb")
    budget = round(memory_budget * 1e9) if memory_budget is not None else None
    # Without -m the config's models_dir is served: scanned again once it has
    # models (the Studio's first download into an empty folder).
    given = config.models_dir if isinstance(config.models_dir, Path) else None
    models_dir = given.expanduser() if given is not None and not model else None
    catalog = Catalog(references, folder / "models", options, models_dir=models_dir)
    try:
        specs = studio_models(
            catalog.references,
            catalog.workspace_models,
            catalog.options,
            on_skip=lambda path, reason: typer.echo(f"skipped {reason}", err=True),
        )
        if default_model is None:
            default_model = config.default_name([spec.name for spec in specs])
        pool = ModelPool(
            specs, default=default_model, budget=budget, check_memory=not no_memory_check
        )
        if default_model is not None:
            pool.size(pool.default)
    except (FileNotFoundError, ValueError) as error:
        fail(str(error))
    sock = listen(host, port)
    session = Session(port)
    try:
        app = create_studio(
            pool,
            host=host,
            port=port,
            api_key=api_key,
            session=session,
            workspace=folder,
            config=config,
            load_default=default_model is not None,
            dev=dev,
            catalog=catalog,
            sources=sources,
        )
    except (OSError, ValueError) as error:
        sock.close()
        fail(str(error))
    home_address = address(host, port)
    url = f"{home_address}/?token={session.token}"
    if pool.names:
        default = f"; default {pool.default}" if default_model is not None else ""
        typer.echo(f"models: {', '.join(pool.names)}{default}", err=True)
    else:
        typer.echo(
            "no models yet: use Download a Model… in the Studio, "
            "mlx-decision download, or pass -m MODEL",
            err=True,
        )
    typer.echo(f"workspace: {app.state.workspace.root}", err=True)
    typer.echo(f"Jev API: {home_address}/v1/systemone", err=True)
    typer.echo(f"OpenAI API (structured output): {home_address}/v1", err=True)
    if api_key:
        typer.echo("API key required on /v1/*", err=True)
        if not is_loopback(host):
            typer.echo(
                f"from another machine: open http://<this Mac>:{port}/ and log in with the key",
                err=True,
            )
    if dev:
        typer.echo("dev: open tabs reload when a page file changes", err=True)
    typer.echo(f"Studio: {url}", err=True)
    # No access log: a page load alone fetches some 45 files.
    served = studio_server(app, host=host, port=port, log_level="info", access_log=False)
    if not no_browser:
        open_when_started(served, url)
    try:
        served.run(sockets=[sock])
    finally:
        sock.close()


def listen(host: str, port: int):
    """A socket listening on ``host:port`` for the Studio, or a failure naming
    ``--port`` when something serves there already. Something listening on the
    same port at another of this Mac's addresses counts too (macOS would let
    both bind)."""
    import socket

    from .studio.security import WILDCARDS

    in_use = f"port {port} is in use on {host or 'every address'}: pass --port with another one"
    probe = "127.0.0.1" if host in WILDCARDS else host.strip("[]")
    try:
        with socket.create_connection((probe, port), timeout=0.5):
            fail(in_use)
    except OSError:
        pass  # nothing answers: free
    try:
        # As uvicorn (and so `server`) binds: IPv6 only for an IPv6 address, so
        # `localhost` listens on 127.0.0.1, where clients that name it connect.
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        info = socket.getaddrinfo(
            host or None, port, family, socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
        family, kind, protocol, _, bind_address = info[0]
        sock = socket.socket(family, kind, protocol)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn does
        sock.bind(bind_address)
        sock.listen(2048)
        sock.set_inheritable(True)
    except OSError as error:
        if error.errno == 48:  # EADDRINUSE
            fail(in_use)
        fail(f"cannot listen on {host}:{port}: {error.strerror or error}")
    return sock


def open_when_started(served, url: str) -> None:
    """Open ``url`` in the default browser once ``served`` accepts requests."""
    import threading
    import time
    import webbrowser

    def wait_and_open() -> None:
        deadline = time.monotonic() + 60
        while not served.started:
            if served.should_exit or time.monotonic() > deadline:
                return
            time.sleep(0.05)
        webbrowser.open(url)

    threading.Thread(target=wait_and_open, name="open-browser", daemon=True).start()


@app.command()
def mcp(
    model: ModelOption = None,
    http: Annotated[
        bool,
        typer.Option(
            "--http",
            help="Serve over streamable HTTP at http://HOST:PORT/mcp instead of stdio, so "
            "several clients share one loaded model.",
        ),
    ] = False,
    host: Annotated[
        str | None,
        typer.Option(
            help="Address to bind to (with --http). Default: host in the config file, else "
            "127.0.0.1."
        ),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(
            min=0,
            max=65535,
            help="Port to listen on (with --http). Default: port in the config file, else 8000.",
        ),
    ] = None,
    max_image_mp: MaxImageOption = None,
    max_input_tokens: MaxInputOption = None,
    prefix_cache: PrefixCacheOption = None,
    noul_floor: NoulFloorOption = None,
    reading: ReadingOption = None,
    idk_below: IdkBelowOption = None,
    no_memory_check: NoMemoryCheckOption = False,
    api_key: Annotated[
        str | None,
        typer.Option(
            envvar="MLX_DECISION_API_KEY",
            help="With --http: require 'Authorization: Bearer KEY' (ignored on stdio, "
            "which only its own client can reach).",
            show_envvar=True,
        ),
    ] = None,
) -> None:
    """Serve a model to agents over MCP (tools: decide, model_info).

    On stdio by default, as MCP clients start local servers; --http for one
    shared process.
    """
    try:
        import anyio

        from .mcp_server import serve_http, serve_stdio
    except ImportError:
        fail("the MCP server needs extra packages: pip install 'mlx-decision[mcp]'")
    import logging

    from .fitted import model_family
    from .hub import resolve_model_path
    from .memory import check_fits
    from .model import load
    from .registry import check_options

    # stdout carries the protocol: everything else goes to stderr.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
    config = read_config()
    model = model_or_default(model, config)
    host = config.resolve(host, "host", "127.0.0.1")
    port = config.resolve(port, "port", 8000)
    options = load_options(
        max_image_mp, max_input_tokens, prefix_cache, noul_floor, reading, idk_below
    )
    try:
        # Fail here, before a client is waiting for the handshake.
        path = resolve_model_path(model)
        check_options(model_family(path), options)
        if not no_memory_check:
            check_fits(path, options, name=model)
    except (FileNotFoundError, ValueError) as error:
        fail(str(error))
    typer.echo(f"loading {model} ...", err=True)
    try:
        if http:
            if api_key:
                typer.echo("API key required", err=True)
            serve_http(lambda: load(model, check_memory=False, **options), host, port, api_key)
        else:
            anyio.run(serve_stdio, lambda: load(model, check_memory=False, **options))
    except KeyboardInterrupt:
        pass
    except Exception as error:
        # The transport's task group wraps a failed load in exception groups.
        while isinstance(error, ExceptionGroup) and len(error.exceptions) == 1:
            error = error.exceptions[0]
        if isinstance(error, DecisionError | FileNotFoundError | ValueError | PlatformError):
            fail(str(error))
        raise


@app.command()
@ends_with_an_event
def convert(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model folder, Hugging Face repo id, or a model's name in models_dir; or a "
            "model fitted with lora, to export it.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Folder to write. Default: <model>-q<bits>, -mq<target> or -mlx.",
        ),
    ] = None,
    quantize: Annotated[
        bool, typer.Option("--quantize", "-q", help="Quantize the backbone.")
    ] = False,
    bits: Annotated[
        int | None,
        typer.Option(help="Bits per weight (implies --quantize). Default with -q: 8."),
    ] = None,
    group_size: Annotated[
        int, typer.Option(help="Weights per quantization group: 32, 64 or 128.")
    ] = 64,
    keep_output_embeddings: Annotated[
        bool,
        typer.Option(
            "--keep-output-embeddings",
            help="Leave the output embedding matrix (lm_head; for H2O-Lightning the tied "
            "embeddings) unquantized (Clef, H2O-Lightning).",
        ),
    ] = False,
    target_bits: Annotated[
        float | None,
        typer.Option(
            min=2,
            max=8,
            help="Mixed precision: average bits per weight, allocated by measured "
            "sensitivity (Clef, pplx v1.2 and v1.3, d3, GLiDE, Base Labs, Nemotron, "
            "H2O-Lightning; implies --quantize; takes a few minutes).",
        ),
    ] = None,
    events: Annotated[
        bool,
        typer.Option(
            "--events",
            help='Print the progress as JSON lines on stdout: {"stage": "load"}, "convert" '
            '(tensors as steps), "write", then "done" with the folder in "metrics", or '
            '"error" or "cancelled". With MLX_DECISION_WATCH_STDIN=1 it stops when a pipe '
            "on stdin closes.",
        ),
    ] = False,
) -> None:
    """Write an MLX copy of a model, optionally quantized.

    A model fitted with lora is exported: its adapters are fused into a
    copy of its base's weights, and the output folder carries those weights
    with the fit, so it answers without the base. Ctrl-C stops at the next
    tensor and writes nothing.
    """
    from .convert import convert as convert_model
    from .convert import default_output, partial_folder
    from .events import Cancelled, Event
    from .training.console import interrupt_cancels

    if bits is not None and target_bits is not None:
        raise typer.BadParameter("give either --bits or --target-bits", param_hint="--bits")
    if bits is not None and bits not in (2, 3, 4, 5, 6, 8):
        raise typer.BadParameter("must be 2, 3, 4, 5, 6 or 8", param_hint="--bits")
    if group_size not in (32, 64, 128):
        raise typer.BadParameter("must be 32, 64 or 128", param_hint="--group-size")
    quantize = quantize or bits is not None or target_bits is not None
    if keep_output_embeddings and not quantize:
        raise typer.BadParameter(
            "only applies when quantizing (-q, --bits or --target-bits)",
            param_hint="--keep-output-embeddings",
        )
    if quantize and bits is None:
        bits = 8
    model = model_reference(model, read_config())
    options = {}
    if target_bits is not None:

        def progress(done, total, unit, value):
            if events:
                message = f"sensitivity {unit.name}: {value:.2e}"
                echo_event(Event("convert", done, total, message=message))
            else:
                typer.echo(f"  sensitivity {done}/{total} {unit.name}: {value:.2e}", err=True)

        options = {"target_bits": target_bits, "progress": progress}
    if output is None:
        output = default_output(model, bits if quantize else None, target_bits)
    if not events:
        typer.echo(f"converting {model} to {output} ...", err=True)
    with (
        interrupt_cancels(sys.stderr) as cancel,
        watched(events, cancel, [partial_folder(output)]),
    ):
        try:
            convert_model(
                model,
                output,
                on_event=echo_event if events else None,
                cancel=cancel,
                bits=bits if quantize else None,
                group_size=group_size,
                quantize_output_embeddings=not keep_output_embeddings,
                **options,
            )
        except Cancelled:
            if events:
                echo_event(stage_event("cancelled", "nothing was written"))
            say_cancelled("cancelled; nothing was written")
            raise typer.Exit(130) from None
        except (FileExistsError, FileNotFoundError, ValueError, PlatformError) as error:
            if events:
                echo_event(stage_event("error", str(error)))
            fail(str(error))
    if not events:
        typer.echo(f"wrote {output}")


def int_list(value: str, flag: str) -> tuple[int, ...]:
    try:
        numbers = tuple(int(part) for part in value.split(","))
    except ValueError:
        raise typer.BadParameter(
            f"expected numbers like 250,1000 but got {value!r}", param_hint=flag
        ) from None
    if not numbers or min(numbers) < 0:
        raise typer.BadParameter("numbers must not be negative", param_hint=flag)
    return numbers


def is_folder_of_models(model: str) -> bool:
    """Whether ``model`` is a local folder that no family loads itself.

    Its subfolders may be models; ``discover`` says whether any is.
    """
    from .hub import is_repo_id
    from .registry import detect_family

    path = Path(model).expanduser()
    if is_repo_id(model) or not path.is_dir():
        return False
    try:
        detect_family(path)
    except ValueError:
        return True
    return False


def benchmark_models(
    references: list[str], arguments: list[str], check_memory: bool, as_json: bool, out: Path | None
) -> None:
    """``benchmark`` for several models (folders of models, the config file's models):
    one process per model, then a summary."""
    from .benchmark import format_report, format_summary, from_dict, run_models
    from .memory import ModelTooLargeError, check_fits
    from .pool import discover

    if out is not None and out.exists() and not out.is_dir():
        raise typer.BadParameter(
            "with a folder of models, --output is a folder", param_hint="--output"
        )
    skipped: list[str] = []
    try:
        specs = discover(
            references,
            on_skip=lambda path, reason: skipped.append(reason.replace(str(path), path.name, 1)),
        )
    except (FileNotFoundError, ValueError) as error:
        fail(str(error))
    if check_memory:
        fitting = []
        for spec in specs:
            try:
                check_fits(spec.path, spec.options, name=spec.name, source=str(spec.path))
                fitting.append(spec)
            except ModelTooLargeError as error:
                skipped.append(str(error))
        specs = fitting
    if as_json:  # otherwise listed in the summary
        for reason in skipped:
            typer.echo(f"skipped {reason}", err=True)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    def on_start(number: int, total: int, name: str) -> None:
        typer.echo(f"benchmarking {name} ({number}/{total}) ...", err=True)

    def on_done(run) -> None:
        if run.data is None:
            typer.echo(f"error: {run.name}: {run.error}", err=True)
            return
        if out is not None:
            (out / f"{run.name}.json").write_text(json.dumps(run.data, indent=2) + "\n")
        if not as_json:
            typer.echo(format_report(from_dict(run.data)) + "\n")

    runs = run_models(specs, arguments, on_start, on_done)
    if as_json:
        typer.echo(json.dumps([run.data for run in runs if run.data is not None], indent=2))
    else:
        typer.echo(format_summary(runs, skipped))
    if out is not None:
        typer.echo(f"results written to {out}", err=True)
    if any(run.data is None for run in runs):
        raise typer.Exit(1)


@app.command()
def benchmark(
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="Model folder, Hugging Face repo id, a model's name in models_dir, or a "
            "folder of models (each subfolder benchmarked in a process of its own, in "
            "alphabetical order). Default: the models of models_dir and models in the "
            "config file, each in a process of its own.",
        ),
    ] = None,
    lengths: Annotated[
        str | None,
        typer.Option(
            help="State lengths in tokens, comma-separated. Default: 250,1000,4000,15000, "
            "those below the model's input limit or state cut (plus one near it, at most "
            "29450, when they stay below half of it)."
        ),
    ] = None,
    question_counts: Annotated[
        str | None,
        typer.Option(
            "--question-counts",
            help="Numbers of questions per request, comma-separated. Default: 1,5,20.",
        ),
    ] = None,
    old_questions: Annotated[str | None, typer.Option("--questions", hidden=True)] = None,
    repeats: Annotated[int, typer.Option(min=1, help="Timed runs per row.")] = 5,
    reading: ReadingOption = None,
    no_memory_check: NoMemoryCheckOption = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the results as JSON (with machine and versions)."),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Also write the results as JSON to this file, with the machine's "
            "configuration and the versions, to compare runs across Macs. With a "
            "folder of models: a folder, one <model>.json per model.",
        ),
    ] = None,
    old_out: Annotated[Path | None, typer.Option("--out", hidden=True)] = None,
) -> None:
    """Measure load time and latency per request across state length and question count.

    For Clef, Base Labs, H2O-Lightning and d1, each row is also timed with its state's
    computed prefix kept (the warm columns), as a later request on the same state would run.
    """
    from .benchmark import benchmark as run_benchmark
    from .benchmark import format_report, to_dict

    questions = (
        renamed(question_counts, old_questions, "--question-counts", "--questions") or "1,5,20"
    )
    grid = {
        "lengths": int_list(lengths, "--lengths") if lengths else None,
        "question_counts": int_list(questions, "--question-counts"),
    }
    if min(grid["question_counts"]) < 1:
        raise typer.BadParameter(
            "at least one question per request", param_hint="--question-counts"
        )
    out = renamed(out, old_out, "--output", "--out")
    config = read_config()
    references = [model_reference(model, config)] if model is not None else config_models(config)
    if not references:
        fail(f"pass -m MODEL (or set models_dir or models in {config.path})")
    if len(references) > 1 or is_folder_of_models(references[0]):
        if reading is not None:
            fail("--reading takes one model: pass -m with an H2O-Lightning or Nemotron model")
        arguments = ["--question-counts", questions, "--repeats", str(repeats)]
        arguments += ["--lengths", lengths] if lengths else []
        arguments += ["--no-memory-check"] if no_memory_check else []
        benchmark_models(references, arguments, not no_memory_check, as_json, out)
        return
    model = references[0]
    try:
        report = run_benchmark(
            model,
            check_memory=not no_memory_check,
            load_options=load_options(None, None, reading=reading),
            repeats=repeats,
            **grid,
        )
    except (DecisionError, FileNotFoundError, ValueError, PlatformError) as error:
        fail(str(error))
    if out is not None:
        out.write_text(json.dumps(to_dict(report), indent=2) + "\n")
    if as_json:
        typer.echo(json.dumps(to_dict(report), indent=2))
    else:
        typer.echo(format_report(report))
    if out is not None:
        typer.echo(f"results written to {out}", err=True)


training_app = typer.Typer(
    help="Fit a model to your labelled data, score models on it, and label data with a teacher.",
    no_args_is_help=True,
)
app.add_typer(training_app, name="training")

DataOption = Annotated[
    Path | None,
    typer.Option(
        "--data",
        help="Labelled examples: a dataset folder (training fit reads its train split, "
        "training eval its evaluate split; or name a split's file in it), or JSON lines, a "
        'request body plus "labels" per line, e.g. {"state": "...", "questions": {...}, '
        '"labels": {"team": "billing"}}.',
    ),
]


def echo_event(event) -> None:
    """An event as one JSON line on stdout, at once. Nobody reading it (the
    Studio killed, its pipe closed) is no error: a stop still cleans up."""
    from .events import FINAL_STAGES

    if event.stage in FINAL_STAGES:
        RUN.ended = True
    with suppress(OSError, ValueError):
        typer.echo(json.dumps(event.as_json(), ensure_ascii=False))
        sys.stdout.flush()


def say_cancelled(text: str) -> None:
    """The cancel line on stderr, which may be closed too (a killed Studio)."""
    with suppress(OSError, ValueError):
        typer.echo(text, err=True)


def default_output(model: str, data: Path) -> Path:
    """``<base>-<data name>`` in the current folder (a dataset folder's name)."""
    from .data.dataset import dataset_name

    base = model.rstrip("/").rsplit("/", 1)[-1] if "/" in model else Path(model).name
    return Path(f"{base or 'model'}-{dataset_name(data)}")


YesOption = Annotated[
    bool,
    typer.Option(
        "--yes", "-y", help="Take the defaults for what the flags leave open; ask nothing."
    ),
]


@training_app.command("fit")
@ends_with_an_event
def training_fit(
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="The base: a model folder, Hugging Face repo id or name in models_dir, or a "
            "fitted model (its fit is replaced, its base kept). Default: default_model in "
            "the config file.",
        ),
    ] = None,
    data: DataOption = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Folder for the fitted model. Default: <base>-<data name> in this folder.",
        ),
    ] = None,
    method: Annotated[
        str | None,
        typer.Option(
            "--method",
            help="auto (the family's own kind, then calibrate; the default), calibrate (every "
            "family), head (Clef), readout (pplx, d3, GLiDE, Base Labs, Nemotron, H2O-Lightning, "
            "d1 LFM3, d1), finetune (Laya, Julia) or lora (Clef, pplx, d3, GLiDE, Base Labs, "
            "Nemotron, H2O-Lightning, d1 LFM3, d1: adapts the network itself, with "
            "Clef's head; minutes on a small model and hours on a large one, where "
            "readout takes seconds).",
        ),
    ] = None,
    validation: Annotated[
        Path | None,
        typer.Option(
            "--validation",
            help="Labelled examples that score the report, instead of a holdout of --data. "
            "Default with a dataset folder: its report split, if it has one.",
        ),
    ] = None,
    holdout: Annotated[
        float | None,
        typer.Option(
            min=0.0,
            max=0.9,
            help="Share of --data held out (by label) to score the report. Default: 0.2.",
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of the splits (and the training order).")] = 0,
    epochs: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Epochs of the head, finetune and lora kinds; the best is kept (lora: the "
            "best of its dev checks, four an epoch). Default: 3 (lora: 2).",
        ),
    ] = None,
    learning_rate: Annotated[
        float | None,
        typer.Option(
            "--learning-rate",
            help="lora: the peak learning rate (AdamW, linear decay). Default: 1e-4; above "
            "3e-4 the fit breaks down.",
        ),
    ] = None,
    rank: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="lora: the adapters' rank (their scale follows it: 16 / rank, so the "
            "learning rate stays right). Default: 8.",
        ),
    ] = None,
    head_only: Annotated[
        bool, typer.Option("--head-only", help="finetune: train the marker head alone.")
    ] = False,
    no_early_stop: Annotated[
        bool,
        typer.Option(
            "--no-early-stop",
            help="Train every epoch, even after one is worse on the dev part than the best "
            "before it (lora: after two dev checks in a row worse than the best); by default "
            "that ends the training. The best epoch (lora: dev check) is kept either way.",
        ),
    ] = False,
    calibration: Annotated[
        str,
        typer.Option(
            "--calibration",
            help="The closing calibration: auto (the default: temperature after readout, "
            "head or finetune; with calibrate alone, full when the training part holds 10 "
            "or more examples of every option, else temperature), full (a temperature and "
            "a bias per option), temperature (no biases) or none (the answers as the "
            "fitted kind gives them, e.g. for thresholds tuned on the base's).",
        ),
    ] = "auto",
    max_input_tokens: MaxInputOption = None,
    reading: FitReadingOption = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace the output folder if it exists.")
    ] = False,
    events: Annotated[
        bool,
        typer.Option(
            "--events",
            help="Print the progress as JSON lines on stdout instead of a progress bar and "
            'the report; a failed run ends with {"stage": "error"}, a cancelled one with '
            '{"stage": "cancelled"}. Asks nothing. With MLX_DECISION_WATCH_STDIN=1 it stops '
            "when a pipe on stdin closes.",
        ),
    ] = False,
    yes: YesOption = False,
) -> None:
    """Fit a model to labelled examples and write the fitted model.

    The holdout (or --validation) only scores the report; the rest is the
    training part. In a terminal, what the flags leave open is asked in
    menus (the kind with its peak memory, the holdout, epochs, the output). Ctrl-C
    stops at the next step and writes nothing; a lora fit that has checked
    its dev loss keeps its best check and finishes (Ctrl-C again discards it).
    """
    from .training import Cancelled, fit
    from .training.console import Progress, format_fit, interrupt_cancels, interrupt_stops
    from .training.fitting import leftovers
    from .training.wizard import Cancelled as MenusLeft
    from .training.wizard import FitPlan, ask_fit

    config = read_config()
    model = config_default(config) if model is None else model_reference(model, config)
    plan = FitPlan(
        model=model,
        data=str(data) if data is not None else None,
        output=str(output) if output is not None else None,
        method=method,
        validation=str(validation) if validation is not None else None,
        holdout=holdout,
        seed=seed,
        epochs=epochs,
        head_only=head_only,
        early_stop=not no_early_stop,
        calibration=calibration,
        learning_rate=learning_rate,
        rank=rank,
        load_options=load_options(None, max_input_tokens, reading=reading),
        overwrite=overwrite,
    )
    asked = plan.is_open() and not (yes or events) and terminal()
    if asked:
        try:
            plan = ask_fit(plan, default_output)
        except MenusLeft:
            fail("cancelled")
        except (DecisionError, FileNotFoundError, ValueError, PlatformError) as error:
            fail(str(error))
    else:
        if plan.model is None:
            fail("pass -m MODEL (the base)")
        if plan.data is None:
            fail("pass --data FILE.jsonl (labelled examples)")
        plan.with_defaults(default_output)
    progress = Progress(sys.stderr, sys.stderr.isatty(), plan=not asked)
    on_event = echo_event if events else progress
    with ExitStack() as stack:
        if plan.method == "lora":  # the first Ctrl-C keeps its best dev check
            stop, cancel = stack.enter_context(interrupt_stops(sys.stderr))
        else:
            stop, cancel = None, stack.enter_context(interrupt_cancels(sys.stderr))
        # A run whose parent is gone keeps nothing.
        stack.enter_context(watched(events, cancel, leftovers(plan.output)))
        try:
            result = fit(
                plan.model,
                plan.data,
                output=plan.output,
                method=plan.method,
                validation=plan.validation,
                holdout=plan.holdout if plan.holdout is not None else 0.2,
                seed=plan.seed,
                epochs=plan.epochs,
                head_only=plan.head_only,
                early_stop=plan.early_stop,
                calibration=plan.calibration,
                learning_rate=plan.learning_rate,
                rank=plan.rank,
                on_event=on_event,
                cancel=cancel,
                stop=stop,
                overwrite=plan.overwrite,
                **plan.load_options,
            )
        except Cancelled:
            progress.close()
            if events:
                echo_event(stage_event("cancelled", "nothing was written"))
            say_cancelled("cancelled; nothing was written")
            raise typer.Exit(130) from None
        except (
            DecisionError,
            FileExistsError,
            FileNotFoundError,
            ValueError,
            PlatformError,
        ) as error:
            progress.close()
            message = str(error)
            if isinstance(error, FileExistsError):
                message = f"{plan.output} exists; pass --overwrite to replace it"
            if events:
                echo_event(stage_event("error", message))
            fail(message)
    progress.close()
    if not events:
        typer.echo(format_fit(result.report, str(result.path)))


def watched(events: bool, cancel, leftovers=()):
    """With ``--events``, the stdin watchdog: a run whose parent (the Studio)
    is gone stops and leaves nothing behind (when the Studio asked for it,
    ``MLX_DECISION_WATCH_STDIN=1``)."""
    from .watchdog import watch_stdin

    if not events:
        return nullcontext()
    return watch_stdin(
        cancel,
        leftovers,
        on_quit=lambda: RUN.end("cancelled", "stdin closed and the run did not stop"),
    )


def data_events(plans, specs=None) -> None:
    """``data --events``: the plans made (nothing asked) and written whole,
    with the progress as event lines (``check``, ``read`` and ``write`` per
    split, counted in ``step`` of ``total``). The files go to ``.NAME.partial``
    beside their outputs and are renamed when all are complete; a stop
    (Ctrl-C, a closed stdin) leaves nothing of them."""
    from .data.make import leftovers, write_file, write_folder
    from .events import Cancelled, Event
    from .training.console import interrupt_cancels
    from .watchdog import in_thread, quit_now

    def stop(message: str) -> None:
        echo_event(stage_event("error", message))
        fail(message)

    first = plans[0]
    if first.show is not None:
        stop("--show and --events do not go together")
    if first.output is None:
        stop("pass -o naming a dataset folder (or FILE.jsonl)")
    partials = leftovers(plans)
    total = len(plans)
    what = f"the {first.preset} preset" if first.preset else first.source or "no source"
    made = []
    with interrupt_cancels(sys.stderr) as cancel, watched(True, cancel, partials):

        def cancelled() -> None:
            echo_event(stage_event("cancelled", "nothing was written"))
            quit_now(130, partials)

        for step, plan in enumerate(plans, 1):
            split = f", split {plan.split}" if plan.split else ""
            counted = {"step": step, "total": total} if total > 1 else {}
            echo_event(Event("check", message=f"opening {what}{split}", **counted))
            try:
                one = in_thread(plan.make, cancel)  # the Hub's threads cannot stop from inside
            except Cancelled:
                cancelled()
            except (DecisionError, FileNotFoundError, ValueError) as error:
                stop(f"{plan.split}: {error}" if total > 1 else str(error))
            metrics = read_metrics(one)
            if total > 1:
                metrics["split"] = plan.split
            echo_event(Event("read", metrics=metrics, message=summary_of_made(one), **counted))
            made.append(one)
            if cancel.is_set():
                cancelled()
        outputs = [first.output] if first.folder else [plan.output for plan in plans]
        echo_event(Event("write", message=f"writing {', '.join(outputs)}"))

        def check_stop() -> None:
            if cancel.is_set():
                raise Cancelled()

        outs = None
        try:
            if first.folder:
                outs = write_folder(plans, made, specs, before_rename=check_stop)
            else:
                write_file(first, made[0], before_rename=check_stop)
        except Cancelled:
            cancelled()
        except FileExistsError:
            stop(f"{first.output} exists")
        except (OSError, ValueError, DecisionError) as error:
            if isinstance(error, OSError):
                stop(f"cannot write {error.filename or outputs[0]}: {error.strerror or error}")
            stop(str(error))
    if outs is not None:
        folder = Path(first.output)
        metrics = {
            "path": str(folder),
            "files": [
                {
                    "path": str(folder / f"{out.name}.jsonl"),
                    "split": out.name,
                    "role": out.meta.get("role"),
                    "examples": len(out.examples),
                }
                for out in outs
            ],
        }
        message = f"wrote {folder}: {folder_summary(outs)}"
        echo_event(Event("done", metrics=metrics, message=message))
        return
    if total == 1:
        metrics = {"path": str(outputs[0]), **read_metrics(made[0])}
    else:
        metrics = {
            "paths": [str(output) for output in outputs],
            "files": [
                {"path": str(plan.output), "split": plan.split, **read_metrics(one)}
                for plan, one in zip(plans, made, strict=True)
            ],
        }
    echo_event(Event("done", metrics=metrics, message=f"wrote {', '.join(outputs)}"))


def folder_summary(outs) -> str:
    """The split files of a dataset folder, as the data command reports them."""
    return ", ".join(
        f"{out.name} ({out.meta.get('role') or 'no role'}, {len(out.examples):,} examples)"
        for out in outs
    )


def read_metrics(made) -> dict:
    """A split's examples and label counts (and rows skipped), as events carry them."""
    metrics = {"examples": len(made.examples), "labels": made.label_counts()}
    if made.skipped:
        metrics["skipped"] = dict(made.skipped)
    return metrics


def stage_event(stage: str, message: str):
    """How a run ended other than done: ``error`` or ``cancelled``."""
    from .events import FINAL_STAGES
    from .training import Event

    if stage not in FINAL_STAGES:
        raise ValueError(f"{stage!r} is not a final stage ({', '.join(FINAL_STAGES)})")
    return Event(stage, message=message)


@training_app.command("eval")
@ends_with_an_event
def training_eval(
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="Model folder, Hugging Face repo id or name in models_dir (or a fitted "
            "model). Default: default_model in the config file.",
        ),
    ] = None,
    data: DataOption = None,
    compare: Annotated[
        str | None,
        typer.Option(
            "--compare",
            help="A second model scored after the first (typically the base of a fitted "
            "model), shown beside it. One model is loaded at a time.",
        ),
    ] = None,
    max_input_tokens: MaxInputOption = None,
    reading: Annotated[
        Reading | None,
        typer.Option(
            "--reading",
            case_sensitive=False,
            help="How the models read a prompt, as for `run` (Nemotron: accuracy or "
            "throughput; H2O-Lightning from v1.4: two-way or one-way); with --compare for "
            "both. A fitted model takes the reading it was made in by itself, its base the "
            "default one: pass the fit's to compare like with like.",
        ),
    ] = None,
    no_memory_check: NoMemoryCheckOption = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the results as JSON.")] = False,
    events: Annotated[
        bool,
        typer.Option(
            "--events",
            help="Print the progress as JSON lines on stdout instead of a progress bar and "
            'the results; the last is {"stage": "done"} with the results as --json has them '
            'in "metrics", or {"stage": "error"} or {"stage": "cancelled"}. Asks nothing. '
            "With MLX_DECISION_WATCH_STDIN=1 it stops when a pipe on stdin closes.",
        ),
    ] = False,
) -> None:
    """Score models on labelled examples: accuracy, macro-F1, ECE (and MAE for
    scores), refusals and a confusion matrix per question."""
    from .training import Cancelled, evaluate
    from .training.console import Progress, format_eval, interrupt_cancels

    config = read_config()
    model = config_default(config) if model is None else model_reference(model, config)
    if compare is not None:
        compare = model_reference(compare, config)
    if events and as_json:
        fail("pass --events or --json, not both")
    if (model is None or data is None) and not events and terminal():
        from .training.wizard import Cancelled as MenusLeft
        from .training.wizard import ask_eval

        try:
            model, data = ask_eval(model, data)
        except MenusLeft:
            fail("cancelled")
    if model is None:
        fail("pass -m MODEL")
    if data is None:
        fail("pass --data FILE.jsonl (labelled examples)")
    progress = Progress(sys.stderr, sys.stderr.isatty())
    with interrupt_cancels(sys.stderr) as stop, watched(events, stop):
        try:
            result = evaluate(
                model,
                data,
                compare=compare,
                on_event=echo_event if events else progress,
                cancel=stop,
                check_memory=not no_memory_check,
                **load_options(None, max_input_tokens, reading=reading),
            )
        except Cancelled:
            progress.close()
            if events:
                echo_event(stage_event("cancelled", "stopped before the end"))
            say_cancelled("cancelled")
            raise typer.Exit(130) from None
        except (DecisionError, FileNotFoundError, ValueError, PlatformError) as error:
            progress.close()
            if events:
                echo_event(stage_event("error", str(error)))
            fail(str(error))
    progress.close()
    if events:
        return
    if as_json:
        typer.echo(json.dumps(result.as_json(), indent=2, ensure_ascii=False))
    else:
        typer.echo(format_eval(result))


@training_app.command("label")
@ends_with_an_event
def training_label(
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="The teacher: a model folder, Hugging Face repo id or name in models_dir "
            "(a fitted one answers with its fit). A teacher with a closing calibration "
            "passes good probabilities on.",
        ),
    ] = None,
    data: Annotated[
        Path | None,
        typer.Option(
            "--data",
            help="The rows to label: a dataset folder (its train split; or name a split's "
            "file in it), a mix, or JSON lines. Rows need questions, not labels; with "
            "labels, the teacher is scored on them too.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="The new dataset folder. Default: <data>-<teacher> in the current folder.",
        ),
    ] = None,
    split: Annotated[
        str | None, typer.Option("--split", help="Another split of the dataset to label.")
    ] = None,
    hard: Annotated[
        bool,
        typer.Option(
            "--hard",
            help="Write each answer's top answer as the label instead of its probabilities "
            "(soft labels, the default, train a better student).",
        ),
    ] = False,
    threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            help="Leave out answers less sure than this confidence (0 to 1); a row with "
            "none left is left out.",
        ),
    ] = None,
    sample: Annotated[
        int | None, typer.Option("--sample", help="Label this many rows, drawn at random.")
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Seed of --sample.")] = 0,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace the output folder if it exists.")
    ] = False,
    max_input_tokens: MaxInputOption = None,
    no_memory_check: NoMemoryCheckOption = False,
    events: Annotated[
        bool,
        typer.Option(
            "--events",
            help="Print the progress as JSON lines on stdout instead of a progress bar and "
            'the report; the last is {"stage": "done"} with the report in "metrics", or '
            '{"stage": "error"} or {"stage": "cancelled"}.',
        ),
    ] = False,
) -> None:
    """Label a dataset with a teacher's answers (distillation): the teacher answers
    every row and a new dataset folder is written with its probabilities as soft
    labels (or its top answers with --hard), to fit a student on."""
    from .training import Cancelled, label
    from .training.console import Progress, format_label, interrupt_cancels

    if model is None:
        fail("pass -m TEACHER")
    if data is None:
        fail("pass --data DATASET (rows with questions)")
    model = model_reference(model, read_config())
    progress = Progress(sys.stderr, sys.stderr.isatty())
    with interrupt_cancels(sys.stderr) as stop, watched(events, stop):
        try:
            result = label(
                model,
                data,
                output=output,
                split=split,
                labels="hard" if hard else "soft",
                threshold=threshold,
                sample=sample,
                seed=seed,
                overwrite=overwrite,
                on_event=echo_event if events else progress,
                cancel=stop,
                check_memory=not no_memory_check,
                **load_options(None, max_input_tokens),
            )
        except Cancelled:
            progress.close()
            if events:
                echo_event(stage_event("cancelled", "stopped before the end; nothing written"))
            say_cancelled("cancelled; nothing written")
            raise typer.Exit(130) from None
        except FileExistsError as error:
            progress.close()
            message = str(error).replace("(pass overwrite", "(pass --overwrite")
            if events:
                echo_event(stage_event("error", message))
            fail(message)
        except (DecisionError, FileNotFoundError, ValueError, PlatformError) as error:
            progress.close()
            if events:
                echo_event(stage_event("error", str(error)))
            fail(str(error))
    progress.close()
    if not events:
        typer.echo(format_label(result))


def pairs(value: str | None, flag: str) -> dict[str, str] | None:
    """``a=x,b=y`` as a dict, in order (``\\,`` for a comma in a value)."""
    from .flags import split_pairs

    if value is None:
        return None
    try:
        return split_pairs(value)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint=flag) from None


def terminal() -> bool:
    """Whether menus can be shown: input and output are a terminal."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def question_from_file(path: Path) -> tuple[str, dict]:
    """The one question of a ``-q`` file (a questions map or a whole request body)."""
    try:
        loaded = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise typer.BadParameter(f"cannot read {path}: {error}", param_hint="-q") from None
    questions = loaded.get("questions", loaded) if isinstance(loaded, dict) else None
    if not isinstance(questions, dict) or len(questions) != 1:
        raise typer.BadParameter(
            "the file must hold exactly one question (a questions map or a request body)",
            param_hint="-q",
        )
    [(question_id, question)] = questions.items()
    return question_id, question


def show_made(made, count: int) -> None:
    """The first examples as JSON lines (each image file listed with its size
    instead of the pixels), then the label counts."""
    for example in made.examples[:count]:
        line = example.to_json()
        if example.values:
            line["values"] = example.values
            if not line["labels"]:
                del line["labels"]
        typer.echo(json.dumps(line, ensure_ascii=False))
        for name in example.request.get("images") or []:
            if name in made.images:
                typer.echo(f"  {name}: {image_size(made.images[name])}")
    typer.echo("")
    typer.echo(summary_of_made(made))


def image_size(data: bytes) -> str:
    """An image file's pixels, type and bytes: ``500x375 JPEG, 24 KB``."""
    import io

    import PIL.Image

    with PIL.Image.open(io.BytesIO(data)) as image:
        return f"{image.width}x{image.height} {image.format}, {byte_size(len(data))}"


def byte_size(count: int) -> str:
    if count >= 10**6:
        return f"{count / 1e6:.1f} MB"
    return f"{max(round(count / 1e3), 1)} KB"


def summary_of_made(made) -> str:
    lines = [f"{len(made.examples):,} examples"]
    if made.mapping is not None:
        used = ", ".join(f"{role}={name}" for role, name in made.mapping.columns.items() if name)
        lines[0] += f" ({made.mapping.shape} shape: {used})"
    for question_id, counts in made.label_counts().items():
        listed = ", ".join(f"{label} {count:,}" for label, count in counts.items())
        lines.append(f"labels: {question_id}: {listed}")
    if not made.label_counts():
        for column, body in made.columns().items():
            values = body["values"].items()
            listed = ", ".join(f"{value} {info['rows']:,}" for value, info in values)
            lines.append(f"values: {column}: {listed}")
    if made.images:
        total = sum(len(data) for data in made.images.values())
        lines.append(f"images: {len(made.images):,} files in images/, {byte_size(total)}")
    for reason, count in made.skipped.items():
        lines.append(f"skipped {count:,} rows: {reason}")
    return "\n".join(lines)


ColumnFlag = Annotated[str | None, typer.Option(help="Column name (overrides the guess).")]


@app.command("data")
@ends_with_an_event
def data_command(
    source: Annotated[
        str | None,
        typer.Argument(
            help="hf:ORG/NAME (a Hugging Face dataset), a .csv, .jsonl or .parquet file, or "
            "a folder saved by the datasets library.",
            show_default=False,
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="A dataset folder to write (a path without .jsonl: dataset.json and one "
            "file per split, the rows' label values mapped there; the question may be left "
            "out and written later), or one JSON lines file.",
        ),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(
            help="A coverage-suite dataset with its wording, pinned to its commit: trec, "
            "offensive, sst5, openbookqa or anli-r3 (with --split); or typed-decisions, "
            "five questions per case with soft labels."
        ),
    ] = None,
    subset: Annotated[
        str | None,
        typer.Option(help="The dataset's subset (what the Hugging Face Hub calls a config)."),
    ] = None,
    old_config: Annotated[str | None, typer.Option("--config", hidden=True)] = None,
    split: Annotated[
        list[str] | None,
        typer.Option(
            help="The dataset's split. More than once: one file per split in the dataset "
            "folder -o names (one download, written whole)."
        ),
    ] = None,
    revision: Annotated[str | None, typer.Option(help="A commit, branch or tag.")] = None,
    limit: Annotated[int | None, typer.Option(min=1, help="Only the first N rows.")] = None,
    sample: Annotated[
        list[int] | None,
        typer.Option(
            min=0,
            help="N rows drawn at random (with --seed); 0 takes them all. With several "
            "--split: once for every split, or once per --split, in their order.",
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of --sample.")] = 0,
    show: Annotated[
        int | None,
        typer.Option(min=0, help="Print the first N lines and the label counts; write nothing."),
    ] = None,
    shape: Annotated[
        str | None,
        typer.Option(
            help="text, pair, choice, yesno, rating, object (several columns as the "
            "state: --columns) or image (an image column and its class, written into the "
            "dataset folder's images/; a text column, if named so, is the state). Default: "
            "guessed from the columns."
        ),
    ] = None,
    text: ColumnFlag = None,
    image: Annotated[
        str | None,
        typer.Option(
            help="The image column (a Hugging Face Image feature, or image file paths in a "
            "CSV or JSON lines file, relative to it). Overrides the guess."
        ),
    ] = None,
    columns: Annotated[
        str | None,
        typer.Option(
            help="The state's columns for the object shape: 'A,B,...' (\\, for a comma); "
            "the state is an object of them."
        ),
    ] = None,
    label: ColumnFlag = None,
    premise: ColumnFlag = None,
    hypothesis: ColumnFlag = None,
    question_column: ColumnFlag = None,
    choices: ColumnFlag = None,
    answer: ColumnFlag = None,
    context: ColumnFlag = None,
    question: Annotated[
        str | None,
        typer.Option(help="The question's instructions (yesno: each row's question is used)."),
    ] = None,
    question_id: Annotated[
        str | None, typer.Option("--id", help="The question's id. Default: the dataset's name.")
    ] = None,
    options: Annotated[
        str | None,
        typer.Option(
            help="Option ids and descriptions: 'id=description,...' (\\, for a comma). "
            "Default: the label names."
        ),
    ] = None,
    questions_file: Annotated[
        Path | None,
        typer.Option("--questions", "-q", help="JSON file with the whole question (as run's -q)."),
    ] = None,
    label_map: Annotated[
        str | None,
        typer.Option(help="Raw labels to option ids: '0=negative,1=positive'."),
    ] = None,
    noul: Annotated[
        bool,
        typer.Option("--noul", help="Two classes as a yes/no question (the second class is yes)."),
    ] = False,
    levels: Annotated[
        str | None,
        typer.Option(
            help="rating: level descriptions, lowest first: 'bad,ok,good' (\\, for a comma)."
        ),
    ] = None,
    value_names: Annotated[
        str | None,
        typer.Option(
            help="Into a dataset folder: names of the label's values, shown beside them "
            "('0=Analyst Update,1=Fed | Central Banks'; \\, for a comma).",
        ),
    ] = None,
    roles: Annotated[
        str | None,
        typer.Option(
            help="Into a dataset folder: each split's role, in --split's order: train, "
            "report or evaluate, or parts with their shares joined by + "
            "('train,report:0.5+evaluate:0.5'; seeded, stratified by label). Default: by "
            "the splits' names (train; validation reports; test evaluates).",
        ),
    ] = None,
    no_input: Annotated[
        bool,
        typer.Option(
            "--no-input",
            help="Never ask (also without a terminal); anything left open is an error.",
        ),
    ] = False,
    events: Annotated[
        bool,
        typer.Option(
            "--events",
            help='Print the progress as JSON lines on stdout: {"stage": "check"}, "read" '
            '(the dataset fetched and turned into examples, with the counts), "write", then '
            '"done" with the file and the label counts in "metrics", or "error" or '
            '"cancelled". Asks nothing. With MLX_DECISION_WATCH_STDIN=1 it stops when a pipe '
            "on stdin closes.",
        ),
    ] = False,
) -> None:
    """Turn a dataset into labelled examples for training fit (JSON lines).

    In a terminal, what the flags leave open is asked in menus, which end by
    printing the command that does the same without them.
    """
    from .data.format import write_examples
    from .data.make import DataPlan, parse_roles, split_plans, write_folder
    from .data.sources import SourceError
    from .flags import split_list

    subset = renamed(subset, old_config, "--subset", "--config")
    splits = split or [None]
    plan = DataPlan(
        source=source,
        output=str(output) if output is not None else None,
        preset=preset,
        config=subset,
        split=splits[0],
        revision=revision,
        limit=limit,
        sample=(sample[0] or None) if sample and len(splits) == 1 else None,
        seed=seed,
        show=show,
        shape=shape,
        columns={
            "image": image,
            "text": text,
            "columns": columns,
            "label": label,
            "premise": premise,
            "hypothesis": hypothesis,
            "question": question_column,
            "choices": choices,
            "answer": answer,
            "context": context,
        },
        question_id=question_id,
        instructions=question,
        options=pairs(options, "--options"),
        label_map=pairs(label_map, "--label-map"),
        value_names=pairs(value_names, "--value-names"),
        noul=noul,
        levels=split_list(levels) if levels else None,
    )
    if questions_file is not None:
        if question is not None or options is not None:
            fail("-q holds the whole question; drop --question and --options")
        file_id, plan.question = question_from_file(questions_file)
        plan.questions_file = str(questions_file)
        plan.question_id = question_id or file_id
    try:
        plans = split_plans(plan, splits, sample)
    except SourceError as error:
        if events:
            echo_event(stage_event("error", str(error)))
        fail(str(error))
    folder = plan.folder
    specs = None
    problem = None
    wording_flags = {"--options": options, "--label-map": label_map, "--id": question_id,
                     "--noul": noul or None, "--levels": levels}  # fmt: skip
    given = [flag for flag, value in wording_flags.items() if value is not None]
    if folder and given and not plan.has_wording():
        problem = (
            f"{given[0]} goes with --question (or -q): into a dataset folder without a question "
            "the rows keep their label values, mapped to answers later in dataset.json"
        )
    elif roles and not folder:
        problem = "--roles goes with -o naming a dataset folder"
    elif value_names and not folder:
        problem = "--value-names goes with -o naming a dataset folder"
    elif roles:
        try:
            specs = parse_roles(roles, len(plans))
        except SourceError as error:
            problem = str(error)
    if problem:
        if events:
            echo_event(stage_event("error", problem))
        fail(problem)
    if events:
        data_events(plans, specs)
        return
    if folder and plan.show is None and (plan.source is not None or plan.preset is not None):
        try:
            made = [one.make() for one in plans]
            outs = write_folder(plans, made, specs)
        except FileExistsError:
            fail(f"{plan.output} exists; remove it or pick another -o")
        except (DecisionError, FileNotFoundError, ValueError, OSError) as error:
            fail(str(error))
        for one, made_one in zip(plans, made, strict=True):
            prefix = f"{one.split}: " if len(plans) > 1 else ""
            typer.echo(prefix + summary_of_made(made_one), err=True)
        typer.echo(f"wrote {plan.output}: {folder_summary(outs)}", err=True)
        if plans[0].raw:
            typer.echo(
                "no question yet: add questions and answers to its dataset.json (or write "
                "them in the Studio) before training fit uses it",
                err=True,
            )
        return
    if len(plans) > 1:
        fail("pass -o naming a dataset folder (one file per split)")
    plan = plans[0]
    open_steps = (
        (plan.source is None and plan.preset is None)
        or (plan.output is None and plan.show is None)
        or not (plan.has_wording() or plan.folder)
    )
    try:
        if open_steps and not no_input and terminal():
            from .data.wizard import Cancelled, ask_data, same_without_menus

            try:
                plan, made = ask_data(plan)
            except Cancelled:
                fail("cancelled")
            if plan.show is not None:
                typer.echo(same_without_menus(plan), err=True)
                return
            if plan.folder:
                try:
                    write_folder([plan], [made], specs)
                except FileExistsError:
                    fail(f"{plan.output} exists; remove it or pick another -o")
            else:
                write_examples(plan.output, made.examples)  # the summary was in the preview
            typer.echo(f"wrote {plan.output}", err=True)
            typer.echo(same_without_menus(plan), err=True)
            return
        else:
            if plan.output is None and plan.show is None:
                fail("pass -o FILE.jsonl (or --show N to preview)")
            made = plan.make()
            if plan.show is not None:
                show_made(made, plan.show)
                return
    except (DecisionError, FileNotFoundError, ValueError) as error:
        fail(str(error))
    write_examples(plan.output, made.examples)
    typer.echo(summary_of_made(made), err=True)
    typer.echo(f"wrote {plan.output}", err=True)
