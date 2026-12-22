"""Run Nemotron 3.5 Decision's own code on the parity set and store token ids and answers.

usage: python scripts/make_nemotron_reference.py [--only ID,ID]
       python scripts/make_nemotron_reference.py --model FOLDER [--max-tokens N]

For nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 at the pinned revision. Its
code needs transformers 5.23 or 5.24 (`transformers.decision`, and the
encoding of control tokens in a request as plain text); run this from an
environment that has it next to torch and mlx-decision's own dependencies.
The release's small files are fetched into the Hugging Face cache (no
weights). The requests are tests/parity/requests.json,
tests/parity/marker/requests.json, tests/parity/pplx/v1.2-requests.json,
tests/parity/pplx/v1.3-requests.json and tests/parity/nemotron/requests.json.

Each request is parsed by mlx-decision first (one the wire format refuses is
recorded as refused), then prepared by the release's `prepare_decisions` at
the input limit: 32,768 tokens (mlx-decision's default; the release allows
131,072), or the case's `max_input_tokens`. It is read in both of the
layouts mlx-decision serves:

- `accuracy`, the release's default `state_sees_own_question`: one sequence
  per question, the state part followed by that question's part;
- `throughput`, its `state_sees_no_questions`: the state part once, then
  every question's part. The release refuses such a read when the whole
  request is over the token limit or has more than 1,024 options; its
  questions, which never see each other, are then read one by one
  (`split`).

Two tiny random models (tests/tiny_models.py, `write_nemotron`) answer on
the CPU in float32: `release` with the release's position settings, `early`
with the original length cut from 16,384 to 64 tokens, so that short
requests reach the scaling of later positions too.

Writes tests/parity/nemotron/reference.json with, per request: the state
part and each question's part (token count, SHA-256 of the sequence's ids,
and the ids themselves up to 2,048 tokens), the tokens each layout reads,
and each model's option logits per layout and question when every sequence
is that short (and for the requests in LONG), or the release's refusal.

With --model (the release folder with its weights), the release's code
answers in bf16 on MPS instead, for every request whose sequences have at
most --max-tokens tokens (default 4,096), and writes
tests/parity/nemotron/reference-bf16.json after every request, so an
interrupted run continues where it stopped.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARITY = ROOT / "tests" / "parity"
REPO = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
REVISION = "cb83b363e8cbef0b2345a5f656eee0c5fc820146"
REQUESTS = (
    "requests.json",
    "marker/requests.json",
    "pplx/v1.2-requests.json",
    "pplx/v1.3-requests.json",
    "nemotron/requests.json",
)
LAYOUTS = {"accuracy": "state_sees_own_question", "throughput": "state_sees_no_questions"}
MAX_INPUT_TOKENS = 32768
TINY_TOKENS = 2048
# Read past the original length of 16,384 positions, answers stored too.
LONG = ("ledger_18k_truncated",)
SEED = 0


def parity_set(only: str | None) -> list[dict]:
    cases = [case for file in REQUESTS for case in json.loads((PARITY / file).read_text())]
    if only:
        wanted = set(only.split(","))
        cases = [case for case in cases if case["id"] in wanted]
    return cases


def dump(data: dict) -> str:
    """JSON with one level per line, but lists of numbers on one line."""
    text = json.dumps(data, indent=1, ensure_ascii=False)
    return re.sub(r"\[[-0-9.e,\s]+\]", lambda m: re.sub(r"\s+", "", m[0]).replace(",", ", "), text)


def ids_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def fetch() -> Path:
    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download

    load_dotenv(ROOT / ".env")
    return Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            ignore_patterns=["*.safetensors"],
            token=os.environ.get("HF_TOKEN"),
        )
    )


def release_class(release: Path):
    """The release's model class, from its own code."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(
        "modeling_nemotron_decision.NemotronForDecision", str(release)
    )


def request_body(case: dict, parse_request) -> dict:
    """The request as the release takes it, once mlx-decision parsed it (raises if refused).
    Fields a question leaves out stay out; images are passed on for the release to refuse."""
    parsed = parse_request({"state": case["state"], "questions": case["questions"]})
    body = {
        "state": case["state"],
        "questions": {
            question_id: question.model_dump(exclude_unset=True)
            for question_id, question in parsed.questions.items()
        },
    }
    if case.get("images"):
        body["images"] = case["images"]
    return body


def reads(model, tokenizer, request: dict, layout: str) -> tuple[list, bool]:
    """The release's prepared reads in ``layout``, and whether a shared read was over
    a limit and split into its questions."""

    def prepare(questions: dict) -> list:
        return model.prepare_decisions(
            {**request, "questions": questions},
            tokenizer=tokenizer,
            decision_attention_layout=LAYOUTS[layout],
        )

    try:
        return prepare(request["questions"]), False
    except ValueError as error:
        if "exceeds the read limit" not in str(error):
            raise
    return [read for item in request["questions"].items() for read in prepare(dict([item]))], True


def record(model, tokenizer, request: dict) -> tuple[dict, dict[str, list]]:
    """A request's token ids and usage, and its reads per layout."""
    prepared = {}
    split = False
    for layout in LAYOUTS:
        prepared[layout], was_split = reads(model, tokenizer, request, layout)
        split = split or was_split
    separator = model.decision_config.state_end_token_id
    sequences = [read.model_inputs["input_ids"][0].tolist() for read in prepared["accuracy"]]
    length = sequences[0].index(separator) + 1
    state = sequences[0][:length]
    assert all(ids[:length] == state for ids in sequences)
    parts = [ids[length:] for ids in sequences]
    # The shared read is the same state part and the same question parts.
    joined = [read.model_inputs["input_ids"][0].tolist() for read in prepared["throughput"]]
    if split:
        assert joined == [state + part for part in parts]
    else:
        assert joined == [state + [token for part in parts for token in part]]
    short = max(map(len, sequences)) <= TINY_TOKENS
    questions = []
    for question_id, ids, part in zip(request["questions"], sequences, parts, strict=True):
        entry = {"question": question_id, "tokens": len(ids), "ids_sha256": ids_digest(ids)}
        if short:
            entry["ids"] = part
        questions.append(entry)
    result = {
        "state": {
            "tokens": length,
            "ids_sha256": ids_digest(state),
            **({"ids": state} if short else {}),
        },
        "questions": questions,
        "input_tokens": {
            "accuracy": sum(map(len, sequences)),
            "throughput": length + sum(map(len, parts)),
        },
        **({"split": True} if split else {}),
    }
    return result, prepared


def answers_of(model, prepared: dict[str, list]) -> dict:
    """Each question's option logits per layout (every temperature is 1)."""
    answers = {}
    for layout, batches in prepared.items():
        answers[layout] = {}
        for read in batches:
            scores = model.decide(**read.model_inputs)
            for question, score in zip(read.questions, scores, strict=True):
                answers[layout][question["name"]] = [round(v, 7) for v in score.tolist()]
    return answers


def load_model(model_class, folder: Path, **options):
    model = model_class.from_pretrained(folder, attn_implementation="sdpa", **options).eval()
    assert set(model.decision_config.temperature.values()) == {1}
    return model


def versions(model) -> dict:
    import torch
    import transformers

    parameter = next(model.parameters())
    return {
        "release": {"repo_id": REPO, "revision": REVISION},
        "layouts": LAYOUTS,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "device": parameter.device.type,
        "dtype": str(parameter.dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def real_reference(args) -> None:
    """The release's code on its weights (bf16, MPS)."""
    import torch
    from transformers import AutoTokenizer

    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request

    release = args.model.resolve()
    # Not device_map="mps": transformers 5.23's threaded loading crashes writing to it.
    model = load_model(release_class(release), release, dtype=torch.bfloat16).to("mps")
    tokenizer = AutoTokenizer.from_pretrained(release)
    out = args.out or PARITY / "nemotron" / "reference-bf16.json"
    results = json.loads(out.read_text())["results"] if out.exists() else {}
    meta = {**versions(model), "max_tokens": args.max_tokens}
    for case in parity_set(args.only):
        if case["id"] in results:
            continue
        model.decision_config.max_input_tokens = case.get("max_input_tokens", MAX_INPUT_TOKENS)
        try:
            result, prepared = record(model, tokenizer, request_body(case, parse_request))
        except (DecisionError, ValueError):
            continue
        # The shared read is at least as long as any single question's.
        if max(r.model_inputs["input_ids"].numel() for r in prepared["throughput"]) > (
            args.max_tokens
        ):
            continue
        start = time.perf_counter()
        results[case["id"]] = {
            "questions": [
                {key: value for key, value in question.items() if key != "ids"}
                for question in result["questions"]
            ],
            "answers": answers_of(model, prepared),
        }
        torch.mps.empty_cache()
        out.write_text(dump({"meta": meta, "results": results}) + "\n")
        print(f"{case['id']}: {time.perf_counter() - start:.1f} s", flush=True)
    print(f"{len(results)} results in {out}")


def tiny_reference(args) -> None:
    """The release's code on the tiny random models (float32, CPU)."""
    import torch
    from transformers import AutoTokenizer

    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request

    sys.path.insert(0, str(ROOT / "tests"))
    from tiny_models import NEMOTRON_SHAPES, write_nemotron

    release = fetch()
    model_class = release_class(release)
    tokenizer = AutoTokenizer.from_pretrained(release)
    out = args.out or PARITY / "nemotron" / "reference.json"
    results = json.loads(out.read_text())["results"] if args.only and out.exists() else {}
    models = {}
    with tempfile.TemporaryDirectory() as folder:
        for shape in NEMOTRON_SHAPES:
            tiny = write_nemotron(Path(folder) / shape, release, seed=SEED, shape=shape)
            models[shape] = load_model(model_class, tiny, dtype=torch.float32)
            # Off the files, which go with the folder.
            for parameter in models[shape].parameters():
                parameter.data = parameter.data.clone()
    first = models["release"]
    for case in parity_set(args.only):
        start = time.perf_counter()
        limit = case.get("max_input_tokens", MAX_INPUT_TOKENS)
        try:
            request = request_body(case, parse_request)
        except DecisionError as error:
            results[case["id"]] = {"refused": str(error), "by": "wire format"}
            continue
        first.decision_config.max_input_tokens = limit
        try:
            result, prepared = record(first, tokenizer, request)
        except ValueError as error:
            results[case["id"]] = {"limit": limit, "refused": str(error), "by": "release"}
            print(f"{case['id']}: refused by the release: {error}", flush=True)
            continue
        result = {"limit": limit, **result}
        longest = max(question["tokens"] for question in result["questions"])
        if longest <= TINY_TOKENS or case["id"] in LONG:
            result["answers"] = {
                shape: answers_of(model, prepared) for shape, model in models.items()
            }
        results[case["id"]] = result
        print(f"{case['id']}: {longest} tokens, {time.perf_counter() - start:.1f} s", flush=True)
    config = first.decision_config
    meta = {
        **versions(first),
        "seed": SEED,
        "tiny_tokens": TINY_TOKENS,
        "readout_token_id": config.readout_token_id,
        "state_end_token_id": config.state_end_token_id,
        "labels": len(config.labels["choice"]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump({"meta": meta, "results": results}) + "\n")
    print(f"wrote {len(results)} results to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated request ids")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path, help="release folder: run its real weights")
    parser.add_argument("--max-tokens", type=int, default=4096, help="with --model: longest read")
    args = parser.parse_args()
    # The release's code is copied into transformers' module cache: keep it out of the user's.
    with tempfile.TemporaryDirectory() as modules:
        os.environ["HF_MODULES_CACHE"] = modules
        import torch

        torch.set_grad_enabled(False)
        if args.model:
            real_reference(args)
        else:
            tiny_reference(args)


if __name__ == "__main__":
    main()
