"""Run GLiDE's own code on the parity set and store prompts, token ids and tiny-model answers.

usage: python scripts/make_glide_reference.py [--only ID,ID]
       python scripts/make_glide_reference.py --model FOLDER [--max-tokens N] [--only ID,ID]

The parity set is tests/parity/requests.json (its text requests),
tests/parity/marker/requests.json and tests/parity/glide/requests.json
(GLiDE's edge cases). Needs torch and transformers (not dependencies of the
package) and the releases' small files, fetched into the Hugging Face cache
at the pinned revisions (configs, tokenizers and the `glide/` code, a few
MB each; no weights). Each release's `glide` package is imported from its
own snapshot; the releases' code runs only in this script.

The 0.8B, 2B and 9B releases share their prompt code, tokenizer and chat
template; the script checks that, so the prompts below stand for every
decoder size. Their `glide/model.py` differs only in looping (the 2B ships
the 9B's); its digest per size is in the fixture's meta.

Tiny random models in the 0.8B and the 9B shapes (tests/tiny_models.py,
`write_glide`; the 9B shape with its midloop) are written with the real
tokenizer and decision config and loaded with the release's `Glide` on the
CPU in float32 (the 0.8B shape by the 0.8B release's code, the 9B shape by
the 9B's). Their tokenizer is `Qwen2Tokenizer`, the pattern in the
releases' `tokenizer.json`: what `AutoTokenizer` gives every size under the
releases' pinned transformers (5.17.0). From 5.18 on it picks
`Qwen3_5Tokenizer` for the 0.8B and 2B folders (their config's model type
is `qwen3_5`; the 9B's is `qwen3_5_text`), which splits combining marks
(vowelled Arabic, Devanagari) differently. Each question is prepared alone through the release's own
`_prepare` (its prompt) and tokenizer, and scored alone, as one row of the
release's batch. Each question goes to the release as the request has it,
not as mlx-decision parses it (the release renders a missing `instructions`
as nothing and an explicit null as `null`; the parsed form has None for
both). For a request the wire format refuses, the release's handling of it
is recorded next to the refusal.

Writes tests/parity/glide/reference.json with, per question: the option
keys in the release's order, the prompt text (a SHA-256 and the length
when longer than 4,000 characters), the token count and a SHA-256 of the
token ids, the release's refusal if any (over 255 options, or the prompt
over its 40,000-token limit), and for questions of at most 4,096 tokens
(and the 255-option and 255-level ones) the ids themselves and each tiny
model's raw logits over the options and its probabilities; for the 9B
shape also the final hidden state of the last token (the readout's input).
Refused questions keep their ids up to 1,024 tokens.
Existing entries are kept, so a run can be continued with --only.

With --model (a GLiDE 0.8B, 2B or 9B folder at the pinned revision, such
as `download` writes: the weights, without the release's code) the real
model runs as the release serves it: its own `Glide` from that size's
snapshot, the snapshot's small files and the folder's weights (checked to
be the same release), bfloat16 on MPS (--device), the readout in bfloat16
too, `Qwen2Tokenizer` as above. Every question of the text set is answered
alone, or those up to --max-tokens; refused ones are recorded. Writes
tests/parity/glide/reference-<size>-bf16.json with, per question, the token
count and digest (the same as reference.json's), the logits and the
probabilities, and the run's time and peak MPS memory in the meta; it is
written after each request, so a stopped run continues with --only.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARITY = ROOT / "tests" / "parity"
RELEASES = {
    "0.4b": ("fastino/GLiDE-0.4B", "6bda7ab91aeb36dcad6d27828a8871e548c7fc71"),
    "0.8b": ("fastino/GLiDE-0.8B", "9eacdeec79fa48ec52a8d6f54b331376b4bbfaf0"),
    "2b": ("fastino/GLiDE-2B", "00f122c120cdeed82284106cb77d9bab5a50ad16"),
    "9b": ("fastino/GLiDE-9B", "ab54df5acba0eebf7df45560ffdaacd64e32df3b"),
}
RELEASE_FILES = ["*.json", "*.jinja", "glide/*.py", "LICENSE", "NOTICE"]
# The tiny models' shapes and the release whose code runs each.
SHAPES = {"0.8b": "0.8b", "9b": "9b"}
# Files that must be the same across sizes for one prompt fixture to cover them.
PROMPT_FILES = ("glide/prompt.py", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
MAX_TEXT = 4000  # characters of a prompt stored as text
MAX_IDS = 1024  # token ids stored as a list
TINY_TOKENS = 4096
# Longer, but the only questions with all 255 options or levels.
TINY_ALSO = {"choice_255_options", "glide_score_255_levels"}
SEED = 0


def parity_set() -> list[dict]:
    main = [c for c in json.loads((PARITY / "requests.json").read_text()) if not c.get("images")]
    marker = json.loads((PARITY / "marker" / "requests.json").read_text())
    return main + marker + json.loads((PARITY / "glide" / "requests.json").read_text())


def dump(data: dict) -> str:
    """JSON with one level per line, but lists of numbers on one line."""
    text = json.dumps(data, indent=1, ensure_ascii=False)
    return re.sub(r"\[[-0-9.e,\s]+\]", lambda m: re.sub(r"\s+", "", m[0]).replace(",", ", "), text)


def digest(value) -> str:
    data = value.encode() if isinstance(value, str) else json.dumps(value).encode()
    return hashlib.sha256(data).hexdigest()


def fetch(repo: str, revision: str) -> Path:
    import os

    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download

    load_dotenv(ROOT / ".env")
    folder = snapshot_download(
        repo, revision=revision, allow_patterns=RELEASE_FILES, token=os.environ.get("HF_TOKEN")
    )
    return Path(folder)


def same_files(snapshots: dict[str, Path]) -> dict:
    """Per size, whether each prompt file equals the 0.8B release's, and a
    SHA-256 of its `glide/model.py` (the 2B ships the 9B's, the 0.8B an
    older one; they differ only in looping, which the 0.8B and 2B do not use)."""
    base = snapshots["0.8b"]
    result = {}
    for size, folder in snapshots.items():
        names = ("glide/prompt.py",) if size == "0.4b" else PROMPT_FILES
        result[size] = {
            "same_prompt_files": {
                name: (folder / name).read_bytes() == (base / name).read_bytes() for name in names
            },
            "model_py_sha256": digest((folder / "glide" / "model.py").read_text()),
        }
    for size in ("2b", "9b"):
        different = [n for n, same in result[size]["same_prompt_files"].items() if not same]
        if different:
            raise SystemExit(
                f"GLiDE {size}: {different} differ from 0.8B's, one fixture cannot cover both"
            )
    return result


def import_glide(snapshot: Path, name: str):
    """The release's `glide` package from ``snapshot``, imported as ``name``."""
    package = snapshot / "glide"
    spec = importlib.util.spec_from_file_location(
        name, package / "__init__.py", submodule_search_locations=[str(package)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Reference:
    """The release's `Glide` on a model folder: a tiny one in float32 on the
    CPU, or the real weights (``device``, ``dtype``)."""

    def __init__(self, snapshot: Path, tiny: Path, name: str, device="cpu", dtype=None):
        import torch
        from transformers import Qwen2Tokenizer

        self.package = import_glide(snapshot, name)
        self.model_module = sys.modules[f"{name}.model"]
        glide = self.package.Glide.from_pretrained(
            str(tiny), device=device, dtype=dtype or torch.float32, vision=False
        )
        # The tokenizer of the release's pinned transformers (5.17.0) for every size.
        glide.tokenizer = Qwen2Tokenizer.from_pretrained(str(tiny))
        glide.prompter = sys.modules[f"{name}.prompt"].Prompter(glide.tokenizer, glide.codes)
        self.glide = glide
        self.hidden = None

        def keep(module, inputs, output):
            self.hidden = inputs[0][0].float().tolist()

        self.glide.network.readout.register_forward_hook(keep)

    def prompt(self, state, qid: str, question: dict) -> dict | tuple[dict, list[int]]:
        """The release's prompt record and token ids for one question, or its refusal."""
        glide = self.glide
        try:
            entries, _ = glide._prepare({"state": state, "questions": {qid: question}})
        except self.package.RequestError as error:
            return {"refused": str(error)}
        ((_, _, keys, text),) = entries
        ids = glide.tokenizer([text], add_special_tokens=False)["input_ids"][0]
        result = {"keys": keys}
        if len(text) <= MAX_TEXT:
            result["prompt"] = text
        else:
            result |= {"prompt_sha256": digest(text), "prompt_chars": len(text)}
        result |= {"tokens": len(ids), "ids_sha256": digest(ids)}
        if len(ids) + 8 > glide.max_len:  # the release's own test
            result["refused"] = "prompt exceeds the maximum context length"
        return result, ids

    def answer(self, ids: list[int], count: int, hidden: bool) -> dict:
        glide = self.glide
        row = glide._logits([ids], [None])[0]
        probabilities = self.model_module._softmax(row, count, glide.temperature)
        result = {"logits": row[:count], "probabilities": probabilities}
        if hidden:
            result["hidden"] = self.hidden
        return result


def question_record(references: dict, state, qid: str, question: dict, tiny: bool) -> dict:
    first = references["0.8b"]
    prepared = first.prompt(state, qid, question)
    if isinstance(prepared, dict):
        return prepared
    record, ids = prepared
    for shape, reference in references.items():
        if shape != "0.8b":
            other = reference.prompt(state, qid, question)
            if isinstance(other, dict) or other[1] != ids:
                raise SystemExit(f"{qid}: the {shape} release prepares another prompt: {other}")
    answered = "refused" not in record and (tiny or len(ids) <= TINY_TOKENS)
    if len(ids) <= MAX_IDS or answered:
        record["ids"] = ids
    if answered:
        record["tiny"] = {
            shape: reference.answer(ids, len(record["keys"]), hidden=shape == "9b")
            for shape, reference in references.items()
        }
    return record


# The release's files a real run takes from the folder; the rest come from the snapshot.
WEIGHT_FILES = ("model*.safetensors", "model.safetensors.index.json", "readout.safetensors")
# Files that must be the same in the folder and the snapshot.
SAME_FILES = ("config.json", "decision_config.json", "tokenizer.json", "tokenizer_config.json")
MEMORY_FRACTION = 0.7  # of the GPU's working set, on MPS


def release_folder(model: Path, snapshot: Path, into: Path) -> Path:
    """The snapshot's small files with links to ``model``'s weights."""
    import shutil

    for name in SAME_FILES:
        if (model / name).read_bytes() != (snapshot / name).read_bytes():
            raise SystemExit(f"{model}: {name} is not the pinned release's")
    into.mkdir()
    for file in snapshot.iterdir():
        if file.is_file() and not file.name.startswith("model"):
            shutil.copy(file, into / file.name)
    for pattern in WEIGHT_FILES:
        for file in model.glob(pattern):
            (into / file.name).symlink_to(file.resolve())
    return into


def real_main(args) -> None:
    """The release's code on the real weights (``--model``)."""
    import torch
    import transformers

    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request

    torch.set_grad_enabled(False)
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(MEMORY_FRACTION)
    model = args.model.resolve()
    name = json.loads((model / "decision_config.json").read_text()).get("model_name", "")
    size = args.size or name.removeprefix("glide-")
    if size not in ("0.8b", "2b", "9b"):
        raise SystemExit(f"{model}: not a GLiDE decoder ({name!r}); name it with --size")
    repo_id, revision = RELEASES[size]
    snapshot = fetch(repo_id, revision)
    out = args.out or PARITY / "glide" / f"reference-{size}-bf16.json"
    existing = json.loads(out.read_text()) if out.exists() else {}
    results = existing.get("results", {})
    seconds, peak = existing.get("meta", {}).get("seconds", 0.0), 0
    cases = [c for c in parity_set() if not args.only or c["id"] in set(args.only.split(","))]

    with tempfile.TemporaryDirectory() as folder:
        start = time.perf_counter()
        release = release_folder(model, snapshot, Path(folder) / "release")
        reference = Reference(
            snapshot, release, f"glide_{size.replace('.', '_')}", args.device, torch.bfloat16
        )
        glide = reference.glide
        print(f"loaded {repo_id} in {time.perf_counter() - start:.0f} s", flush=True)
        for case in cases:
            start = time.perf_counter()
            try:
                request = parse_request({"state": case["state"], "questions": case["questions"]})
            except DecisionError as error:
                results[case["id"]] = {"refused": str(error)}
                continue
            entries = {}
            for qid in request.questions:
                prepared = reference.prompt(case["state"], qid, case["questions"][qid])
                if isinstance(prepared, dict):
                    entries[qid] = prepared
                    continue
                record, ids = prepared
                entry = {"tokens": record["tokens"], "ids_sha256": record["ids_sha256"]}
                if "refused" in record:
                    entry["refused"] = record["refused"]
                elif args.max_tokens is None or len(ids) <= args.max_tokens:
                    entry |= reference.answer(ids, len(record["keys"]), hidden=False)
                entries[qid] = entry
            results[case["id"]] = entries
            took = time.perf_counter() - start
            seconds += took
            if args.device == "mps":
                peak = max(peak, torch.mps.driver_allocated_memory())
            print(f"{case['id']}: {took:.1f} s, {peak / 1e9:.1f} GB", flush=True)
            meta = {
                "repo_id": repo_id,
                "revision": revision,
                "model": "release",
                "device": args.device,
                "dtype": str(next(glide.network.parameters()).dtype),
                "readout_dtype": str(glide.network.readout.weight.dtype),
                "tokenizer": type(glide.tokenizer).__name__,
                "temperature": glide.temperature,
                "max_len": glide.max_len,
                "max_tokens": args.max_tokens,
                "seconds": round(seconds),
                "peak_mps_gb": round(
                    max(peak / 1e9, existing.get("meta", {}).get("peak_mps_gb", 0)), 1
                ),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            }
            out.write_text(dump({"meta": meta, "results": results}) + "\n")
    print(f"wrote {len(results)} results to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated request ids")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path, help="run the real model in this folder")
    parser.add_argument("--size", choices=["0.8b", "2b", "9b"], help="--model's size")
    parser.add_argument("--device", default="mps", help="device for --model (default: mps)")
    parser.add_argument("--max-tokens", type=int, help="--model: answer questions up to this")
    args = parser.parse_args()
    if args.model:
        real_main(args)
        return
    args.out = args.out or PARITY / "glide" / "reference.json"
    import torch
    import transformers

    sys.path.insert(0, str(ROOT / "tests"))
    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request
    from tiny_models import GLIDE_SHAPES, write_glide

    torch.set_grad_enabled(False)
    snapshots = {size: fetch(*release) for size, release in RELEASES.items()}
    same = same_files(snapshots)
    existing = json.loads(args.out.read_text())["results"] if args.out.exists() else {}
    cases = parity_set()
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    results = dict(existing)
    start_all = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        references = {}
        for shape, size in SHAPES.items():
            tiny = write_glide(Path(folder) / shape, shape, seed=SEED, files_from=snapshots[size])
            references[shape] = Reference(snapshots[size], tiny, f"glide_{size.replace('.', '_')}")
        for case in cases:
            start = time.perf_counter()
            tiny = case["id"] in TINY_ALSO
            try:
                request = parse_request({"state": case["state"], "questions": case["questions"]})
            except DecisionError as error:
                results[case["id"]] = {
                    "refused": str(error),
                    "release": {
                        qid: question_record(references, case["state"], qid, question, tiny)
                        for qid, question in case["questions"].items()
                    },
                }
            else:
                questions = case["questions"]
                results[case["id"]] = {
                    qid: question_record(references, case["state"], qid, questions[qid], tiny)
                    for qid in request.questions
                }
            print(f"{case['id']}: {time.perf_counter() - start:.1f} s", flush=True)
        glide = references["0.8b"].glide
        meta = {
            "releases": {size: {"repo_id": r, "revision": v} for size, (r, v) in RELEASES.items()},
            "code": same,
            "seed": SEED,
            "shapes": {shape: {**GLIDE_SHAPES[shape], "code": SHAPES[shape]} for shape in SHAPES},
            "temperature": glide.temperature,
            "max_len": glide.max_len,
            "tiny_tokens": TINY_TOKENS,
            "device": "cpu",
            "dtype": str(next(glide.network.parameters()).dtype),
            "tokenizer": type(glide.tokenizer).__name__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump({"meta": meta, "results": results}) + "\n")
    print(f"wrote {len(results)} results to {args.out} in {time.perf_counter() - start_all:.0f} s")


if __name__ == "__main__":
    main()
