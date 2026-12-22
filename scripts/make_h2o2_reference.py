"""Run H2O-Lightning-4B v2.0's own serving code on the parity set; store reads and answers.

usage: python scripts/make_h2o2_reference.py [--release PATH] [--only ID,ID]
       python scripts/make_h2o2_reference.py --model PATH [--max-tokens N] [--only ID,ID]

The parity set is tests/parity/requests.json, tests/parity/marker/requests.json,
tests/parity/h2o/requests.json and tests/parity/h2o/v2.0-requests.json (the
default path's edge cases: re-reads on and off by their gate, more than 26
options, "I don't know" options, a state over the cut). A case may build its
state from another case's (``state_from``: that case's state ``times`` times
over, joined by a blank line), so a state over the cut needs no large file.
Needs torch, torchvision, transformers and Pillow (not dependencies of the
package) and the release's small files: without --release they are fetched
into the Hugging Face cache at the pinned revision (everything but the
weights and the card's assets, about 40 MB).

v2.0 serves through vLLM (H2O's build with per-request attention and a
residual capture) behind a standard-library shim (`h2o_lightning_shim.py`)
with a calibration head (`calhead_head.py`, numpy). The shim's own `Shim`
runs here, imported from the release's code, in the release's default
reading: the two-way read, the per-type temperatures, the text re-read (a
choice or yes/no question under 0.90, when the request's prompts are at most
2,000 tokens with their shared head counted once, the user turn written
twice and the reads averaged), the image re-read (a question under 0.80 at
3,276,800 pixels, averaged), the calibration head, and the yes/no floor
applied last, as the shim's HTTP handler does. The release's default mode
(`aa`) adds the "I don't know" rule; it is run too for requests with an
"I don't know" option, and the default path without the rule is the
`decision_index` mode (the same settings without it; no router head ships,
so `aa` reasons no further). From v2.0.6 `decision_index` turns the yes/no
floor off; the shipped floor is set explicitly, which the shim lets win, so
it stays `aa` without the rule. The shim quotes the control spellings in
the user turn (v2.0.3) and counts a request's images against the state's
budget (v2.0.4). `SHIM_CALHEAD_TRACE=1` keeps the head's inputs.

vLLM's part is a stand-in engine with transformers, as the release's engine
computes it:
- the tokenizer is `tokenizer/tokenizer.json` loaded as written (Qwen3.5's
  own split; checked against the release's tokenizer contract);
- the chat template is the release's, with images as vLLM expands them (the
  folder's image processor at the request's `max_pixels`);
- `Qwen3_5ForConditionalGeneration` runs with the full-attention layers
  unmasked for a two-way read (the Gated DeltaNet layers stay causal) and
  the logits in float32;
- a letter read takes the log-softmax over the option letters' logits (the
  letter mask applied before the log-probabilities, which the shim checks);
- a read of more than 26 options takes the log-softmax over the vocabulary
  at the labels' token ids (no mask);
- a letter read also returns the residual stream entering the head's layers
  (`hidden_states[L]`, the output of block L-1, in the model's dtype) at the
  prompt's last token as float16, as H2O's vLLM build does
  (`_maybe_add_hidden_state` at commit a36449a).

The model is a tiny random one in the release's layout
(tests/tiny_models.py, `write_h2o` with the release's files; its random
calibration head reads layers 2, 4, 5 and 7 of 8 at width 64, so the shim's
head module is pointed at those) on the CPU in float32. Prompts over 4,096
tokens are tokenized but not read; such requests keep their token ids only.

Writes tests/parity/h2o/reference-v2.0.json with, per request: the input
tokens (shared head once) and the processed ones (re-reads too), and per
question the first read (token count and digest, its ids when short, image
grids, the letter log-probabilities, the residual), the text or image re-read
when one was made (token count, digest, grids, log-probabilities), the head's
features and z, the answer, and the "I don't know" answer for `aa`. Under
"limits": the token ids of the text requests over 8,192 and 32,768 tokens as
the shim fits them to a vLLM started with that context. Existing entries are
kept, so a run can be continued with --only.

With --model (the release folder with its weights, at the pinned revision)
the real model runs instead: bfloat16 on MPS, the logits in float32 (the
release's `"head_dtype": "float32"`), every request whose prompts are at
most --max-tokens long (a longer first read stops its request before it is
read), no token ids or residuals kept; the shim's start-up checks run (the
two-way probe's separation, the residual capture). Writes
tests/parity/h2o/reference-v2.0-bf16.json, after every request, so a stopped
run keeps what it has and goes on with --only.
"""

import argparse
import base64
import copy
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARITY = ROOT / "tests" / "parity"
REPO_ID = "h2oai/h2o-lightning-4b"
TAG = "v2.0.6"
REVISION = "0035e3cf8c9945d227c49a55e5eef725090cd0e5"
MAX_MODEL_LEN = 131072  # MAX_LEN in the release's serve.sh
LIMITS = (8192, 32768)  # lowered contexts (text, token ids only)
TINY_TOKENS = 4096
SEED = 0
MEMORY_FRACTION = 0.7  # of the GPU's working set, on MPS
# With the shipped floor: the release's default (aa) without the "I don't know" rule.
DEFAULT_MODE = "decision_index"
IDK_MODE = "aa"


def parity_set() -> list[dict]:
    cases = []
    for path in (
        "requests.json",
        "marker/requests.json",
        "h2o/requests.json",
        "h2o/v2.0-requests.json",
    ):
        cases += json.loads((PARITY / path).read_text())
    return expand(cases)


def expand(cases: list[dict]) -> list[dict]:
    """Cases with ``state_from`` get that case's state ``times`` times over."""
    by_id = {case["id"]: case for case in cases}
    out = []
    for case in cases:
        source = case.get("state_from")
        if source:
            text = by_id[source["case"]]["state"]
            case = {**case, "state": "\n\n".join([text] * source["times"])}
            del case["state_from"]
        out.append(case)
    return out


def dump(data: dict) -> str:
    """JSON with one level per line, but lists of numbers on one line."""
    text = json.dumps(data, indent=1, ensure_ascii=False)
    return re.sub(r"\[[-0-9.e,\s]+\]", lambda m: re.sub(r"\s+", "", m[0]).replace(",", ", "), text)


def ids_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def data_uri(image) -> str:
    """A parity image as the shim takes it: a PNG data URI (lossless)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def fetch_release() -> Path:
    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download

    load_dotenv(ROOT / ".env")
    return Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            ignore_patterns=["*.safetensors", "assets/*", "di_tools/*"],
            token=os.environ.get("HF_TOKEN"),
        )
    )


def shim_folder(release: Path, tiny: Path, into: Path) -> Path:
    """The release's code beside the tiny model's head and serve config (the
    shim loads the head from its own folder)."""
    into.mkdir()
    for path in release.iterdir():
        if path.suffix == ".py" or path.name in ("tokenizer", "tokenizer_contract.json"):
            (shutil.copytree if path.is_dir() else shutil.copy)(path, into / path.name)
    for name in ("serve_config.json", "calhead_4b_yfr.json", "calhead_4b_yfr.npz"):
        shutil.copy(tiny / name, into / name)
    return into


class OverLimit(Exception):
    """A question's first read is longer than the run's --max-tokens."""


class Engine:
    """vLLM's part for the shim: tokenizer, chat template, images, the model.

    ``real``: the release's own weights in bfloat16 on ``device`` (every
    prompt read, but a first read over ``limit`` raises OverLimit before it
    runs; ``first`` is the number of first reads, one per question, that
    come before any re-read); otherwise the tiny model in float32 on the CPU (prompts up
    to TINY_TOKENS read, longer ones only tokenized). ``reads`` collects one
    entry per read, in the order the shim makes them.
    """

    def __init__(self, shim, folder: Path, files: Path, layers, real=False, device="cpu"):
        import torch
        import transformers.models.qwen3_5.modeling_qwen3_5 as modeling
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast, Qwen3_5ForConditionalGeneration
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        self.torch, self.modeling, self.shim = torch, modeling, shim
        self.base = "stand-in engine"
        self.model = None
        self.real, self.device, self.files = real, device, files
        # The served tokenizer: tokenizer/tokenizer.json as written.
        self.tokenizer = Tokenizer.from_file(str(files / "tokenizer" / "tokenizer.json"))
        contract = json.loads((files / "tokenizer_contract.json").read_text())
        for probe in contract["probes"]:
            ids = self.tokenizer.encode(probe["text"], add_special_tokens=False).ids
            assert ids == probe["ids"], f"tokenizer contract: {probe['text'][:40]!r}"
        self.templater = PreTrainedTokenizerFast(
            tokenizer_object=self.tokenizer,
            chat_template=(files / "tokenizer" / "chat_template.jinja").read_text(),
        )
        dtype = torch.bfloat16 if real else torch.float32
        self.network = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                folder, dtype=dtype, attn_implementation="sdpa"
            )
            .to(device)
            .eval()
        )
        self.head = self.network.get_input_embeddings().weight.float()
        self.attention = [
            m for m in self.network.modules() if isinstance(m, modeling.Qwen3_5Attention)
        ]
        self.blocks = self.network.model.language_model.layers
        self.layers = list(layers)
        self.letters = [self.tokenizer.token_to_id(letter) for letter in shim.LETTERS]
        self.Processor = Qwen2VLImageProcessor
        self.processors = {}
        self.reads = []
        self.context = MAX_MODEL_LEN
        self.limit, self.first = None, 0

    # vLLM's endpoints, as the shim calls them.
    def call(self, method, path, body=None):
        if (method, path) == ("GET", "/v1/models"):
            return 200, {"data": [{"id": "h2oai/h2o-lightning-4b", "max_model_len": self.context}]}
        if (method, path) == ("POST", "/tokenize") and "messages" in body:
            pixels = (body.get("mm_processor_kwargs") or {}).get("max_pixels", 0)
            text, _ = self.render(body["messages"], pixels)
            return 200, {"tokens": self.tokenize(text)}
        raise AssertionError((method, path))

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def tokenize_chat(self, messages):
        return self.tokenize(self.render(messages, 0)[0])

    def render(self, messages, max_pixels):
        """vLLM's prompt for chat messages: the template's text with each
        image's pad expanded into its tokens, and the processed images."""
        from PIL import Image

        conversation, images = [], []
        for message in messages:
            parts = []
            for part in message["content"]:
                if part["type"] == "image_url":
                    raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                    images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append({"type": "text", "text": part["text"]})
            conversation.append({"role": message["role"], "content": parts})
        text = self.templater.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not images:
            return text, None
        if max_pixels not in self.processors:
            self.processors[max_pixels] = self.Processor.from_pretrained(
                self.files, **({"max_pixels": max_pixels} if max_pixels else {})
            )
        processor = self.processors[max_pixels]
        batch = processor(images=images, return_tensors="pt")
        merge = processor.merge_size**2
        for grid in batch["image_grid_thw"]:
            text = text.replace("<|image_pad|>", "<|IMG|>" * (int(grid.prod()) // merge), 1)
        return text.replace("<|IMG|>", "<|image_pad|>"), batch

    def read(self, messages, n, max_pixels=0, item_errors=(), attention_mode=None):
        """A letter read: (the shim's letter log-probabilities, usage with the residual)."""
        logits, usage, residual = self.forward(messages, max_pixels, attention_mode, n)
        letter = self.torch.log_softmax(logits[self.letters[:n]], -1)
        top = sorted(
            ((self.shim.LETTERS[i], float(letter[i])) for i in range(n)), key=lambda x: -x[1]
        )
        usage["residual_features"] = {
            "layers": self.layers,
            "pooling": ["last"],
            "dtype": "float16",
            "dim": len(residual) // len(self.layers),
            "data": base64.b64encode(residual.tobytes()).decode("ascii"),
        }
        return self.shim.letter_logprobs(top, n), usage

    def read_wide(self, messages, groups, max_pixels=0, item_errors=(), attention_mode=None):
        """A read of more than 26 labels by token id: no mask, no residual."""
        logits, usage, _ = self.forward(messages, max_pixels, attention_mode, len(groups))
        logp = self.torch.log_softmax(logits, -1)
        got = {i: float(logp[i]) for _, ids in groups for i in ids}
        return self.shim.wide_logprobs(got, groups), usage

    def forward(self, messages, max_pixels, mode, n):
        text, batch = self.render(messages, max_pixels)
        tokens = self.tokenize(text)
        if len(tokens) > self.context:
            raise self.shim.Unprocessable(
                f"over the server's context limit: {len(tokens)} tokens of {self.context}"
            )
        entry = {
            "tokens": tokens,
            "text": text,
            "mode": mode or "causal",
            "max_pixels": max_pixels,
            "options": n,
        }
        if batch is not None:
            entry["image_grids"] = batch["image_grid_thw"].tolist()
        import numpy as np

        first = len(self.reads) < self.first
        if self.real and first and self.limit is not None and len(tokens) > self.limit:
            raise OverLimit(f"{len(tokens)} tokens over the limit of {self.limit}")
        if self.real or len(tokens) <= TINY_TOKENS:
            logits, residual = self.run(tokens, mode == "bidirectional", batch)
            entry["read"] = True
        else:
            # Not read: the request's answers are not kept.
            logits = self.torch.zeros(self.head.shape[0])
            residual = np.zeros(len(self.layers) * self.head.shape[1], dtype="<f2")
            entry["read"] = False
        entry["residual"] = residual
        self.reads.append(entry)
        return logits, {"prompt_tokens": len(tokens)}, residual

    def run(self, tokens, two_way, batch):
        """The float32 logits at the last token and the residual stream entering
        the head's layers there (float16)."""
        torch, device = self.torch, self.device
        kwargs = {}
        if batch is not None:
            pad = self.network.config.image_token_id
            kwargs = {
                "pixel_values": batch["pixel_values"].to(device, self.network.dtype),
                "image_grid_thw": batch["image_grid_thw"].to(device),
                "mm_token_type_ids": torch.tensor([[int(t == pad) for t in tokens]], device=device),
            }
        captured = {}

        def capture(index):
            def hook(module, args, kwargs):
                hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                captured[index] = hidden[0, -1].detach()

            return hook

        hooks = [
            self.blocks[index].register_forward_pre_hook(capture(index), with_kwargs=True)
            for index in self.layers
        ]
        create_causal_mask = self.modeling.create_causal_mask
        if two_way:
            # No mask and is_causal False: the full-attention layers read both ways.
            self.modeling.create_causal_mask = lambda **_: None
            for layer in self.attention:
                layer.is_causal = False
        try:
            with torch.no_grad():
                output = self.network.model(
                    input_ids=torch.tensor([tokens], device=device), **kwargs
                )
                logits = self.head @ output.last_hidden_state[0, -1].float()
        finally:
            self.modeling.create_causal_mask = create_causal_mask
            for layer in self.attention:
                layer.is_causal = True
            for hook in hooks:
                hook.remove()
        residual = torch.cat([captured[index] for index in self.layers]).to(torch.float16)
        return logits.cpu(), residual.cpu().numpy().astype("<f2")


class Reference:
    """The release's shim with the stand-in engine, in its default reading
    (``decision_index``) and its default mode (``aa``, the "I don't know" rule)."""

    def __init__(
        self, code: Path, files: Path, folder: Path, layers=None, real=False, device="cpu"
    ):
        """``code``: the release's code with the serve config and head to use;
        ``files``: the release's small files (tokenizer, template, image
        processor); ``folder``: the model whose weights run; ``layers``: the
        head's residual layers when they are not the release's (a tiny model)."""
        # Reads one at a time, in question order, so each read is its question's.
        os.environ["SHIM_QUESTION_THREADS"] = "1"
        sys.path.insert(0, str(code))
        import calhead_head
        import h2o_lightning_shim as shim

        if layers is not None:
            manifest = json.loads((code / "calhead_4b_yfr.json").read_text())
            calhead_head.RES_LAYERS = list(layers)
            calhead_head.RES_DIM = manifest["residual"]["dim"]
        self.shim, self.real = shim, real
        config = json.loads((code / "serve_config.json").read_text())
        # From v2.0.6 the decision_index mode serves without the yes/no floor
        # (aa and jevbench keep it); an explicit setting wins in every mode, so
        # the shipped floor keeps decision_index as aa without the rule.
        env = {"SHIM_CALHEAD_TRACE": "1", "SHIM_NOUL_FLOOR": str(config["noul_floor"])}
        self.contracts = {
            mode: shim.Contract(config, shim.mode_env(mode, env, "image" in config))
            for mode in (DEFAULT_MODE, IDK_MODE)
        }
        contract = self.contracts[DEFAULT_MODE]
        assert contract.attention_mode == "bidirectional" and contract.calhead is not None
        self.engine = Engine(shim, folder, files, calhead_head.RES_LAYERS, real, device)
        self.servers = {mode: shim.Shim(c, vllm=self.engine) for mode, c in self.contracts.items()}
        # The start-up checks, before any request: the chat rendering, the wide
        # labels, the two-way probe and the residual capture. The probe's
        # minimum separation is the release weights'; a tiny model's is its
        # random weights' (recorded, not checked).
        for server in self.servers.values():
            if not real:
                server.c.two_way_min_separation = 0.0
            server.check_backend()
        self.separation = self.servers[DEFAULT_MODE].two_way_separation
        self.engine.reads.clear()

    def decide(self, mode: str, body: dict) -> dict:
        """The shim's answer as its HTTP handler returns it: the yes/no floor
        applied last, the internal fields and the residuals left out."""
        shim, contract = self.shim, self.contracts[mode]
        out = self.servers[mode].decide(copy.deepcopy(body))
        out["effort_used"].pop("residual_features", None)
        if contract.noul_floor_stage == "after_calibrator":
            shim.commit_floor_last(out, contract.noul_floor)
        return shim.strip_internal(out)

    def at_limit(self, body: dict, limit: int) -> dict:
        """The questions' first-read token ids from a shim whose vLLM has a
        ``limit``-token context."""
        self.engine.context = limit
        reads = self.engine.reads
        try:
            server = self.shim.Shim(self.contracts[DEFAULT_MODE], vllm=self.engine, min_context=1)
            server.ready = True  # the start-up checks are the full context's
            server.max_model_len = limit
            reads.clear()
            try:
                server.decide(copy.deepcopy(body))
            except (self.shim.Unprocessable, self.shim.BadRequest) as error:
                return {"refused": str(error)}
            first = reads[: len(body["questions"])]
        finally:
            self.engine.context = MAX_MODEL_LEN
        return {
            qid: {"tokens": len(read["tokens"]), "ids_sha256": ids_digest(read["tokens"])}
            for qid, read in zip(body["questions"], first, strict=True)
        }

    def request(self, body: dict, limit: int | None) -> dict:
        shim = self.shim
        reads = self.engine.reads
        reads.clear()
        self.engine.limit, self.engine.first = limit, len(body["questions"])
        try:
            out = self.decide(DEFAULT_MODE, body)
        except (shim.Unprocessable, shim.BadRequest) as error:
            return {"refused": str(error)}
        except OverLimit:
            return None
        finally:
            self.engine.limit, self.engine.first = None, 0
        made = list(reads)
        questions = body["questions"]
        first, later = made[: len(questions)], made[len(questions) :]
        if limit is not None and max(len(r["tokens"]) for r in first) > limit:
            return None
        read_all = all(r["read"] for r in made)
        usage = out["usage"]
        result = {
            "input_tokens": usage["input_tokens"],
            "processed_input_tokens": usage["processed_input_tokens"],
            "effort_used": {k: v for k, v in out["effort_used"].items() if k != "calhead"},
        }
        calhead = out["effort_used"]["calhead"]
        trace = calhead.pop("trace", {})
        result["calhead"] = calhead
        # The record as the shim renders it whole and quotes it (its control
        # spellings); the template trims the user turn.
        state = shim.extract_images(copy.deepcopy(body))[0]
        full = shim.quote_untrusted(self.contracts[DEFAULT_MODE].render(state).strip())
        # Re-reads in question order: text ones (the user turn twice), then image ones.
        rereads = [r for r in later if shim.HEADER_READ_AGAIN in r["text"]]
        image_rereads = [r for r in later if r not in rereads]
        answers = out["answers"]
        text_ids = [q for q in questions if answers[q].get("reread") == 2]
        image_ids = [q for q in questions if answers[q].get("image_reread") == 2]
        assert len(text_ids) == len(rereads) and len(image_ids) == len(image_rereads)
        second = dict(zip(text_ids, rereads, strict=True)) | dict(
            zip(image_ids, image_rereads, strict=True)
        )
        entries = {}
        for qid, read in zip(questions, first, strict=True):
            entry = self.read_entry(read)
            if full not in read["text"]:
                entry["state_cut"] = True
            if read_all:
                if qid in second:
                    entry["reread"] = self.read_entry(second[qid])
                if qid in trace:
                    entry["head"] = {"x16": trace[qid]["x16"], "z": trace[qid]["z"]}
                entry["answer"] = answers[qid]
            entries[qid] = entry
        if read_all and self.has_idk(body):
            reads.clear()
            idk = self.decide(IDK_MODE, body)
            result["idk"] = idk["effort_used"].get("idk")
            for qid, answer in idk["answers"].items():
                if answer != answers[qid]:
                    entries[qid]["answer_idk"] = answer
        result["questions"] = entries
        if not read_all:
            result["not_read"] = True
        return result

    def read_entry(self, read: dict) -> dict:
        ids = read["tokens"]
        entry = {"tokens": len(ids), "ids_sha256": ids_digest(ids), "options": read["options"]}
        if read["mode"] != "bidirectional":
            entry["mode"] = read["mode"]
        if "image_grids" in read:
            entry["image_grids"] = read["image_grids"]
        if read["max_pixels"]:
            entry["max_pixels"] = read["max_pixels"]
        if not self.real and read["read"]:
            entry["ids"] = ids
            entry["residual"] = base64.b64encode(read["residual"].tobytes()).decode("ascii")
        if read["read"]:
            entry["read"] = True
        return entry

    def has_idk(self, body: dict) -> bool:
        shim = self.shim
        contract = self.contracts[IDK_MODE]
        for question in body["questions"].values():
            if question.get("type", "choice") == "choice":
                names, descs = contract.options(question)
                if shim.idk_option([str(n) for n in names], descs, contract.idk_labels):
                    return True
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", type=Path, help="release folder (default: fetch)")
    parser.add_argument("--model", type=Path, help="run the real model in this release folder")
    parser.add_argument("--device", default="mps", help="device for --model (default: mps)")
    parser.add_argument(
        "--max-tokens", type=int, default=16384, help="with --model: longest first read"
    )
    parser.add_argument("--only", help="comma-separated request ids")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "reference-v2.0-bf16.json" if args.model else "reference-v2.0.json"
    args.out = args.out or PARITY / "h2o" / name
    import torch
    import transformers

    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(PARITY))
    from parity_images import open_image

    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request
    from tiny_models import H2O_TINY_RESIDUAL_LAYERS, write_h2o

    torch.set_grad_enabled(False)
    if args.model and args.device == "mps":
        torch.mps.set_per_process_memory_fraction(MEMORY_FRACTION)
    release = (args.release or fetch_release()).resolve()
    config = json.loads((release / "serve_config.json").read_text())
    if config.get("prompt", {}).get("contract") != "cygnet" or "wide_labels" not in config:
        raise SystemExit(f"{release} does not look like {TAG} (no Cygnet contract)")
    if args.model and (
        (args.model / "serve_config.json").read_bytes()
        != (release / "serve_config.json").read_bytes()
    ):
        raise SystemExit(f"{args.model} is not the release at {TAG} (serve_config.json)")
    existing = json.loads(args.out.read_text()) if args.out.exists() else {}
    if existing and existing.get("meta", {}).get("revision") != REVISION:
        print(f"{args.out} is from another revision: written anew", flush=True)
        existing = {}
    results = dict(existing.get("results", {}))
    limits = dict(existing.get("limits", {}))
    cases = parity_set()
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    with tempfile.TemporaryDirectory() as folder:
        if args.model:
            reference = Reference(
                release, release, args.model.resolve(), real=True, device=args.device
            )
            limit = args.max_tokens
        else:
            tiny = write_h2o(Path(folder) / "tiny-h2o", seed=SEED, files_from=release)
            code = shim_folder(release, tiny, Path(folder) / "code")
            reference = Reference(code, release, tiny, layers=H2O_TINY_RESIDUAL_LAYERS)
            limit = None
        contract = reference.contracts[DEFAULT_MODE]
        meta = {
            "repo_id": REPO_ID,
            "tag": TAG,
            "revision": REVISION,
            **({"model": "release", "max_tokens": limit} if args.model else {"seed": SEED}),
            "mode": DEFAULT_MODE,
            "idk_mode": IDK_MODE,
            "temperature": contract.temperature_by_type,
            "image_temperature": contract.image_temperature,
            "noul_floor": contract.noul_floor,
            "noul_floor_stage": contract.noul_floor_stage,
            "max_state_tokens": contract.max_state_tokens,
            "max_pixels": contract.max_pixels,
            "reread": {
                "below": contract.reread_below,
                "combine": contract.reread_combine,
                "max_tokens": contract.reread_max_tokens,
            },
            "image_reread": {
                "below": contract.image_reread_below,
                "budget": contract.image_reread_budget,
            },
            "idk_below": reference.contracts[IDK_MODE].idk_below,
            "calhead": contract.calhead.meta | {"residual_layers": reference.engine.layers},
            "two_way_separation": reference.separation,
            "max_model_len": MAX_MODEL_LEN,
            **({} if args.model else {"tiny_tokens": TINY_TOKENS}),
            "device": reference.engine.device,
            "dtype": str(reference.engine.network.dtype),
            "logits": "float32",
            "tokenizer": "tokenizer/tokenizer.json",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)

        def save() -> None:
            # Through a temporary file, so a run stopped mid-write keeps the last one.
            data = {"meta": meta, "results": results, **({"limits": limits} if limits else {})}
            partial = args.out.with_name(args.out.name + ".partial")
            partial.write_text(dump(data) + "\n")
            partial.replace(args.out)

        for case in cases:
            start = time.perf_counter()
            body = {"state": case["state"], "questions": case["questions"]}
            try:
                parse_request(body)
            except DecisionError as error:
                if not args.model:
                    results[case["id"]] = {"refused": str(error)}
                continue
            if case.get("images"):
                body["images"] = [data_uri(open_image(spec)) for spec in case["images"]]
            result = reference.request(body, limit)
            if result is None:
                print(f"{case['id']}: over --max-tokens, not read", flush=True)
                continue
            results[case["id"]] = result
            if args.model:
                save()
            print(f"{case['id']}: {time.perf_counter() - start:.1f} s", flush=True)
        if not args.model:
            for cap in LIMITS:
                at = limits.setdefault(str(cap), {})
                for case in cases:
                    result = results.get(case["id"], {})
                    if case.get("images") or "refused" in result:
                        continue
                    longest = max(e["tokens"] for e in result["questions"].values())
                    if longest > cap:
                        body = {"state": case["state"], "questions": case["questions"]}
                        at[case["id"]] = reference.at_limit(body, cap)
                print(f"limit {cap}: {len(at)} requests", flush=True)
        save()
    print(f"wrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
