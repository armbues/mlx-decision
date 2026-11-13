"""Compare servers of the OpenAI API's structured output on the coverage suite.

usage:
  python scripts/openai_comparison.py run --base-url URL --datasets DIR --out FILE
      [--label NAME] [--model NAME] [--samples N] [--benchmarks NAME,...]
      [--extra-body JSON] [--max-tokens N] [--schema-in-prompt]
  python scripts/openai_comparison.py report FILE [FILE ...] [--json]

``run`` sends every example of the coverage suite (or a fixed-seed sample of
each benchmark, as ``accuracy_benchmark.py --samples`` picks it) to a server
through the OpenAI SDK, one request at a time, as a client would: the
question's instructions as the system message, the state as the user
message, and a strict JSON schema of one property (a choice's options and a
score's levels as consts with their criteria as descriptions, a yes/no
question as the consts true and false) as ``response_format``. The same
requests go to mlx-decision's server and to an LLM server that constrains
its output to the schema (llama.cpp's ``llama-server``): the answer is the
value the response's JSON holds. ``--extra-body`` adds fields to every
request (for llama.cpp: ``{"chat_template_kwargs": {"enable_thinking":
false}}``), ``--max-tokens`` bounds what an LLM writes (default 64).
``--schema-in-prompt`` also writes the schema into the system message, as
the OpenAI API shows it to its models: an LLM server that only turns the
schema into a grammar (llama.cpp) otherwise never sees the options'
descriptions, which the schema alone holds.

Each example's time is measured from the request to the parsed answer. An
answer that is not the schema's JSON, or a value outside it, counts as wrong
and is recorded as invalid. From mlx-decision's server the ``decision``
field's probabilities are kept, so its ECE and log loss are reported too;
an LLM's answers have accuracy and macro-F1 only. FILE is written as the run
goes and resumed from: examples already answered are not sent again.

``report`` prints a Markdown table: per benchmark the accuracy and macro-F1
(in percent) of each run, then the time per request (median and mean) and
in total, and the invalid and refused answers.

Needs the ``openai`` package (mlx-decision's ``dev`` extra) and the
datasets ``accuracy_benchmark.py`` reads; peak memory is measured on the
server's side (for example ``/usr/bin/time -l`` around it).
"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import accuracy_benchmark as ab  # noqa: E402

from mlx_decision.metrics import metrics, record  # noqa: E402


def predicted_of(question: dict, value) -> str | None:
    """The option id a JSON value stands for, or None when it is none of them."""
    kind = question["type"]
    if kind == "choice":
        return value if isinstance(value, str) and value in question["criteria"] else None
    if kind == "score":
        levels = len(question["criteria"])
        ok = isinstance(value, int) and not isinstance(value, bool) and 0 <= value < levels
        return str(value) if ok else None
    return ("true" if value else "false") if isinstance(value, bool) else None


SCHEMA_PROMPT = "Answer with a JSON object that matches this JSON schema:\n"


def with_schema(body: dict) -> dict:
    """``body`` with its schema written into the system message (one added
    when there is none)."""
    schema = body["response_format"]["json_schema"]["schema"]
    note = SCHEMA_PROMPT + json.dumps(schema, ensure_ascii=False)
    messages = list(body["messages"])
    if messages and messages[0]["role"] == "system":
        messages[0] = {"role": "system", "content": f"{messages[0]['content']}\n\n{note}"}
    else:
        messages.insert(0, {"role": "system", "content": note})
    return {**body, "messages": messages}


def ask(
    client, example: dict, model: str, extra: dict, max_tokens: int, schema_in_prompt: bool
) -> dict:
    """One example sent; its record (gold, predicted, time; probabilities when
    the server gives ``decision``)."""
    import openai

    body = ab.openai_body(example)
    if schema_in_prompt:
        body = with_schema(body)
    ((question_id, question),) = example["questions"].items()
    started = time.perf_counter()
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=body["messages"],
            response_format=body["response_format"],
            temperature=0,
            max_tokens=max_tokens,
            extra_body=extra or None,
        )
    except openai.BadRequestError as error:
        refused = str(error)[:300]
        return {"id": example["id"], "gold": example["gold"], "predicted": None, "refused": refused}
    seconds = time.perf_counter() - started
    content = completion.choices[0].message.content or ""
    out = {"id": example["id"], "seconds": round(seconds, 4)}
    if completion.usage is not None:
        out["prompt_tokens"] = completion.usage.prompt_tokens
        out["completion_tokens"] = completion.usage.completion_tokens
    decision = (completion.model_extra or {}).get("decision")
    if decision is not None:
        return {**out, **record(decision["answers"][question_id], example["gold"])}
    try:
        value = json.loads(content)[question_id]
    except (ValueError, KeyError, TypeError):
        value = None
    predicted = predicted_of(question, value)
    result = {**out, "gold": example["gold"], "predicted": predicted}
    if predicted is None:
        result["invalid"] = content[:300]
    elif question["type"] == "score":
        result["score"] = int(predicted)
    return result


def run(args) -> None:
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600, max_retries=0)
    names = ab.benchmark_names(argparse.Namespace(suite="coverage", benchmarks=args.benchmarks))
    extra = json.loads(args.extra_body) if args.extra_body else {}
    key = {
        "label": args.label,
        "base_url": args.base_url,
        "samples": args.samples,
        "schema_in_prompt": args.schema_in_prompt,
    }
    if args.out.exists():
        results = json.loads(args.out.read_text())
        if {k: results.get(k) for k in key} != key:
            raise SystemExit(f"{args.out} holds another run; use another --out")
    else:
        served = [model.id for model in client.models.list()]
        results = {
            **key,
            "model": args.model,
            "served": served,
            "extra_body": extra,
            "date": datetime.now().isoformat(timespec="seconds"),
            "benchmarks": {},
        }
    for name, examples in ab.build(args.datasets, args.samples, "coverage", names).items():
        records = results["benchmarks"].setdefault(name, [])
        done = {r["id"] for r in records}
        todo = [e for e in examples if e["id"] not in done]
        started = time.perf_counter()
        for count, example in enumerate(todo, 1):
            records.append(
                ask(client, example, args.model, extra, args.max_tokens, args.schema_in_prompt)
            )
            if count % 50 == 0:
                ab.write(args.out, results)
        ab.write(args.out, results)
        seconds = time.perf_counter() - started
        print(
            f"{name:10s} {len(todo):5d} answered, {len(done):5d} resumed, {seconds:7.1f}s",
            file=sys.stderr,
            flush=True,
        )


def summary(run: dict) -> dict:
    benchmarks = {}
    times = []
    for name, records in run["benchmarks"].items():
        m = metrics(records)
        m["invalid"] = sum("invalid" in r for r in records)
        benchmarks[name] = m
        times.extend(r["seconds"] for r in records if "seconds" in r)
    return {
        "label": run["label"],
        "benchmarks": benchmarks,
        "requests": len(times),
        "median_s": statistics.median(times) if times else None,
        "mean_s": statistics.mean(times) if times else None,
        "total_s": sum(times),
    }


def report(args) -> None:
    runs = [summary(json.loads(Path(path).read_text())) for path in args.files]
    if args.json:
        print(json.dumps(runs, indent=2))
        return
    names = [n for n in ab.SUITES["coverage"] if any(n in r["benchmarks"] for r in runs)]
    lines = [
        "| Benchmark | " + " | ".join(f"{r['label']}: acc / macro-F1 (n)" for r in runs) + " |",
        "|---|" + "---|" * len(runs),
    ]
    for name in names:
        cells = []
        for r in runs:
            m = r["benchmarks"].get(name)
            if m is None:
                cells.append("-")
                continue
            notes = [str(m["n"])] + [f"{m[k]} {k}" for k in ("invalid", "refused") if m[k]]
            cells.append(
                f"{100 * m['accuracy']:.1f} / {100 * m['macro_f1']:.1f} ({', '.join(notes)})"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append(
        "| time per request (median / mean) | "
        + " | ".join(f"{r['median_s']:.3f} s / {r['mean_s']:.3f} s" for r in runs)
        + " |"
    )
    lines.append(
        "| total | "
        + " | ".join(f"{r['total_s'] / 60:.1f} min ({r['requests']})" for r in runs)
        + " |"
    )
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="send the suite to one server")
    run_parser.add_argument("--base-url", required=True, help="the server's /v1 address")
    run_parser.add_argument("--api-key", default="unused")
    run_parser.add_argument("--datasets", type=Path, required=True, help="folder of saved datasets")
    run_parser.add_argument("--out", type=Path, required=True, help="results file (JSON)")
    run_parser.add_argument("--label", required=True, help="the run's name in the report")
    run_parser.add_argument("--model", default="default", help="the request's model field")
    run_parser.add_argument("--samples", type=int, help="a fixed-seed sample of each benchmark")
    run_parser.add_argument("--benchmarks", help="comma-separated benchmarks (default: all)")
    run_parser.add_argument("--extra-body", help="JSON object added to every request")
    run_parser.add_argument("--max-tokens", type=int, default=64)
    run_parser.add_argument(
        "--schema-in-prompt", action="store_true", help="the schema in the system message too"
    )
    report_parser = commands.add_parser("report", help="Markdown table of result files")
    report_parser.add_argument("files", nargs="+")
    report_parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        {"run": run, "report": report}[args.command](args)
    except KeyboardInterrupt:
        raise SystemExit("interrupted; the results so far are saved, run again to resume") from None


if __name__ == "__main__":
    main()
