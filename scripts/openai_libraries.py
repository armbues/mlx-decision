"""Drive a running mlx-decision server with the usual OpenAI-API libraries.

usage:
  python scripts/openai_libraries.py --base-url http://127.0.0.1:8765/v1
      [--api-key KEY] [--model NAME] [--only instructor,pydantic-ai,langchain]
      [--json FILE]

Each library asks for the same pydantic class (a ``Literal``, an ``Enum``, a
``bool``, a bounded ``int`` and a nested class) in each of its structured
output modes: Instructor (tools, strict tools, json_schema, Responses tools,
and json / markdown json), pydantic-ai (tool, native and prompted output, on
Chat Completions and the Responses API), LangChain (``with_structured_output``
by function calling, json_schema and json mode, on Chat Completions and the
Responses API). A mode passes when it returns an instance of the class; a
mode that sends no schema (json mode, prompted output) is expected to be
refused with a 400 naming where the schema goes, and passes when it is.

None of the libraries is a dependency of mlx-decision: install them in a
throwaway environment (``pip install instructor "pydantic-ai-slim[openai]"
langchain-openai``) and run this script there; it does not import
mlx-decision. The answers come from whatever model the server serves (a
tiny test model is enough to check the wiring).
"""

import argparse
import enum
import json
import sys
import time
import traceback
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

TICKET = (
    "Hi, I've been trying to connect my Stripe account for 3 days and the "
    "integration keeps failing. I'm losing sales. Please help ASAP."
)
SYSTEM = "You triage support tickets."


class Frustration(enum.Enum):
    calm = "calm"
    frustrated = "frustrated"
    angry = "angry"


class Customer(BaseModel):
    """Who wrote the ticket."""

    plan: Literal["free", "pro", "enterprise"] = Field(description="The customer's likely plan")


class Triage(BaseModel):
    """Triage a support ticket."""

    department: Literal["billing", "technical", "sales"] = Field(
        description="Which team should handle this"
    )
    frustration: Frustration = Field(description="How frustrated the customer appears")
    is_urgent: bool = Field(description="The message conveys urgency or time-sensitivity")
    priority: int = Field(ge=1, le=5, description="Priority from 1 (low) to 5 (urgent)")
    customer: Customer


MESSAGES = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TICKET}]


# -- the modes ------------------------------------------------------------------
#
# Each returns what the library gives for the class; ``expect_refusal`` marks
# the modes that send no schema.


def instructor_modes(base_url: str, api_key: str, model: str):
    import instructor
    from openai import OpenAI

    def run(mode) -> Callable[[], object]:
        def call():
            client = instructor.from_openai(OpenAI(base_url=base_url, api_key=api_key), mode=mode)
            return client.chat.completions.create(
                model=model, messages=MESSAGES, response_model=Triage, max_retries=0
            )

        return call

    Mode = instructor.Mode
    yield "tools", run(Mode.TOOLS), False
    yield "tools (strict)", run(Mode.TOOLS_STRICT), False
    yield "json_schema", run(Mode.JSON_SCHEMA), False
    yield "responses tools", run(Mode.RESPONSES_TOOLS), False
    yield "json (json_object)", run(Mode.JSON), True
    yield "markdown json", run(Mode.MD_JSON), True


def pydantic_ai_modes(base_url: str, api_key: str, model: str):
    from pydantic_ai import Agent, NativeOutput, PromptedOutput, ToolOutput
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = OpenAIProvider(base_url=base_url, api_key=api_key)

    def run(model_class, output) -> Callable[[], object]:
        def call():
            agent = Agent(model_class(model, provider=provider), output_type=output, retries=0)
            return agent.run_sync(TICKET, instructions=SYSTEM).output

        return call

    for api, model_class in (("chat", OpenAIChatModel), ("responses", OpenAIResponsesModel)):
        yield f"tool output ({api})", run(model_class, ToolOutput(Triage)), False
        yield f"native output ({api})", run(model_class, NativeOutput(Triage)), False
        yield f"prompted output ({api})", run(model_class, PromptedOutput(Triage)), True


def langchain_modes(base_url: str, api_key: str, model: str):
    from langchain_openai import ChatOpenAI

    def run(method: str, responses: bool) -> Callable[[], object]:
        def call():
            chat = ChatOpenAI(
                model=model, base_url=base_url, api_key=api_key, use_responses_api=responses
            )
            return chat.with_structured_output(Triage, method=method).invoke(MESSAGES)

        return call

    for api, responses in (("chat", False), ("responses", True)):
        yield f"function_calling ({api})", run("function_calling", responses), False
        yield f"json_schema ({api})", run("json_schema", responses), False
        yield f"json_mode ({api})", run("json_mode", responses), True


LIBRARIES = {
    "instructor": instructor_modes,
    "pydantic-ai": pydantic_ai_modes,
    "langchain": langchain_modes,
}


# -- running them ---------------------------------------------------------------


def refusal_of(error: BaseException) -> dict | None:
    """The server's error body, if ``error`` (or what it wraps) is a 400."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        body = getattr(error, "body", None)
        if getattr(error, "status_code", None) == 400:
            if isinstance(body, dict):
                return body.get("error", body)
            return {"message": str(error)}
        error = error.__cause__ or error.__context__
    return None


def check(name: str, call: Callable[[], object], expect_refusal: bool) -> dict:
    started = time.perf_counter()
    try:
        value = call()
    except Exception as error:
        refusal = refusal_of(error)
        seconds = round(time.perf_counter() - started, 2)
        if expect_refusal and refusal is not None:
            return {"mode": name, "status": "refused as expected", "error": refusal, "s": seconds}
        return {
            "mode": name,
            "status": "FAILED",
            "error": refusal or f"{type(error).__name__}: {error}",
            "trace": traceback.format_exc(limit=3) if refusal is None else None,
            "s": seconds,
        }
    seconds = round(time.perf_counter() - started, 2)
    if expect_refusal:
        status = "answered (no schema was expected)" if isinstance(value, Triage) else "FAILED"
        return {"mode": name, "status": status, "value": repr(value), "s": seconds}
    if not isinstance(value, Triage):
        return {"mode": name, "status": "FAILED", "value": repr(value), "s": seconds}
    return {"mode": name, "status": "ok", "value": value.model_dump(mode="json"), "s": seconds}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", required=True, help="the server's /v1 address")
    parser.add_argument("--api-key", default="none", help="the server's API key, if it has one")
    parser.add_argument("--model", default="default", help="a model name (unknown: the default)")
    parser.add_argument("--only", help="comma-separated libraries: " + ", ".join(LIBRARIES))
    parser.add_argument("--json", help="write the results to this file")
    args = parser.parse_args()
    chosen = args.only.split(",") if args.only else list(LIBRARIES)

    results, failed = {}, 0
    for library in chosen:
        modes = LIBRARIES[library](args.base_url, args.api_key, args.model)
        results[library] = rows = [check(*mode) for mode in modes]
        for row in rows:
            failed += row["status"].startswith(("FAILED", "answered"))
            detail = row.get("value") if row["status"] == "ok" else row.get("error")
            print(f"{library:12} {row['mode']:26} {row['status']:20} {row['s']:6.2f}s  {detail}")
            if row.get("trace"):
                print(row["trace"], file=sys.stderr)
    if args.json:
        with open(args.json, "w") as out:
            json.dump(results, out, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
