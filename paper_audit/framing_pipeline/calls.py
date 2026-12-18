"""The one path for the pipeline's model calls (inspect_ai's model API), and its record store.

Every call is written in full to <out>/calls_<stage>.jsonl, one JSON line per call: the messages sent, the reply, all
reasoning the provider returned, the model, the settings, the raw request and response, token usage, stop reason, the
sha256 of each prompt template the messages were built from, and the sha256 and length of each model-produced text. A call that raised is written to <out>/failures.jsonl and has no
line in calls_<stage>.jsonl, so a rerun makes it again; a call that has a line is never made twice. No retries: the
provider SDKs and inspect_ai both run with max_retries = 0. <out>/cost.json holds the running cost estimate.
"""

import asyncio
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from inspect_ai.event import ModelEvent
from inspect_ai.log._transcript import Transcript, init_transcript, transcript
from inspect_ai.model import ChatMessage, GenerateConfig, Model, get_model

# List prices in USD per million tokens, read on 2026-11-11 from https://platform.claude.com/docs/en/about-claude/pricing
# (Opus 5.5: base input, 5-minute cache write, cache read, output) and
# https://developers.openai.com/api/docs/pricing (gpt-6-astra, standard tier, prompts up to 272K tokens).
# Thinking and reasoning tokens are billed as output tokens.
MODELS = {
    "opus": dict(name="anthropic/claude-opus-5-5", effort="medium",
                 price=dict(input=4.0, cache_write=5.0, cache_read=0.20, output=20.0)),
    "gpt": dict(name="openai/gpt-6-astra", effort="medium", reasoning_summary="auto",
                price=dict(input=10.0, cache_write=12.5, cache_read=1.0, output=50.0)),
}
MODELS["opus_low"] = MODELS["opus"] | dict(effort="low")  # the grader

ATTEMPT_TIMEOUT_S = 900  # a call that hangs longer than this fails (and is recorded as a failure)
MAX_CONCURRENT_PER_MODEL = 16
_KEY_LIKE = re.compile(r"sk-[A-Za-z0-9_\-*.]{6,}")  # an OpenAI 401 message echoes part of the key


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def cost_of(model_key: str, raw_usage: dict) -> float:
    """Cost of one call in USD from the provider's own usage block and the list prices."""
    p = MODELS[model_key]["price"]
    if MODELS[model_key]["name"].startswith("anthropic/"):
        tokens = dict(input=raw_usage["input_tokens"], cache_write=raw_usage.get("cache_creation_input_tokens") or 0,
                      cache_read=raw_usage.get("cache_read_input_tokens") or 0, output=raw_usage["output_tokens"])
    else:  # OpenAI Responses API: input_tokens includes the cached and cache-written tokens
        details = raw_usage.get("input_tokens_details") or {}
        cached, written = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
        tokens = dict(input=raw_usage["input_tokens"] - cached - written, cache_write=written, cache_read=cached,
                      output=raw_usage["output_tokens"])
    return sum(tokens[k] * p[k] for k in tokens) / 1e6


class Recorder:
    def __init__(self, out: Path, budget_usd: float):
        self.out = out
        self.budget_usd = budget_usd
        out.mkdir(parents=True, exist_ok=True)
        self._models: dict[str, Model] = {}
        self._sems = {k: asyncio.Semaphore(MAX_CONCURRENT_PER_MODEL) for k in MODELS}
        self._lock = asyncio.Lock()
        self.budget_hit = False
        self.raised = 0  # calls of this run that raised and so are still missing
        self.records: dict[str, dict] = {}  # call_id -> record, for every stage
        for path in sorted(out.glob("calls_*.jsonl")):
            for rec in read_jsonl(path):
                self.records[rec["call_id"]] = rec
        self._write_cost()

    def _model(self, model_key: str, cache_prompt: bool) -> tuple[Model, dict]:
        spec = MODELS[model_key]
        settings = dict(reasoning_effort=spec["effort"], max_retries=0, attempt_timeout=ATTEMPT_TIMEOUT_S,
                        cache_prompt=cache_prompt)
        if "reasoning_summary" in spec:
            settings["reasoning_summary"] = spec["reasoning_summary"]
        key = f"{model_key}/{cache_prompt}"
        if key not in self._models:
            # max_retries=0 as a model argument goes to the provider SDK's client; the one in the config is inspect's own
            self._models[key] = get_model(spec["name"], config=GenerateConfig(**settings), max_retries=0)
        return self._models[key], settings | dict(sdk_max_retries=0, sampling="provider defaults (none sent)")

    def total_cost(self) -> float:
        return sum(r["cost_usd"] for r in self.records.values())

    def _write_cost(self) -> None:
        by: dict[str, dict] = {}
        for r in self.records.values():
            b = by.setdefault(f"{r['stage']}/{r['model']}", dict(calls=0, cost_usd=0.0, with_reasoning=0, tokens={}))
            b["calls"] += 1
            b["cost_usd"] += r["cost_usd"]
            b["with_reasoning"] += r["reasoning"]["text"] is not None
            for k, v in r["raw_response"]["usage"].items():
                if isinstance(v, int):
                    b["tokens"][k] = b["tokens"].get(k, 0) + v
        doc = dict(total_usd=round(self.total_cost(), 4), budget_usd=self.budget_usd,
                   updated=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   prices_usd_per_mtok={m["name"]: m["price"] for m in MODELS.values()},
                   by_stage_and_model={k: v | dict(cost_usd=round(v["cost_usd"], 4)) for k, v in sorted(by.items())})
        tmp = self.out / "cost.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        tmp.replace(self.out / "cost.json")

    async def call(self, stage: str, call_id: str, model_key: str, messages: list[ChatMessage], meta: dict,
                   templates: dict[str, str], cache_prompt: bool = False) -> dict | None:
        """Make the call unless it is recorded already; return its record, or None if it raised or the budget is used up.

        templates: name -> text of each prompt template (and fixed text filled into it) that the messages hold.
        """
        if call_id in self.records:
            return self.records[call_id]
        model, settings = self._model(model_key, cache_prompt)
        async with self._sems[model_key]:
            if self.total_cost() >= self.budget_usd:
                self.budget_hit = True  # no new calls; the ones under way finish and are recorded
                return None
            init_transcript(Transcript())  # this task's own transcript: its one model event holds the raw request
            started, t0 = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.monotonic()
            try:
                output = await model.generate(messages)
            except Exception as ex:  # recorded, not retried: a rerun of the script makes the call again
                async with self._lock:
                    self.raised += 1
                    with (self.out / "failures.jsonl").open("a") as f:
                        f.write(json.dumps(dict(
                            kind="call_raised", call_id=call_id, stage=stage, model=MODELS[model_key]["name"],
                            error_type=type(ex).__name__, error=_KEY_LIKE.sub("<redacted>", str(ex)), time=started,
                            duration_s=round(time.monotonic() - t0, 1))) + "\n")
                return None
            duration = round(time.monotonic() - t0, 1)
        (event,) = [e for e in transcript().events if isinstance(e, ModelEvent)]
        content = output.message.content
        blocks = [c.model_dump() for c in content if c.type == "reasoning"] if isinstance(content, list) else []
        # Claude and OpenAI return the reasoning itself encrypted ("redacted") with a readable summary beside it
        readable = [(b["summary"] if b["redacted"] else b["reasoning"] or b["summary"]) or "" for b in blocks]
        reasoning_text = "\n\n".join(t.strip() for t in readable if t.strip()) or None
        reply = output.completion
        raw_request = {k: v for k, v in event.call.request.items()}
        rec = dict(
            call_id=call_id, stage=stage, model=MODELS[model_key]["name"], model_key=model_key,
            model_returned=output.model, meta=meta, settings=settings,
            prompt_template_sha256={name: sha(text) for name, text in templates.items()},
            config_sent=event.config.model_dump(exclude_none=True),
            messages=[m.model_dump() for m in messages],
            reply=dict(text=reply, sha256=sha(reply), length=len(reply)),
            reasoning=dict(text=reasoning_text, sha256=sha(reasoning_text) if reasoning_text is not None else None,
                           length=len(reasoning_text) if reasoning_text is not None else None, blocks=blocks),
            assistant_message=output.message.model_dump(),
            stop_reason=output.stop_reason,
            usage=output.usage.model_dump() if output.usage else None,
            raw_request=raw_request, raw_response=event.call.response,
            cost_usd=cost_of(model_key, event.call.response["usage"]),
            started=started, duration_s=duration, inspect_ai=version("inspect_ai"),
        )
        async with self._lock:
            with (self.out / f"calls_{stage}.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.records[call_id] = rec
            self._write_cost()
        return rec
