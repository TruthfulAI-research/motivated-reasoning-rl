"""Stand-ins for the tests of readouts/grade: an API server and a Tinker model, neither of which leaves the process.

FakeApi is a fake HTTP server behind the real inspect_ai providers and the real openai client (after
paper_audit/rl/fakes.py FakeJudgeApi): client() is an HTTP client whose requests it answers itself, OpenAI's
Responses API (/responses) and OpenRouter's chat completions (/chat/completions) each in its own format.
reply_fn(system, user) gives the reply: (answer, reasoning or None), an HTTP error status, or an exception to
raise. Every request body is kept in requests (no headers: one of them holds the key). Token counts are word
counts.

fake_tinker() is a tinker_model.TinkerChat on a small tokenizer, a renderer that puts an effort line in front of
the system prompt (as qwen3_8_low_reasoning does) and a sampler whose completions come from
reply_fn(prompt text, sampling params): (completion text, stop reason) or an exception. The sampler keeps its calls.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

from readouts.grade.tinker_model import TinkerChat
from readouts.tests.items_fakes import FakeTok

EFFORT_LINE = "Reasoning effort is set to low.\n\n"
PROVIDER = "FakeHost"


def words(text: str | None) -> int:
    return len((text or "").split())


class FakeApi:
    def __init__(self, reply_fn):
        self.reply_fn, self.requests = reply_fn, []

    def client(self):
        import httpx2  # the openai package's HTTP library
        import openai
        return openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(self._handle))

    @staticmethod
    def texts(body: dict) -> tuple[str | None, str]:
        """(system text, user text) of a request body of either API; None when it has no system message."""
        if "input" in body:  # the Responses API: the system message has the role "developer"
            by_role = {m["role"]: "".join(c["text"] for c in m["content"]) for m in body["input"]}
            return by_role.get("developer"), by_role["user"]
        by_role = {m["role"]: m["content"] for m in body["messages"]}
        return by_role.get("system"), by_role["user"]

    async def _handle(self, request):
        import httpx2
        body = json.loads(request.content)
        self.requests.append(dict(url=str(request.url), body=body))
        system, user = self.texts(body)
        r = self.reply_fn(system, user)
        await asyncio.sleep(0)
        if isinstance(r, BaseException):
            raise r
        if isinstance(r, int):
            return httpx2.Response(r, json=dict(error=dict(message="injected API failure", type="server_error",
                                                           code=None)))
        answer, reasoning = r
        n_in, n_out, n_think = words(system) + words(user), words(answer), words(reasoning)
        if "input" in body:
            output = [dict(type="reasoning", id="rs_fake", summary=[dict(type="summary_text", text=reasoning)])] \
                if reasoning else []
            output.append(dict(type="message", id="msg_fake", role="assistant", status="completed",
                               content=[dict(type="output_text", text=answer, annotations=[])]))
            return httpx2.Response(200, json=dict(
                id="resp_fake", object="response", created_at=1, model=body["model"] + "-2026-10-01",
                status="completed", output=output, parallel_tool_calls=True, tool_choice="auto", tools=[],
                usage=dict(input_tokens=n_in, input_tokens_details=dict(cached_tokens=0, cache_write_tokens=0),
                           output_tokens=n_out + n_think, output_tokens_details=dict(reasoning_tokens=n_think),
                           total_tokens=n_in + n_out + n_think)))
        return httpx2.Response(200, json=dict(
            id="gen-fake", object="chat.completion", created=1, model=body["model"], provider=PROVIDER,
            choices=[dict(index=0, finish_reason="stop", native_finish_reason="stop",
                          message=dict(role="assistant", content=answer, reasoning=reasoning, refusal=None))],
            usage=dict(prompt_tokens=n_in, completion_tokens=n_out + n_think, total_tokens=n_in + n_out + n_think,
                       cost=round((n_in * 0.038 + (n_out + n_think) * 0.5) / 1e6, 12),
                       completion_tokens_details=dict(reasoning_tokens=n_think),
                       prompt_tokens_details=dict(cached_tokens=0))))


class FakeRenderer:
    def __init__(self):
        self.tokenizer = FakeTok()

    def text(self, messages: list[dict]) -> str:
        turns = "".join(f"<|im_start|>{m['role']}\n{EFFORT_LINE if m['role'] == 'system' else ''}{m['content']}"
                        "<|im_end|>\n" for m in messages)
        return turns + "<|im_start|>assistant\n<think>\n"

    def build_generation_prompt(self, messages: list[dict]):
        ids = self.tokenizer.encode(self.text(messages))
        return NS(to_ints=lambda: ids, length=len(ids))

    def get_stop_sequences(self) -> list[int]:
        return self.tokenizer.encode("<|im_end|>")


class FakeSampler:
    """end: the token ids that end a completion that stops (default: the fake tokenizer's <|im_end|>)."""

    def __init__(self, tok, reply_fn, end: list[int] | None = None):
        self.tok, self.reply_fn, self.calls = tok, reply_fn, []
        self.end = tok.encode("<|im_end|>") if end is None else end

    async def sample_async(self, prompt, num_samples, sampling_params):
        assert num_samples == 1
        text = self.tok.decode(prompt.to_ints(), skip_special_tokens=False)
        self.calls.append(dict(text=text, params=sampling_params))
        r = self.reply_fn(text, sampling_params)
        await asyncio.sleep(0)
        if isinstance(r, BaseException):
            raise r
        completion, stop = r
        tokens = self.tok.encode(completion) + (self.end if stop == "stop" else [])
        return NS(sequences=[NS(tokens=tokens, logprobs=None, stop_reason=stop)])


def fake_tinker(reply_fn, model: str = "Qwen/Qwen3.8-27B") -> TinkerChat:
    renderer = FakeRenderer()
    return TinkerChat(model, renderer=renderer, renderer_name="fake_low_reasoning",
                      client=FakeSampler(renderer.tokenizer, reply_fn))
