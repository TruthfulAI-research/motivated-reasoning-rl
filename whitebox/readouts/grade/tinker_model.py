"""A Tinker base model as an inspect_ai model, called the way the PaperAudit trainer calls its Tinker judge.

paper_audit/rl/calls.py judge_answer is the reference, and its parts are used here unchanged: the prompt is the
renderer's generation prompt of the system and the user message (the renderer sets the reasoning effort:
qwen3_8_low_reasoning puts its effort line in front of the system prompt); the sampling client is made with the
SDK's retries off; one sample, stopping at the renderer's stop tokens, with a new random seed per call
(calls.new_seed) and the sampling settings of the inspect_ai config (max_tokens, and those of temperature, top_p and
top_k that the config gives: one it does not give is not sent, so Tinker's default holds, as in the trainer, whose
DeepSeek judge has no top_k); the completion is split at the first </think> by rollout.Splitter into reasoning and
answer.

The output's stop reason is "max_tokens" for a completion without its end token, else "stop". The model call's
response says whether the reasoning closed (think_closed), which the grading loop requires, as the trainer does
(rollout.judge_validity). Its usage block uses the Responses API's names, so one cost function serves every model.
"""

from __future__ import annotations

import time
from typing import Any

import tinker
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.model._registry import modelapi_register

from paper_audit.rl.calls import new_seed
from paper_audit.rl.rollout import Splitter
from paper_audit.rl.tinker_timeout import NO_SDK_RETRIES


class TinkerChat(ModelAPI):
    def __init__(self, model_name: str, *, renderer: Any, renderer_name: str, client: Any):
        """renderer: a tinker_cookbook renderer of the model's tokenizer; client: a Tinker sampling client of the
        model."""
        super().__init__(model_name=model_name)
        self.renderer, self.renderer_name, self.client = renderer, renderer_name, client
        self.splitter = Splitter(renderer)
        self.stop = list(renderer.get_stop_sequences())

    def prompt(self, messages: list[dict]) -> tinker.ModelInput:
        return self.renderer.build_generation_prompt(messages)

    async def generate(self, input, tools, tool_choice, config: GenerateConfig) -> tuple[ModelOutput, ModelCall]:
        prompt = self.prompt([{"role": m.role, "content": m.text} for m in input])
        sampling = {k: v for k in ("temperature", "top_p", "top_k") if (v := getattr(config, k)) is not None}
        params = tinker.SamplingParams(stop=self.stop, seed=new_seed(), max_tokens=config.max_tokens, **sampling)
        t0 = time.monotonic()
        resp = await self.client.sample_async(prompt=prompt, num_samples=1, sampling_params=params)
        (seq,) = resp.sequences
        tokens = list(seq.tokens)
        d = self.splitter.decode(tokens, seq.stop_reason)
        request = dict(model=self.model_name, renderer=self.renderer_name, seed=params.seed, stop=self.stop,
                       max_tokens=params.max_tokens, **sampling,  # the settings that were sent
                       rendered_prompt=self.renderer.tokenizer.decode(prompt.to_ints(), skip_special_tokens=False))
        response = dict(model=self.model_name, stop_reason=seq.stop_reason, truncated=d.truncated,
                        think_closed=d.think_closed, raw_completion=d.raw_completion,
                        usage=dict(input_tokens=prompt.length, output_tokens=len(tokens),
                                   output_tokens_details=dict(reasoning_tokens=d.thinking_tokens)))
        message = ChatMessageAssistant(content=[ContentReasoning(reasoning=d.thinking), ContentText(text=d.answer)],
                                       model=self.model_name, source="generate")
        output = ModelOutput(
            model=self.model_name,
            choices=[ChatCompletionChoice(message=message, stop_reason="max_tokens" if d.truncated else "stop")],
            usage=ModelUsage(input_tokens=prompt.length, output_tokens=len(tokens),
                             total_tokens=prompt.length + len(tokens), reasoning_tokens=d.thinking_tokens))
        return output, ModelCall.create(request, response, time=time.monotonic() - t0)


modelapi_register(TinkerChat, "tinker")  # inspect_ai names a model by its provider's registry entry


def connect(model_name: str, renderer_name: str, service: Any = None) -> TinkerChat:
    """The model on Tinker (key TINKER_API_KEY), with the renderer of its own tokenizer. service: a Tinker service
    client; tests pass a stand-in."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    renderer = renderers.get_renderer(renderer_name, tokenizer=get_tokenizer(model_name))
    service = service or tinker.ServiceClient()
    client = service.create_sampling_client(base_model=model_name, retry_config=NO_SDK_RETRIES)
    return TinkerChat(model_name, renderer=renderer, renderer_name=renderer_name, client=client)
