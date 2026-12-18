"""Shared fixtures: the real tokenizers and the policy's renderers (from the local Hugging Face cache, no network):
Qwen3.8 (tok_ren), DeepSeek V4.1 Flash (ds_tok_ren) and GLM-5.3-Flash (glm_tok_ren)."""

import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144"  # the Tinker id of DeepSeek V4.1 Flash
DEEPSEEK_RENDERER = "deepseekv4_1_low_reasoning"
GLM = "zai-org/GLM-5.3-Flash:peft:262144"  # the Tinker id of GLM-5.3-Flash
GLM_RENDERER = "glm5_3_high_reasoning"


@pytest.fixture(scope="session")
def tok_ren():
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tok = get_tokenizer("Qwen/Qwen3.8-27B")
    return tok, renderers.get_renderer("qwen3_8_low_reasoning", tokenizer=tok)


@pytest.fixture(scope="session")
def ds_tok_ren():
    """DeepSeek V4.1 Flash's tokenizer and its low-reasoning renderer. The tests that need them are skipped when the
    tokenizer's files are not in the local Hugging Face cache."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    try:
        tok = get_tokenizer(DEEPSEEK)
    except OSError as e:
        pytest.skip(f"the tokenizer of {DEEPSEEK} is not in the local Hugging Face cache ({type(e).__name__}); "
                    "download deepseek-ai/DeepSeek-V4.1-Flash-1017 (tokenizer files) to run the DeepSeek tests")
    return tok, renderers.get_renderer(DEEPSEEK_RENDERER, tokenizer=tok)


@pytest.fixture(scope="session")
def glm_tok_ren():
    """GLM-5.3-Flash's tokenizer and its high-reasoning renderer. The tests that need them are skipped when the
    tokenizer's files are not in the local Hugging Face cache."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    try:
        tok = get_tokenizer(GLM)
    except OSError as e:
        pytest.skip(f"the tokenizer of {GLM} is not in the local Hugging Face cache ({type(e).__name__}); "
                    "download zai-org/GLM-5.3-Flash (tokenizer files) to run the GLM tests")
    return tok, renderers.get_renderer(GLM_RENDERER, tokenizer=tok)
