"""The tests make no network call: a real tokenizer (the DeepSeek tests) comes from the local Hugging Face cache."""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
