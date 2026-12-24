import sys
from functools import lru_cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 가중치는 받지 않고 토크나이저만 내려받는다.
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.8-27B",
    "google/gemma-4-12B-it",  # SentencePiece 계열 (byte fallback)
    "openai/gpt-oss-20b",
]


@lru_cache(maxsize=None)
def load(model):
    from transformers import AutoTokenizer

    from blocker_torch import ForeignMask

    tokenizer = AutoTokenizer.from_pretrained(model)
    return tokenizer, ForeignMask(tokenizer)


@pytest.fixture(params=MODELS, ids=lambda m: m.split("/")[1])
def tok_mask(request):
    return load(request.param)


@pytest.fixture
def qwen():
    return load(MODELS[0])


@pytest.fixture
def gemma():
    return load("google/gemma-4-12B-it")
