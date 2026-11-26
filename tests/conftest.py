"""Shared pytest fixtures and marker handling: a tiny random-init Qwen3 so model tests run on CPU in seconds."""

from collections.abc import Callable

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

# Same architecture family as Qwen3-0.6B (GQA with fewer KV heads than query heads,
# QK-norm, tied input/output embeddings), shrunk to a few hundred thousand parameters.
TINY_QWEN3_CONFIG = dict(
    vocab_size=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=256,
    tie_word_embeddings=True,
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--runslow", action="store_true", default=False, help="run tests marked slow")
    parser.addoption(
        "--require-gpu",
        action="store_true",
        default=False,
        help="fail, instead of skip, tests marked gpu when no CUDA device is available",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    has_cuda = torch.cuda.is_available()
    skip_slow = pytest.mark.skip(reason="slow: pass --runslow to run")
    skip_gpu = pytest.mark.skip(reason="gpu: no CUDA device available")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)
        if "gpu" in item.keywords and not has_cuda and not config.getoption("--require-gpu"):
            item.add_marker(skip_gpu)


def build_tiny_qwen3(seed: int = 0, dtype: torch.dtype = torch.float32) -> Qwen3ForCausalLM:
    """Random-init tiny Qwen3 in eval mode; the same seed always gives identical weights."""
    config = Qwen3Config(**TINY_QWEN3_CONFIG)
    # Eager attention: the plainest reference path, used by later exact-match checks.
    config._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config)
    return model.to(dtype).eval()


@pytest.fixture
def make_tiny_qwen3() -> Callable[..., Qwen3ForCausalLM]:
    """Factory fixture: call make_tiny_qwen3(seed=..., dtype=...) to build fresh models."""
    return build_tiny_qwen3


@pytest.fixture
def tiny_qwen3() -> Qwen3ForCausalLM:
    """A fresh tiny Qwen3 (seed 0, fp32, CPU) for each test."""
    return build_tiny_qwen3()
