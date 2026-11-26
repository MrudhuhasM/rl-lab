"""Tests for the test harness itself: the tiny-model fixture, the module-docstring convention, and the GPU."""

import importlib
import pkgutil

import pytest
import torch

import rlcore


def test_tiny_qwen3_forward_shape_dtype(tiny_qwen3):
    vocab = tiny_qwen3.config.vocab_size
    input_ids = torch.randint(0, vocab, (2, 8), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        logits = tiny_qwen3(input_ids=input_ids).logits
    assert logits.shape == (2, 8, vocab)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_tiny_qwen3_mirrors_qwen3_structure(tiny_qwen3):
    cfg = tiny_qwen3.config
    assert cfg.model_type == "qwen3"
    assert cfg.num_key_value_heads < cfg.num_attention_heads  # grouped-query attention
    assert tiny_qwen3.get_input_embeddings().weight is tiny_qwen3.get_output_embeddings().weight  # tied
    assert sum(p.numel() for p in tiny_qwen3.parameters()) < 1_000_000  # keeps CPU tests fast


def test_tiny_qwen3_same_seed_same_model(make_tiny_qwen3):
    a, b = make_tiny_qwen3(seed=0), make_tiny_qwen3(seed=0)
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(pa, pb), name
    c = make_tiny_qwen3(seed=1)
    assert not torch.equal(a.model.embed_tokens.weight, c.model.embed_tokens.weight)


def test_every_rlcore_module_states_its_role():
    """Repo convention: each rlcore module opens with a docstring stating its role in the RL loop."""
    modules = [rlcore] + [
        importlib.import_module(info.name)
        for info in pkgutil.walk_packages(rlcore.__path__, prefix="rlcore.")
    ]
    missing = [m.__name__ for m in modules if not (m.__doc__ and m.__doc__.strip())]
    assert not missing, f"modules without a role docstring: {missing}"


@pytest.mark.gpu
def test_cuda_build_and_device_work():
    assert torch.version.cuda is not None, "torch is a CPU-only build; run `uv sync` to get the CUDA build"
    assert torch.cuda.is_available(), "CUDA build installed but no usable GPU (check the NVIDIA driver)"
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(64, 64, generator=g), torch.randn(64, 64, generator=g)
    # TF32 off so the GPU matmul is true fp32 and comparable to the CPU result.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.testing.assert_close((a.cuda() @ b.cuda()).cpu(), a @ b, rtol=1e-5, atol=1e-5)
