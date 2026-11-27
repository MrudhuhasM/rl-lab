"""Tests for policy loading, prompt encoding, stopping, and greedy rollouts."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import GenerationConfig

from rlcore.model import BASE, CHAT, encode_base, encode_chat, greedy_decode, load_policy, stop_token_ids


PROMPT = [1, 42, 13, 7]


def hf_greedy(model, prompt, max_new_tokens, stop_ids=()):
    # Start with a private copy, then remove generation processors and constraints.
    # Model-specific sampling settings have no effect with do_sample=False.
    config = deepcopy(model.generation_config)
    defaults = GenerationConfig()
    for name in ("min_length", "min_new_tokens", "repetition_penalty", "encoder_repetition_penalty",
                 "no_repeat_ngram_size", "bad_words_ids", "force_words_ids", "constraints",
                 "forced_bos_token_id", "forced_eos_token_id", "suppress_tokens",
                 "begin_suppress_tokens", "sequence_bias", "exponential_decay_length_penalty",
                 "guidance_scale", "token_healing", "stop_strings", "max_time"):
        if hasattr(config, name):
            setattr(config, name, getattr(defaults, name, None))
    config.do_sample = False
    config.num_beams = 1
    config.num_return_sequences = 1
    config.eos_token_id = list(stop_ids) if stop_ids else None
    config.pad_token_id = 0
    input_ids = torch.tensor([prompt], dtype=torch.long, device=model.device)
    with torch.inference_mode():
        output = model.generate(input_ids, generation_config=config, max_new_tokens=max_new_tokens)
    return output[0, len(prompt):].tolist()


def test_greedy_deterministic(tiny_qwen3):
    assert greedy_decode(tiny_qwen3, PROMPT, 16, ()) == greedy_decode(tiny_qwen3, PROMPT, 16, ())


def test_greedy_generates_requested_length(tiny_qwen3):
    assert len(greedy_decode(tiny_qwen3, PROMPT, 16, ())) == 16


def test_greedy_includes_stop_token(tiny_qwen3):
    first = greedy_decode(tiny_qwen3, PROMPT, 1, ())[0]
    assert greedy_decode(tiny_qwen3, PROMPT, 16, (first,)) == [first]


def test_greedy_matches_huggingface(tiny_qwen3):
    original = deepcopy(tiny_qwen3.generation_config)
    assert greedy_decode(tiny_qwen3, PROMPT, 16, ()) == hf_greedy(tiny_qwen3, PROMPT, 16)
    assert tiny_qwen3.generation_config.to_dict() == original.to_dict()


def test_greedy_preserves_prompt(make_tiny_qwen3):
    prompt = PROMPT.copy()
    greedy_decode(make_tiny_qwen3(), prompt, 16, ())
    assert prompt == PROMPT


def test_greedy_zero_tokens(tiny_qwen3):
    assert greedy_decode(tiny_qwen3, PROMPT, 0, ()) == []


@pytest.mark.parametrize("tokenizer_eos,config_eos,expected", [
    (10, 10, (10,)), (10, [20, 10, 30], (10, 20, 30)),
    (None, [20, 10], (10, 20)), (10, None, (10,)),
    (None, None, ()), (0, None, (0,)),
])
def test_stop_token_ids(tokenizer_eos, config_eos, expected):
    tokenizer = SimpleNamespace(eos_token_id=tokenizer_eos)
    config = GenerationConfig(eos_token_id=config_eos)
    assert stop_token_ids(tokenizer, config) == expected


@pytest.fixture
def real_policy(request):
    config = replace(request.param, device="cuda" if torch.cuda.is_available() else "cpu")
    # Use the current PyTorch backend interface, and restore it even on failure.
    backend = torch.backends.cuda.matmul
    if config.device == "cuda":
        previous = backend.fp32_precision
        backend.fp32_precision = "ieee"
        assert backend.fp32_precision == "ieee"
    try:
        model, tokenizer, path = load_policy(config)
        yield model, tokenizer, path, config
    finally:
        if config.device == "cuda":
            backend.fp32_precision = previous
            assert backend.fp32_precision == previous


def assert_parity_with_diagnostics(model, prompt, actual, expected):
    if actual == expected:
        return
    step = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
    if step < min(len(actual), len(expected)):
        prefix = torch.tensor([prompt + actual[:step]], device=model.device)
        with torch.inference_mode():
            logits = model(prefix, use_cache=False).logits[0, -1].float()
        top = logits.topk(2)
        gap = (top.values[0] - top.values[1]).item()
        pytest.fail(f"first divergence at step {step + 1}: greedy={actual[step]}, HF={expected[step]}; "
                    f"top-two uncached logit gap={gap:.9g}; HF uses KV caching by default, "
                    f"so caching could contribute; {'possible numerical near-tie' if gap < 1e-4 else 'not a near-tie under 1e-4'}")
    pytest.fail(f"generation lengths differ at step {step + 1}: greedy={len(actual)}, HF={len(expected)}")


@pytest.mark.slow
@pytest.mark.parametrize("real_policy", [BASE], indirect=True)
def test_real_base_policy(real_policy):
    model, tokenizer, path, config = real_policy
    count = sum(p.numel() for p in model.parameters())
    dtypes = {str(p.dtype) for p in model.parameters()}
    stops = stop_token_ids(tokenizer, model.generation_config)
    prompt_text = "What is 2+3?"
    ids = encode_base(tokenizer, prompt_text)
    decoded = tokenizer.decode(ids)
    print(f"BASE: parameters={count}, dtypes={dtypes}, snapshot={path}, training={model.training}, stop_ids={stops}, prompt_ids={ids}, decoded={decoded!r}")
    assert count == 596_049_920
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert Path(path).name == config.revision
    assert not model.training
    assert stops == (151643,)
    assert all(token < 151643 for token in ids)
    assert decoded == prompt_text

    prompt = encode_base(tokenizer, "The capital of France is")
    first = greedy_decode(model, prompt, 32, stops)
    second = greedy_decode(model, prompt, 32, stops)
    hf = hf_greedy(model, prompt, 32, stops)
    first_eight = tokenizer.decode(first[:8])
    print(f"BASE generation: prompt_ids={prompt}, greedy={first}, hf={hf}, first_eight={first_eight!r}")
    assert first == second
    assert_parity_with_diagnostics(model, prompt, first, hf)
    assert "Paris" in first_eight


@pytest.mark.slow
@pytest.mark.parametrize("real_policy", [CHAT], indirect=True)
def test_real_chat_policy(real_policy):
    model, tokenizer, path, config = real_policy
    stops = stop_token_ids(tokenizer, model.generation_config)
    ids = encode_chat(tokenizer, "What is 2+3?")
    decoded = tokenizer.decode(ids)
    print(f"CHAT: snapshot={path}, training={model.training}, stop_ids={stops}, prompt_ids={ids}, decoded={decoded!r}")
    assert Path(path).name == config.revision
    assert not model.training
    assert stops == (151643, 151645)
    assert ids[0] == 151644
    assert decoded == "<|im_start|>user\nWhat is 2+3?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", repr(decoded)
