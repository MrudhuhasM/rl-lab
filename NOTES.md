# NOTES

One entry per section, in my own words: what I built, why it exists in the RL loop, what
surprised me or was hard, and open questions. A "Next:" line under an entry marks where I paused.
Each chapter gets a half-page recap at the top of its notes when its gate passes.

## Chapter 0 — The Workbench: before anything learns

### Section 1 — Repo scaffold and test harness

*(Boilerplate section; Claude wrote the code and drafted this entry around my first line.)*

- **What I built**: This is a project scaffold, chapter 0 is all about getting things started, that
  is setting up everything that is required. Concretely: `rlcore/` for shared code, `tests/` with
  pytest, a tiny random-init Qwen3 fixture, `gpu` and `slow` markers (`--require-gpu`,
  `--runslow`), GitHub Actions CI running the CPU tests, and pinned dependencies (exact torch
  and transformers, everything else in `uv.lock`).
- **Why it exists in the RL loop**: it sits under the whole loop. Every later "is this right?"
  becomes a test here: logprobs matching the sampler, batched generation matching per-prompt
  generation, later my losses matching a reference library. The tiny Qwen3 has the same
  architecture as Qwen3-0.6B but random weights, so it tests the code path, not the model,
  in about a second on CPU, and CI can run without downloading real checkpoints.
- **What surprised me or was hard**: my venv had CPU-only torch, because PyPI ships only CPU
  wheels for Windows, so the GPU was invisible. Fixed by taking the CUDA 13.2 build from
  PyTorch's index on Windows only. Also, setup-uv has no moving tags from v8, so CI pins a commit.
- **Open questions**: none.


## Chapter 0, Section 2 — Load the policy

### What I built

Implemented `rlcore/model.py`, which provides the foundational policy-loading and generation utilities for the RL training loop.

- `PolicyConfig`: An immutable configuration that defines the checkpoint, revision, dtype, device and attention implementation.
- `BASE` and `CHAT`: Revision-pinned presets for Qwen3-0.6B-Base and Qwen3-0.6B.
- `load_policy`: Downloads the pinned snapshot, loads the model and tokenizer, and places the model in evaluation mode.
- `encode_base`: Encodes plain text without automatically inserting special tokens.
- `encode_chat`: Applies the Qwen3 chat template with thinking mode disabled.
- `stop_token_ids`: Collects and deduplicates EOS token IDs from the tokenizer and generation configuration.
- `greedy_decode`: Implements autoregressive greedy generation without KV caching.

### Why it exists in the RL loop

An autoregressive LLM parameterizes a policy, πθ(a | s), where the state is the prompt and previously generated tokens, and the action is the next token.

The policy produces logits over the vocabulary, which define a probability distribution over possible actions. During RL training, we will update the model parameters to increase the probability of desirable trajectories according to their rewards.

Prompt encoding establishes the initial state of an episode. Stop tokens establish a termination condition. The emitted stop token is retained in the completion because it is also an action taken by the policy.

The greedy decoder provides a simple correctness reference against which future batched generation implementations can be tested. Performance is deliberately not a priority here.

### What I learned

- **Policy:** An LLM parameterizes a stochastic policy. Greedy decoding is an action-selection strategy that chooses the highest-probability action instead of sampling from the distribution.
- **Base vs post-trained models:** Both can serve as RL policies, but their initial learned behavior differs. The base model primarily continues text, while the post-trained model is optimized for instruction following and assistant-like behavior.
- **Chat templates:** Structured conversations are serialized into token sequences. Changing the chat template changes the initial state supplied to the policy.
- **Thinking mode:** Qwen3's `enable_thinking=False` inserts an empty, closed thinking block into the prompt. It changes the conditioning context, not the model architecture or weights.
- **Revision pinning:** Loading checkpoints using exact commit hashes ensures that experiments start from consistent weights, tokenizers and configurations.
- **Numerical precision:** FP32, eager attention and disabling TF32 for CUDA matmuls help establish a reliable numerical reference.
- **Evaluation vs inference mode:** `model.eval()` changes module behavior, while `torch.inference_mode()` disables autograd recording and additional bookkeeping.

### What surprised me

The base model continued the prompt `"The capital of France is"` with:

```text
Paris. The capital of Germany is Berlin
```

This demonstrated the difference between text continuation and instruction following. The model produced the correct answer but continued generating related statements rather than treating the prompt as a question requiring a concise response.

I also observed that explicitly downloading a snapshot is not necessary for revision pinning because `from_pretrained()` already accepts a revision. However, exposing the snapshot path makes the loaded revision directly verifiable.

### Test results

Tests were implemented by a coding agent so that I could focus on the core implementation and conceptual understanding.

| Check | Result |
|---|---|
| Section 2 fast tests | 12 passed |
| Real-model slow tests | 2 passed |
| Complete fast test suite | 17 passed |
| Failed tests | 0 |
| Base model parameter count | 596,049,920 |
| Base model dtype | FP32 |
| Base stop IDs | `(151643,)` |
| Chat stop IDs | `(151643, 151645)` |
| Revision pinning | Both matched |
| Chat template rendering | Exact match |
| Greedy decoding vs HF generate | 32/32 tokens matched |

### Open questions and limitations

- The supplied test output does not establish whether the real-model checks ran on CUDA or whether TF32 was disabled.
- Greedy decoding currently recomputes the entire sequence at every step. This is intentional for the reference implementation.
- The Hugging Face generation parity test must use equivalent stopping conditions and generation settings.
- The generation configuration deprecation warning should be addressed in the test implementation.

### Key takeaway

This section establishes a reproducible starting policy and a simple, verified generation mechanism. Later sections will build batched rollouts and per-token log-probability computation on top of this foundation.