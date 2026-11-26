# rl-lab

Reinforcement learning for LLMs, built from first principles: the policy, rollouts, verifiers,
trainers, environments and systems code, chapter by chapter, building toward an RL-trained
coding agent that optimises GPU kernels. Training covers four kinds of task (math, code,
open-ended answers, tool-using agents), so no method is learned in only one setting.

## Layout

```
rlcore/        shared core every chapter reuses (policy, rollouts, logprobs; later trainer, envs, verifiers, evals)
chapters/chN/  experiments and the gate script for chapter N
tests/         pytest suite; a tiny random-init Qwen3 keeps most tests on CPU in seconds
NOTES.md       my notes, one entry per section, in my own words
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

On Windows this installs the CUDA 13.2 build of PyTorch from the PyTorch index (PyPI only has
CPU wheels for Windows); it needs an NVIDIA driver recent enough for CUDA 13.2.

## Tests

```
uv run pytest                 # CPU tests; gpu tests skip without CUDA, slow tests skip
uv run pytest --require-gpu   # fail instead of skip if the GPU is not usable
uv run pytest --runslow       # also run slow tests (real checkpoints)
```

CI runs the CPU tests on every push.

## Progress

| Chapter | Title | Status |
|---|---|---|
| 0 | The Workbench: before anything learns | in progress |

## Earlier work

[attention_inference](https://github.com/MrudhuhasM/attention_inference): attention, RoPE and a Qwen3
implementation with an inference setup, built before this repo. Not a dependency.
