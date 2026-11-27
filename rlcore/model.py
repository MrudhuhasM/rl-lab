"""Load and configure the LLM policy used to generate RL rollouts."""

import torch
from dataclasses import dataclass
from huggingface_hub import snapshot_download
from transformers import (AutoModelForCausalLM, 
                          AutoTokenizer, 
                          PreTrainedModel, 
                          PreTrainedTokenizerBase,
                          GenerationConfig)


@dataclass(frozen=True)
class PolicyConfig:
    checkpoint: str = "Qwen/Qwen3-0.6B-Base"
    revision: str = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
    dtype: torch.dtype = torch.float32
    device: str = "cpu"
    attn_implementation: str = "eager"


BASE = PolicyConfig()

CHAT = PolicyConfig(
    checkpoint="Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca"
)


def encode_base(tokenizer: PreTrainedTokenizerBase, prompt: str) -> list[int]:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    return prompt_ids

def encode_chat(tokenizer: PreTrainedTokenizerBase, user_message: str) -> list[int]:
    messages = []

    messages.append(
        {
            "role":"user",
            "content":user_message
        }
    )

    result = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        enable_thinking=False
    )
    return result


def stop_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    generation_config: GenerationConfig,
) -> tuple[int, ...]:
    eos_ids = set()

    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    gen_eos = generation_config.eos_token_id

    if isinstance(gen_eos, int):
        eos_ids.add(gen_eos)
    elif gen_eos is not None:
        eos_ids.update(gen_eos)

    return tuple(sorted(eos_ids))

def load_policy(config: PolicyConfig):
    snapshot_path = snapshot_download(repo_id = config.checkpoint,revision = config.revision)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_path, 
        dtype=config.dtype, 
        attn_implementation=config.attn_implementation).to(config.device)
    
    tokenizer = AutoTokenizer.from_pretrained(snapshot_path)
    return model.eval(), tokenizer, snapshot_path

@torch.inference_mode()
def greedy_decode(model: PreTrainedModel, prompt_ids: list[int], max_new_tokens: int, stop_ids: tuple[int, ...]):
    sequence = prompt_ids.copy()
    completion = []
    for _ in range(max_new_tokens):
        input_ids = torch.tensor([sequence],dtype=torch.long, device=model.device)
        logits = model(input_ids, use_cache=False).logits
        next_token = logits[:, -1, :].argmax(dim=-1).item()
        sequence.append(next_token)
        completion.append(next_token)
        if next_token in stop_ids:
            break

    return completion