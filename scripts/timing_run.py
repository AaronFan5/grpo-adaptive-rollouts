"""Timing run: a few GRPO steps on a real model, to measure speed and memory before paying for anything.

    python scripts/timing_run.py                      # plain GRPO, 6 steps, Qwen2.5-0.5B on GSM8K, LoRA
    python scripts/timing_run.py --allocator vigor    # same with VIGOR
    python scripts/timing_run.py --smoke              # no downloads: tiny random model, checks the script itself

The summary is the block printed between the === lines.
"""

from __future__ import annotations

import argparse
import re
import time

import torch

from grpo_adaptive_rollouts import AllocGRPOTrainer, make_allocator
from grpo_adaptive_rollouts.backends import hf_generate

SYSTEM = (
    "Solve the problem. Show only brief working, a few short lines, with no restating of the question. "
    "Finish with a line of the form '#### <number>'."
)
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def to_number(text: str) -> float | None:
    tail = text.split("####")[-1] if "####" in text else text
    found = NUMBER.findall(tail)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm8k_reward(prompt, completion, example) -> float:
    got = to_number(completion)
    return float(got is not None and abs(got - example["target"]) < 1e-6)


def load_real(model_id: str, use_lora: bool):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    data = load_dataset("openai/gsm8k", "main", split="train")
    data = data.map(
        lambda ex: {
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["question"]}],
            "target": to_number(ex["answer"]),
        },
        remove_columns=data.column_names,
    )
    peft_config = None
    if use_lora:
        from peft import LoraConfig

        peft_config = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    return model, tok, data, peft_config


def load_smoke():
    """Tiny random model and made-up sums; exercises the same code path, including chat prompts."""
    from datasets import Dataset
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    chars = list("0123456789+=?#. ") + [chr(c) for c in range(97, 123)] + [chr(c) for c in range(65, 91)] + list("'<>:,-")
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{c: i + 3 for i, c in enumerate(chars)}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=256, n_embd=32, n_layer=2, n_head=2,
                                       bos_token_id=1, eos_token_id=1, pad_token_id=0))
    rows = [(a, b) for a in range(10, 30) for b in range(3, 7)]
    data = Dataset.from_dict({
        "prompt": [[{"role": "system", "content": "Add."}, {"role": "user", "content": f"{a}+{b}=?"}] for a, b in rows],
        "target": [float(a + b) for a, b in rows],
    })
    return model, tok, data, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--allocator", default="uniform", choices=["uniform", "vigor"])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--train-rows-at-once", type=int, default=32, help="lower this if the GPU runs out of memory")
    ap.add_argument("--gen-rows-at-once", type=int, default=256, help="lower this if generation runs out of memory")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from trl import GRPOConfig

    if a.smoke:
        model, tok, data, peft_config = load_smoke()
        a.max_new_tokens, a.steps = 8, min(a.steps, 3)
    else:
        model, tok, data, peft_config = load_real(a.model, not a.no_lora)

    allocator = make_allocator(a.allocator, **({"seed": a.seed} if a.allocator == "vigor" else {}))
    width = allocator.max_group_size
    rows = width * a.prompts_per_step
    # Pad rows are dropped before the update, so size the update chunks by the REAL rows expected per step.
    # TRL needs the chunk count to divide the padded row count, so take the smallest divisor that is big enough.
    want = -(-int(a.prompts_per_step * allocator.expected_group_size) // a.train_rows_at_once)
    chunks = next(d for d in range(max(want, 1), rows + 1) if rows % d == 0)
    chunk = rows // chunks  # nominal only: what TRL is told; real chunks hold about train_rows_at_once rows

    gen_seconds = [0.0]

    def timed_generate(trainer, prompt_ids):
        start = time.perf_counter()
        out = hf_generate(trainer, prompt_ids, batch_size=a.gen_rows_at_once)
        gen_seconds[0] += time.perf_counter() - start
        return out

    cuda = torch.cuda.is_available()
    args = GRPOConfig(
        output_dir="timing_out", seed=a.seed, max_steps=a.steps, logging_steps=1,  # one optimizer step = one generation = `chunks` accumulated chunks
        num_generations=width, per_device_train_batch_size=chunk, steps_per_generation=chunks,
        gradient_accumulation_steps=chunks, max_completion_length=a.max_new_tokens,
        loss_type="dapo", mask_truncated_completions=False, beta=0.0, learning_rate=1e-5,
        report_to="none", save_strategy="no", bf16=cuda, use_cpu=not cuda,
    )
    trainer = AllocGRPOTrainer(model=model, processing_class=tok, train_dataset=data, args=args,
                               peft_config=peft_config, allocator=allocator, reward_fn=gsm8k_reward,
                               generate_fn=timed_generate)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    total = time.perf_counter() - start

    s = trainer.alloc_stats
    rewards = [h["reward"] for h in trainer.state.log_history if "reward" in h]
    print("\n=== timing run result ===")
    print(f"model {a.model if not a.smoke else 'smoke-test tiny model'} | allocator {a.allocator} | lora {peft_config is not None}")
    print(f"gpu {torch.cuda.get_device_name(0) if cuda else 'none (CPU)'}")
    print(f"steps {a.steps} | prompts/step {a.prompts_per_step} | group width {width} | update chunks/step {chunks} "
          f"of about {s['update_rows'] / a.steps / chunks:.0f} rows | max new tokens {a.max_new_tokens}")
    print(f"real attempts {s['rollouts']} ({s['rollouts'] / a.steps:.1f}/step) | generated tokens {s['generated_tokens']} "
          f"({s['generated_tokens'] / max(s['rollouts'], 1):.0f}/attempt)")
    print(f"cut off before finishing {s['cut_off']} of {s['rollouts']} attempts ({100 * s['cut_off'] / max(s['rollouts'], 1):.0f}%) | "
          f"rows used in updates {s['update_rows']}")
    print(f"seconds total {total:.1f} | generating {gen_seconds[0]:.1f} | everything else {total - gen_seconds[0]:.1f}")
    print(f"seconds/step {total / a.steps:.2f} | generated tokens/second {s['generated_tokens'] / max(gen_seconds[0], 1e-9):.0f}")
    if cuda:
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB of "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GB")
    if rewards:
        print(f"share of attempts correct: first step {rewards[0]:.3f} | last step {rewards[-1]:.3f}")
    print("=========================")


if __name__ == "__main__":
    main()
