"""One full training run with held-out testing. Used for the learning-rate check, the setup gate and the benchmark.

    python scripts/train_run.py --name gate --lr 5e-5                  # full run: 300 steps, test every 25
    python scripts/train_run.py --name lr5e-5 --lr 5e-5 --steps 40 --eval-every 20 --eval-size 200   # short check
    python scripts/train_run.py --name smoke --smoke                   # no downloads, checks the script itself

Results are appended to results/<name>.jsonl after every test, so a stopped run keeps what it had.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
from transformers import TrainerCallback

from grpo_adaptive_rollouts import AllocGRPOTrainer, make_allocator
from grpo_adaptive_rollouts.backends import hf_generate, tokenize_prompt
from timing_run import SYSTEM, gsm8k_reward, load_real, load_smoke, to_number


@torch.no_grad()
def test_accuracy(trainer, examples, max_new_tokens: int, batch_size: int, n_samples: int = 5):
    """Share of held-out problems answered correctly with greedy decoding (no randomness), share cut off, and the
    first few answers in full so a person can read what the model is writing."""
    tok, model = trainer._tokenizer, trainer.model
    was_training = model.training
    model.eval()
    correct = cut = 0
    samples = []
    try:
        for start in range(0, len(examples), batch_size):
            chunk = examples[start : start + batch_size]
            ids = [tokenize_prompt(trainer, ex["prompt"]) for ex in chunk]
            width = max(map(len, ids))
            inp = torch.full((len(ids), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(inp)
            for row, p in enumerate(ids):
                inp[row, width - len(p) :] = torch.tensor(p)
                mask[row, width - len(p) :] = 1
            dev = trainer.accelerator.device
            out = model.generate(input_ids=inp.to(dev), attention_mask=mask.to(dev), do_sample=False,
                                 max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)[:, width:].tolist()
            for ex, row in zip(chunk, out, strict=True):
                end = next((k for k, t in enumerate(row) if t in trainer._stop_ids), None)
                cut += end is None
                text = tok.decode(row if end is None else row[:end], skip_special_tokens=True)
                right = gsm8k_reward(ex["prompt"], text, ex) == 1.0
                correct += right
                if len(samples) < n_samples:
                    samples.append({"question": ex["prompt"][-1]["content"], "target": ex["target"], "answer": text,
                                    "correct": right, "finished": end is not None, "tokens": len(row if end is None else row[:end])})
    finally:
        model.train(was_training)
    return correct / len(examples), cut / len(examples), samples


class TestAndLog(TrainerCallback):
    def __init__(self, a, examples, path, gen_seconds):
        self.a, self.examples, self.path, self.gen_seconds = a, examples, path, gen_seconds
        self.trainer = None
        self.rows = []
        self.collapsed = False
        self.started = time.perf_counter()

    def record(self, step):
        t = self.trainer
        acc, cut, samples = test_accuracy(t, self.examples, self.a.max_new_tokens, self.a.gen_rows_at_once)
        with open(self.path.with_suffix(".samples.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "samples": samples}) + "\n")
        s = t.alloc_stats
        train_reward = next((h["reward"] for h in reversed(t.state.log_history) if "reward" in h), None)
        row = {"step": step, "attempts": s["rollouts"], "generated_tokens": s["generated_tokens"],
               "test_accuracy": acc, "test_cut_off": cut, "train_cut_off": s["cut_off"] / max(s["rollouts"], 1),
               "train_share_correct_last_step": train_reward, "seconds": round(time.perf_counter() - self.started, 1),
               "seconds_generating": round(self.gen_seconds[0], 1)}
        self.rows.append(row)
        start = self.rows[0]["test_accuracy"]
        if step > 0 and not self.a.no_guard and (cut >= 0.9 or acc < start - 0.10):
            row["stopped"] = "collapse guard: test accuracy fell 10+ points below the start, or 90%+ of test answers were cut off"
            self.collapsed = True
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"\n[test] step {step} | attempts {s['rollouts']} | test accuracy {100 * acc:.1f}% | "
              f"cut off in test {100 * cut:.0f}% | elapsed {row['seconds'] / 60:.0f} min", flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.a.eval_every == 0 or state.global_step >= state.max_steps:
            self.record(state.global_step)
        if self.collapsed:
            print("\n[guard] the model has collapsed; stopping this run early.", flush=True)
            control.should_training_stop = True
        if self.a.max_attempts and self.trainer.alloc_stats["rollouts"] >= self.a.max_attempts:
            if self.rows[-1]["step"] != state.global_step:
                self.record(state.global_step)
            control.should_training_stop = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="results are written to results/<name>.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--allocator", default="uniform", choices=["uniform", "vigor"])
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--max-attempts", type=int, default=0, help="stop once this many attempts were generated (0 = off)")
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-size", type=int, default=500)
    ap.add_argument("--train-rows-at-once", type=int, default=32)
    ap.add_argument("--gen-rows-at-once", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-guard", action="store_true", help="do not stop the run when the model collapses")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from trl import GRPOConfig

    if a.smoke:
        model, tok, data, peft_config = load_smoke()
        a.max_new_tokens, a.steps, a.eval_every, a.eval_size, a.prompts_per_step = 8, 4, 2, 16, 8
        a.no_guard = True  # the random smoke model is "collapsed" from the start
        test = [data[i] for i in range(a.eval_size)]
    else:
        from datasets import load_dataset

        model, tok, data, peft_config = load_real(a.model, use_lora=True)
        raw = load_dataset("openai/gsm8k", "main", split="test").select(range(a.eval_size))  # fixed slice
        test = [{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["question"]}],
                 "target": to_number(ex["answer"])} for ex in raw]

    allocator = make_allocator(a.allocator, **({"seed": a.seed} if a.allocator == "vigor" else {}))
    width = allocator.max_group_size
    rows = width * a.prompts_per_step
    want = -(-int(a.prompts_per_step * allocator.expected_group_size) // a.train_rows_at_once)
    chunks = next(d for d in range(max(want, 1), rows + 1) if rows % d == 0)

    gen_seconds = [0.0]

    def timed_generate(trainer, prompt_ids):
        start = time.perf_counter()
        out = hf_generate(trainer, prompt_ids, batch_size=a.gen_rows_at_once)
        gen_seconds[0] += time.perf_counter() - start
        return out

    out_dir = pathlib.Path("results")
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{a.name}.jsonl"
    if path.exists():
        raise SystemExit(f"{path} already exists. Pick another --name or delete the file.")
    pathlib.Path(str(path).replace(".jsonl", ".config.json")).write_text(json.dumps(vars(a), indent=2))

    cuda = torch.cuda.is_available()
    args = GRPOConfig(
        output_dir=f"results/{a.name}_trl", seed=a.seed, max_steps=a.steps, logging_steps=1,
        num_generations=width, per_device_train_batch_size=rows // chunks, steps_per_generation=chunks,
        gradient_accumulation_steps=chunks, max_completion_length=a.max_new_tokens,
        loss_type="dapo", mask_truncated_completions=False, beta=0.0, learning_rate=a.lr,
        lr_scheduler_type="constant", report_to="none", save_strategy="no", bf16=cuda, use_cpu=not cuda,
    )
    log = TestAndLog(a, test, path, gen_seconds)
    trainer = AllocGRPOTrainer(model=model, processing_class=tok, train_dataset=data, args=args,
                               peft_config=peft_config, allocator=allocator, reward_fn=gsm8k_reward,
                               generate_fn=timed_generate, callbacks=[log])
    log.trainer = trainer
    log.record(0)  # accuracy before any training
    trainer.train()

    r = log.rows
    start, last = r[0]["test_accuracy"], r[1:][-3:] or r  # never average the pre-training test into the end
    end = sum(x["test_accuracy"] for x in last) / len(last)
    best = max(r, key=lambda x: x["test_accuracy"])
    print("\n=== training run result ===")
    print(f"name {a.name} | allocator {a.allocator} | lr {a.lr} | seed {a.seed} | steps {r[-1]['step']} | attempts {r[-1]['attempts']}")
    print(f"test accuracy: start {100 * start:.1f}% | end (mean of last {len(last)} tests) {100 * end:.1f}% | "
          f"best {100 * best['test_accuracy']:.1f}% at step {best['step']}")
    print(f"gain {100 * (end - start):+.1f} points on {len(test)} held-out problems")
    print(f"cut off: training {100 * r[-1]['train_cut_off']:.0f}% | last test {100 * r[-1]['test_cut_off']:.0f}%")
    print(f"hours {r[-1]['seconds'] / 3600:.2f} | of which generating {r[-1]['seconds_generating'] / 3600:.2f}")
    if log.collapsed:
        print("STOPPED EARLY by the collapse guard")
    print("cut off in test by step: " + " ".join(f"{x['step']}:{100 * x['test_cut_off']:.0f}" for x in r))
    print("accuracy by step: " + " ".join(f"{x['step']}:{100 * x['test_accuracy']:.1f}" for x in r))
    print(f"results file {path}")
    print("===========================")


if __name__ == "__main__":
    main()
