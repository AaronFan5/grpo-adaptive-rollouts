# grpo-adaptive-rollouts

Adaptive rollout allocation for the GRPO trainer in Hugging Face TRL, with an independent test of one published
method (VIGOR) on a small model.

GRPO fine-tunes a language model by having it attempt each prompt several times and learning from which attempts
scored best. Plain GRPO gives every prompt the same number of attempts. Several 2026 papers propose giving more
attempts to the prompts where the model's answers disagree, and report reaching the same accuracy with far fewer
attempts. This repository contains:

1. A small package that lets TRL's `GRPOTrainer` give different prompts different numbers of attempts, without
   modifying TRL.
2. A benchmark of plain GRPO against VIGOR ([arXiv 2607.22002](https://arxiv.org/abs/2607.22002)) on
   Qwen2.5-0.5B-Instruct and GSM8K: 5 seeds each, with the scoring rules fixed before the runs.

## Result in one paragraph

On this setup, VIGOR reached the target accuracy with **1.14x fewer attempts** than plain GRPO (95% interval
0.94x to 1.38x, 5 seeds). While this is not a statistically reliable saving, since the interval includes 1.0, it is
still an encouraging result: VIGOR was ahead in 3 of 5 seeds, and its average accuracy was above plain GRPO's at 13
of the 14 test points during training, by up to 1.3 points, before both finished at 47.4%. Now, the gain is smaller
than the paper's (up to 2.3x), and I believe this is most likely due to the difference in regime, though I did not
test that here. VIGOR is designed for hard tasks where most attempts teach the model nothing, and the paper used
larger models with 160 or more prompts per step. My benchmark, on the other hand, used an easier task, a 0.5B model
with LoRA, and 32 prompts per step. The allocation rule itself follows the paper's Algorithm 1. The details, tables
and limitations are in [RESULTS.md](RESULTS.md), and the order in which I fixed the rules and saw the results is in
[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md).

## Install and test

```
pip install -e . pytest
pytest
```

29 tests, a few seconds, CPU only, no downloads. Tested with TRL 1.19.0 (pinned), on Python 3.13 and 3.14.

## Use

```python
from trl import GRPOConfig
from grpo_adaptive_rollouts import AllocGRPOTrainer, make_allocator

allocator = make_allocator("vigor")              # or make_allocator("uniform", n=8)
args = GRPOConfig(
    output_dir="out",
    num_generations=allocator.max_group_size,    # required: the widest group the allocator can produce
    loss_type="dapo",                            # required
    per_device_train_batch_size=allocator.max_group_size * 8,   # 8 prompts per step
)

def reward_fn(prompt, completion, example):      # example is the dataset row
    return float(completion.strip() == example["answer"])

trainer = AllocGRPOTrainer(model=model, processing_class=tokenizer, train_dataset=dataset,
                           args=args, allocator=allocator, reward_fn=reward_fn)
trainer.train()
print(trainer.alloc_stats)   # attempts and tokens really generated
```

| `make_allocator(...)` | What it does |
|---|---|
| `"uniform", n=8` | Plain GRPO. |
| `"vigor"` | 2 attempts per prompt, then 4 rounds in which the half of the prompts with the highest reward variance gets twice as many new attempts. Averages 8 per prompt, at most 30. |

A new rule is one small class: `begin(n_prompts)`, then `step(rewards_so_far)` returns how many more attempts each
prompt gets, or `None` when done. See `src/grpo_adaptive_rollouts/allocators.py`.

## How it works without editing TRL

TRL expects the same number of rows for every prompt. `AllocGRPOTrainer` sets that number to the allocator's
largest possible group and fills unused rows with dummy attempts, then makes the dummies inert:

- a dummy's reward is `None`, which TRL leaves out of the group mean and standard deviation, and gives zero advantage;
- before the update the dummies are removed from the loss mask and from the loss denominator, then dropped, so they
  cost no training compute.

`tests/test_padding_proof.py` checks that the gradient this produces equals a from-scratch computation that never
sees a dummy row (relative difference about 1e-7), with the batch split into 1, 2 or 4 chunks, and with cut-off
attempts either counted or ignored. It also shows that the two unsafe configurations really do change the gradient.

## Reproduce the benchmark

```
pip install -e . peft
SEEDS="0 1 2 3 4" bash scripts/bench.sh 3     # 10 runs, 3 at a time on one 24 GB GPU
python scripts/analyze.py results
```

The second command alone works on the result files shipped in `results/` and prints the table in RESULTS.md.
The ten runs took about 21.5 GPU-hours on two AWS g5.xlarge machines.

## Limitations

- Generation uses plain `transformers`; vLLM is not supported, so runs are slower than they could be.
- Single GPU only. Vision models and tool calling are not supported.
- Only `loss_type="dapo"` is allowed, because the other loss types would be diluted by the dummy rows.
- It relies on TRL's experimental `rollout_func` hook and on one private method, so the TRL version is pinned.
- Only one published method is implemented. The others named in RESULTS.md are not.

## License

MIT.
