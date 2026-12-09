# Benchmark: VIGOR against plain GRPO on a small model

Run 29 to 30 November 2026. Analysis by `scripts/analyze.py` on the files in `results/`.

## Headline: a small edge for VIGOR, though not yet a reliable one

I wanted to see whether VIGOR could reach the same accuracy as plain GRPO while using fewer attempts. To clarify, an
"attempt" is one answer the model writes to a training problem. Attempts are what cost GPU time, so needing fewer of
them is the entire point of the method.

Across 5 seeds, VIGOR reached the target accuracy with **1.14x fewer attempts** than plain GRPO (geometric mean, 95%
interval **0.94x to 1.38x**).

- VIGOR was ahead in 3 of the 5 seeds.
- Averaged over seeds, its accuracy was above plain GRPO's at 13 of the 14 test points during training, by up to
  1.3 points. Both methods finished at 47.4%.
- Unfortunately, the interval includes 1.0. Before running anything, I set a rule that its low end had to be above
  1.0, so by my own rule this does not count as a reliable saving.

Ultimately, the method ran cleanly inside TRL and pointed in the right direction, on a setup that is much smaller and
easier than the one it was designed for. Five seeds were simply not enough to separate an edge of this size from
chance.

## Setup

| | |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, LoRA rank 16 on all linear layers |
| Data | GSM8K train split; scored on all 1,319 problems of the test split, greedy decoding |
| Trainer | TRL 1.19.0 `GRPOTrainer` through this package, `loss_type="dapo"`, no KL term |
| Step | 32 prompts. Plain GRPO: 8 attempts each. VIGOR: 2 each, then 4 rounds (keep top 50% by reward variance, double) |
| Budget | 38,400 attempts per run for both methods (150 steps), tested every 2,560 attempts |
| Other | Learning rate 1e-5 constant, at most 256 new tokens, cut-off attempts counted in the update |
| Seeds | 0 to 4, the same for both methods |
| Hardware | Two AWS g5.xlarge (A10G 24 GB), 3 and 2 runs sharing a GPU, about 21.5 GPU-hours in total |

All ten runs finished: 16 tests each, 38,400 attempts, and no run was stopped by the collapse guard.

## Scoring

I fixed all of these rules before looking at any benchmark result.

- **Target accuracy** = starting accuracy + 90% of the gain plain GRPO makes on average by the end of its budget.
  Here: 30.5% + 0.9 x 16.2 = 45.0%.
- **Attempts to target**: each run's test results are smoothed with a centred 3-test average; the value is where the
  smoothed curve first crosses the target, by straight-line interpolation. Never reached = the full budget.
- **Saving** = plain GRPO's attempts to target divided by VIGOR's, for the same seed. Headline = geometric mean.
- **Interval** = percentile bootstrap over the 5 seeds, 10,000 draws.
- **Verdict**: "reproduces" needs 1.5x or more with the interval's low end above 1.0; "helps, less than claimed"
  needs the low end above 1.0; otherwise "not confirmed on this setup".

## Results

| Seed | GRPO final | GRPO attempts to target | VIGOR final | VIGOR attempts to target | Saving |
|---|---|---|---|---|---|
| 0 | 47.6% | 27,660 | 46.9% | 29,864 | 0.93x |
| 1 | 47.1% | 28,760 | 47.5% | 22,814 | 1.26x |
| 2 | 47.6% | 25,891 | 48.2% | 22,073 | 1.17x |
| 3 | 45.1% | 35,591 | 46.8% | 21,897 | 1.63x |
| 4 | 45.9% | 24,902 | 47.0% | 28,908 | 0.86x |

"Final" is the mean of a run's last three tests.

- Saving: **1.14x** (0.94x to 1.38x).
- Secondary measure, mean accuracy over all tests of a run: VIGOR **+0.6 points** (-0.0 to +1.1).

Mean test accuracy (%) over the 5 seeds, at 0, 2,560, ..., 38,400 attempts:

```
plain GRPO  30.5 34.0 35.6 39.0 40.6 40.7 41.5 42.6 43.2 43.3 44.8 44.8 45.3 45.8 46.7 47.4
VIGOR       30.5 34.5 36.1 38.9 41.1 41.3 41.8 43.1 44.5 44.3 45.1 45.5 46.4 47.0 47.4 47.4
```

## Reading the result

- **The direction favours VIGOR.** It led in most seeds and for most of training, so a real benefit of around 1.1x
  to 1.2x fits the data.
- **The size is uncertain.** No benefit at all also fits the data, as the per-seed savings run anywhere from 0.86x
  to 1.63x.
- **It is well short of the paper's best case** (up to 2.3x, on a harder task with a larger model). The top of my
  interval is below 1.5x, although an interval from 5 seeds is rough and tends to be too narrow.
- **Clock time is a separate question.** Both methods generated about the same number of tokens (6.8M against 6.7M
  per run), but VIGOR took longer per run here, because it generates in four rounds and each round has to wait for
  its longest answer. In an unshared timing run on my laptop GPU, 1,536 attempts took 541 s with VIGOR and 370 s
  with plain GRPO. The benchmark runs shared GPUs, so their clock times are not a clean comparison. The paper
  reports that this overhead disappears once batches are large enough to keep the generation engine busy.

## How this setup differs from the paper's

The implementation was checked against the full text of the paper (arXiv 2607.22002v1: main text, Algorithm 1 and
Appendices A to G; the curves in its figures were not examined). The allocation rule here follows Algorithm 1 step
for step: every prompt gets 2 attempts; then, three times, the half of the still-active prompts with the highest
variance over all their rewards so far gets twice as many new attempts as in the round before (4, 8, 16); every
attempt is used in the update, with advantages computed per prompt over the pooled attempts.

However, the experiment around that rule is a very different regime from the paper's:

| | Paper | This benchmark |
|---|---|---|
| Task | MATH (plus DAPO data for larger models), LiveCodeBench v6 | GSM8K |
| Model | Qwen2.5-1.5B, 3B, 7B, Phi-4-Mini, Qwen3-8B | Qwen2.5-0.5B |
| Prompts per rollout step | 160 or 640 (64 for coding) | 32 |
| Gradient updates per rollout step | 20, on mini-batches | 1 |
| Learning rate | 1e-6 constant, AdamW | 1e-5 constant, AdamW, LoRA |
| Answer length cap | 2,560 to 8,192 tokens | 256 |
| Trainer and generation | verl-based pipeline with vLLM | TRL with plain transformers generation |
| How accuracy is measured | One sampled answer per problem (temperature 1.0, top-p 0.7), average of six benchmarks | Greedy answer, GSM8K test set |

Three of these differences bear directly on what the method is for:

- **The method targets tasks where most attempts are wasted.** The paper's argument is that most prompts are either
  already easy or still too hard, so their attempts all score the same and teach the model nothing, while a small
  "frontier" has mixed outcomes. Its analysis says the gain grows as that frontier gets rarer. GSM8K with a model
  that starts at 30% and reaches 47% may be the opposite case, with many prompts in the mixed middle, which would
  leave plain GRPO with little waste to recover. I did not measure this in the benchmark runs. In two single-step
  log readings from the plain-GRPO tuning runs, 25% and 28% of prompts had all-equal outcomes.
- **Batch size.** With the paper's defaults, the 12.5% of prompts that survive every round receive 47% of all
  attempts. That share is the same at any batch size, but here it means 4 prompts per step, and in the paper 20 or 80.
- **Clock time.** The paper reports no extra generation time once the batch is large enough to saturate the rollout
  engine. With small batches and plain transformers generation that condition does not hold, which is consistent
  with the slower VIGOR runs I saw here.

About the paper's own numbers:

- "Up to 2.3x" is the largest of its settings (Qwen2.5-3B). Its coding result is 1.49x.
- Its three-seed study on Qwen2.5-1.5B reports "an average training-efficiency speedup of 42.1% over GRPO".
- Final accuracy in its Table 1 differs from GRPO by 0.5 to 1.3 points, taking each method's best checkpoint.
- No code was available from the authors to compare against, and the paper does not say how the top half is rounded
  or how ties are broken, how the loss is averaged across prompts of different group sizes, or whether training was
  full or LoRA. My choices: round down, ties at random, loss averaged per token, LoRA.

So, what this result says is that outside the regime the paper tested, a faithful implementation of its allocation
rule gave a small saving that could not be told apart from zero. It does not say that the paper's results are wrong.

## Limitations worth knowing before building on this

- **Noise.** The target sits where the learning curve is nearly flat (about 0.3 points per test), while a single
  test has about 1.4 points of sampling error. Per-seed savings range from 0.86x to 1.63x. Five seeds is low power
  for an effect near 1.1x to 1.2x.
- **Answer parsing.** The prompt asks for a final line `#### <number>`. The model mostly writes `\boxed{...}`
  instead, and scoring falls back to the last number in the answer. This was checked by eye on a handful of sample
  answers (saved in `results/*.samples.jsonl`); it can misread an answer that has another number after the boxed
  one. It applies equally to both methods.
- **Baseline tuning.** The learning rate and run length were chosen on plain GRPO only and then frozen.
- **One method.** I had planned Pilot-Commit as a second method, but did not build it. Other allocation methods
  from the literature that I did not test: VIP, DynaMO, C-GRPO, HIVE, GRESO, AERO.
- **One change to the scoring rule** was made after the plan was first written, before any benchmark result existed.
  The first wording ("first test where the average of that test and the two before it reaches the target") was found,
  on made-up curves with a known speedup, to read a true 1.5x as 1.40x. The centred, interpolated rule above replaced
  it. The old rule gives 1.13x on the real data, so the verdict is the same either way.

## What would sharpen the answer

In rough order of cost:

1. Measure how many prompts have all-equal outcomes under plain GRPO on this task. If it is only about a quarter,
   that would explain the small gain, since there is little waste for VIGOR to recover.
2. Run more seeds on the same setup in order to narrow the interval.
3. Use a larger batch (160 prompts per step, as in the paper) with the same model and task.
4. Move to a harder task such as MATH with a 1.5B model, which is the smallest setting the paper reports.

## Reproduce

```
python scripts/analyze.py results
```
