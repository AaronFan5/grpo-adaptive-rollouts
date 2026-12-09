"""AllocGRPOTrainer: TRL's GRPO trainer with a pluggable rule for how many attempts each prompt gets.

How it fits into TRL without editing TRL
----------------------------------------
TRL wants exactly `num_generations` rows per prompt. We set `num_generations` to the allocator's largest possible
group and fill the unused rows with dummy "pad" attempts. Pad rows are made inert in three ways:

1. TRL leaves a row whose reward is None out of the group mean and std, and forces its advantage to 0.
2. Before the update (`_prepare_inputs`) we zero the pad rows' loss mask, take their tokens out of the loss
   denominator, and then drop the rows, so they cost no training compute either.
3. We require a token-normalised loss (`loss_type="dapo"`), where the denominator is that token count.

`mask_truncated_completions` may be on or off. Off (TRL's default) means an attempt that ran out of room still
takes part in the update with its reward, which discourages over-long answers. On means such attempts are ignored.

tests/test_padding_proof.py checks that the resulting gradient equals a from-scratch computation on the real rows.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch
from trl import GRPOTrainer
from trl.trainer.utils import shuffle_sequence_dict

from .allocators import Allocator
from .backends import hf_generate, tokenize_prompt

SUPPORTED_LOSS_TYPES = ("dapo",)


class _DropPadRowWarning(logging.Filter):
    """TRL warns once per row whose reward is None. Pad rows are None on purpose, so that warning is noise here."""

    def filter(self, record):
        return "All reward functions returned None" not in record.getMessage()


logging.getLogger("trl.trainer.grpo_trainer").addFilter(_DropPadRowWarning())


def compact_and_split(batch: dict, n_chunks: int) -> list[dict]:
    """Drop rows that are fully masked out of the loss, then cut the rest into `n_chunks` pieces for the update.

    A fully masked row (a pad row, or a real attempt that was cut off) adds exactly zero to the token-normalised
    loss, and the loss denominator is the stored `num_items_in_batch`, so removing such rows changes nothing but
    the amount of compute. The pieces may differ in size by one row; their gradients still add up to the
    full-batch gradient because every piece is divided by the same denominator.
    """
    mask = batch["completion_mask"]
    n_rows = mask.shape[0]
    used = mask.sum(dim=1) > 0
    keep = used.nonzero().flatten()
    if len(keep) < n_chunks:  # every piece needs at least one row; top up with harmless masked rows
        keep = torch.cat([keep, (~used).nonzero().flatten()[: n_chunks - len(keep)]])
    pieces = []
    for idx in torch.tensor_split(keep, n_chunks):
        piece = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == n_rows:
                piece[key] = value[idx.to(value.device)]
            elif isinstance(value, list) and len(value) == n_rows:
                piece[key] = [value[i] for i in idx.tolist()]
            else:
                piece[key] = value
        pieces.append(piece)
    return pieces

RewardFn = Callable[[object, str, dict], float]
GenerateFn = Callable[[GRPOTrainer, list[list[int]]], list[list[int]]]


class AllocGRPOTrainer(GRPOTrainer):
    """
    Args:
        allocator: decides attempts per prompt (see grpo_adaptive_rollouts.allocators).
        reward_fn: `reward_fn(prompt, completion_text, example) -> float`, where `example` is the dataset row.
        generate_fn: `generate_fn(trainer, prompt_ids) -> completion_ids`, one completion per prompt entry.
            Defaults to sampling with the model being trained through transformers.
        Everything else is passed to `trl.GRPOTrainer`. Do not pass `reward_funcs` or `rollout_func`.
    """

    def __init__(self, *args, allocator: Allocator, reward_fn: RewardFn, generate_fn: GenerateFn = hf_generate, **kw):
        if "reward_funcs" in kw or "rollout_func" in kw:
            raise ValueError("AllocGRPOTrainer sets reward_funcs and rollout_func itself; pass reward_fn instead.")
        self.allocator = allocator
        self._reward_fn = reward_fn
        self._generate_fn = generate_fn
        self._row_rewards: list[float | None] = []
        self._row_examples: list[dict] = []
        #: Running totals of what was really generated. Pad rows are never counted.
        self.alloc_stats = {"rollouts": 0, "generated_tokens": 0, "generation_calls": 0, "cut_off": 0, "update_rows": 0}

        def alloc_reward(prompts, completions, **kwargs):
            return list(self._row_rewards)

        super().__init__(*args, reward_funcs=alloc_reward, rollout_func=self._alloc_rollout, **kw)

        cfg = self.args
        if cfg.num_generations != allocator.max_group_size:
            raise ValueError(
                f"Set num_generations={allocator.max_group_size} (the allocator's largest group); "
                f"got {cfg.num_generations}."
            )
        if cfg.loss_type not in SUPPORTED_LOSS_TYPES:
            raise ValueError(f"loss_type must be one of {SUPPORTED_LOSS_TYPES}; others are diluted by pad rows.")
        if self.use_vllm:
            raise NotImplementedError("vLLM generation is not wired up yet.")
        self._stop_ids = {*self.eos_token_ids, self._tokenizer.pad_token_id}
        self._filler_id = next(i for i in range(len(self._tokenizer)) if i not in self._stop_ids)

    def _prepare_inputs(self, generation_batch):
        """Same buffering as TRL's version, but pad rows are dropped before the batch is cut up for the update."""
        if not self.model.training:
            return super()._prepare_inputs(generation_batch)
        n_chunks = self.args.steps_per_generation
        if self._step % (n_chunks * self.num_iterations) == 0 or self._buffered_inputs is None:
            batch = self._generate_and_score_completions(generation_batch)
            if "pixel_values" in batch:
                raise NotImplementedError("Vision models are not supported.")
            is_pad = torch.tensor([r is None for r in self._row_rewards], device=batch["completion_mask"].device)
            batch["num_items_in_batch"] = batch["num_items_in_batch"] - batch["completion_mask"][is_pad].sum()
            batch["completion_mask"][is_pad] = 0
            self._buffered_inputs = compact_and_split(shuffle_sequence_dict(batch), n_chunks)
            self.alloc_stats["update_rows"] += sum(len(piece["advantages"]) for piece in self._buffered_inputs)
        return self._buffered_inputs[self._step % n_chunks]

    def _generate_and_score_completions(self, inputs):
        self._row_examples = inputs  # rollout_func only receives prompts; keep the full rows for reward_fn
        return super()._generate_and_score_completions(inputs)

    def _alloc_rollout(self, prompts, trainer):
        training = self.model.training
        width = self.num_generations if training else self.num_generations_eval
        if len(prompts) % width:
            raise RuntimeError(f"Got {len(prompts)} rows, not a multiple of the group width {width}.")
        uniq_prompts = prompts[::width]
        uniq_examples = self._row_examples[::width]
        n = len(uniq_prompts)
        prompt_ids = [tokenize_prompt(self, p) for p in uniq_prompts]
        comps: list[list[list[int]]] = [[] for _ in range(n)]
        rewards: list[list[float]] = [[] for _ in range(n)]

        if training:
            self.allocator.begin(n)
            next_counts = lambda: self.allocator.step(rewards)  # noqa: E731
        else:  # evaluation is always uniform
            pending = [[width] * n]
            next_counts = lambda: pending.pop() if pending else None  # noqa: E731

        while (counts := next_counts()) is not None:
            if len(counts) != n or any(c < 0 for c in counts):
                raise RuntimeError("Allocator returned a malformed count list.")
            owners = [i for i, c in enumerate(counts) for _ in range(c)]
            if not owners:
                continue
            new = self._generate_fn(self, [prompt_ids[i] for i in owners])
            texts = self._tokenizer.batch_decode(new, skip_special_tokens=True)
            for i, ids, text in zip(owners, new, texts, strict=True):
                comps[i].append(ids)
                rewards[i].append(float(self._reward_fn(uniq_prompts[i], text, uniq_examples[i])))
            if training:
                self.alloc_stats["rollouts"] += len(new)
                self.alloc_stats["generated_tokens"] += sum(len(ids) for ids in new)
                self.alloc_stats["generation_calls"] += 1
                self.alloc_stats["cut_off"] += sum(ids[-1] not in self._stop_ids for ids in new)

        out_prompt_ids, out_completion_ids, row_rewards = [], [], []
        for i in range(n):
            if len(comps[i]) > width:
                raise RuntimeError(f"Allocator gave a prompt {len(comps[i])} attempts; the maximum is {width}.")
            n_pad = width - len(comps[i])
            out_prompt_ids += [prompt_ids[i]] * width
            out_completion_ids += comps[i] + [[self._filler_id]] * n_pad
            row_rewards += rewards[i] + [None] * n_pad
        self._row_rewards = row_rewards
        return {"prompt_ids": out_prompt_ids, "completion_ids": out_completion_ids, "logprobs": None}
