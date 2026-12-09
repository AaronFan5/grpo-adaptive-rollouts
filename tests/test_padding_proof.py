"""Build step 1: do padded dummy attempts leave the training update untouched?

We give four prompts 4, 2, 3 and 0 real attempts, pad every group to 4 rows, run TRL's own scoring and loss code,
and compare against a from-scratch computation that never sees a pad row.
"""

import pytest
import torch
from datasets import Dataset

from grpo_adaptive_rollouts import AllocGRPOTrainer
from grpo_adaptive_rollouts.allocators import Allocator

from conftest import make_args

EOS = 1
PROMPTS = ["12+34=", "56+78=", "90+12=", "34+56="]  # equal length, so left-padding plays no part
COUNTS = [4, 2, 3, 0]
WIDTH = 4


class Scripted(Allocator):
    max_group_size = WIDTH

    def begin(self, n_prompts):
        self._todo = [list(COUNTS)]

    def step(self, rewards):
        return self._todo.pop() if self._todo else None


def scripted_generate(trainer, prompt_ids):
    """Deterministic 'completions': different lengths and tokens per row, each ending in EOS."""
    return [[3 + (7 * k + j) % 20 for j in range(1 + k % 3)] + [EOS] for k in range(len(prompt_ids))]


def reward_fn(prompt, text, example):
    return float(sum(map(ord, text)) % 3)  # arbitrary but deterministic, takes values 0, 1, 2


def build(tiny, tmp_path, **overrides):
    model, tok = tiny
    data = Dataset.from_dict({"prompt": PROMPTS})
    trainer = AllocGRPOTrainer(
        model=model, processing_class=tok, train_dataset=data, args=make_args(tmp_path, WIDTH, 4, **overrides),
        allocator=Scripted(), reward_fn=reward_fn, generate_fn=scripted_generate,
    )
    trainer.current_gradient_accumulation_steps = 1  # normally set inside train()
    model.train()
    return trainer, model, tok


def trl_grads(trainer, model):
    rows = [{"prompt": p} for p in PROMPTS for _ in range(WIDTH)]
    batch = trainer._generate_and_score_completions(rows)
    model.zero_grad()
    loss = trainer.compute_loss(model, batch)
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return batch, loss.item(), grads


def reference(model, tok, generate=scripted_generate, skip_cut_off=False):
    """The same update computed directly: real rows only, no padding, no TRL."""
    completions = generate(None, [None] * sum(COUNTS))
    rows, k = [], 0
    for prompt, count in zip(PROMPTS, COUNTS):
        group = []
        for _ in range(count):
            group.append((prompt, completions[k], reward_fn(prompt, tok.decode(completions[k], skip_special_tokens=True), {})))
            k += 1
        if group:
            r = torch.tensor([g[2] for g in group])
            adv = (r - r.mean()) / (r.std(unbiased=True) + 1e-4)  # GRPO: centre and scale within the group
            rows += [(p, c, a.item()) for (p, c, _), a in zip(group, adv)]
    model.zero_grad()
    total, n_tokens = 0.0, 0
    n_tokens = sum(len(c) for _, c, _ in rows if not (skip_cut_off and c[-1] != EOS))
    for prompt, comp, adv in rows:
        if skip_cut_off and comp[-1] != EOS:
            continue
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + comp])
        logp = torch.log_softmax(model(ids).logits[0, len(p_ids) - 1 : -1], dim=-1)
        token_logp = logp.gather(1, torch.tensor(comp)[:, None])[:, 0]
        total = total - adv * torch.exp(token_logp - token_logp.detach()).sum()  # on-policy surrogate
    loss = total / n_tokens
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return [a for _, _, a in rows], loss.item(), grads


def test_pad_rows_get_zero_advantage_and_real_rows_match(tiny, tmp_path):
    trainer, model, tok = build(tiny, tmp_path)
    batch, _, _ = trl_grads(trainer, model)
    ref_adv, _, _ = reference(model, tok)
    adv = batch["advantages"].view(4, WIDTH)
    got_real = [adv[i, j].item() for i, c in enumerate(COUNTS) for j in range(c)]
    got_pad = [adv[i, j].item() for i, c in enumerate(COUNTS) for j in range(c, WIDTH)]
    assert got_pad == [0.0] * 7
    assert got_real == pytest.approx(ref_adv, abs=1e-5)
    assert any(abs(a) > 0.1 for a in ref_adv)  # the test would be empty if every advantage were zero


def test_gradient_equals_the_unpadded_reference(tiny, tmp_path):
    trainer, model, tok = build(tiny, tmp_path)
    _, loss, grads = trl_grads(trainer, model)
    _, ref_loss, ref_grads = reference(model, tok)
    assert ref_grads.abs().max() > 1e-4
    assert loss == pytest.approx(ref_loss, abs=1e-6)
    assert torch.allclose(grads, ref_grads, atol=1e-6, rtol=1e-4)


def test_stats_count_real_attempts_only(tiny, tmp_path):
    trainer, model, _ = build(tiny, tmp_path)
    trl_grads(trainer, model)
    assert trainer.alloc_stats["rollouts"] == sum(COUNTS)


@pytest.mark.parametrize("bad", [{"loss_type": "grpo"}])
def test_unsafe_settings_are_refused(tiny, tmp_path, bad):
    with pytest.raises(ValueError):
        build(tiny, tmp_path, **bad)


def test_why_the_settings_are_required(tiny, tmp_path, monkeypatch):
    """Negative control: with the guards bypassed, each unsafe setting really does change the update."""
    import grpo_adaptive_rollouts.trainer as t

    model, tok = tiny
    _, _, ref_grads = reference(model, tok)
    ref_grads = ref_grads.clone()

    # 1. TRL's raw path (skipping our _prepare_inputs) counts pad tokens in the loss denominator when masking is off.
    trainer, model, _ = build((model, tok), tmp_path)
    trainer.mask_truncated_completions = False
    _, _, grads = trl_grads(trainer, model)
    assert not torch.allclose(grads, ref_grads, atol=1e-6, rtol=1e-4)

    # 2. The per-row "grpo" loss averages over all rows, pad rows included.
    monkeypatch.setattr(t, "SUPPORTED_LOSS_TYPES", ("dapo", "grpo"))
    trainer, model, _ = build((model, tok), tmp_path, loss_type="grpo")
    _, _, grads = trl_grads(trainer, model)
    assert not torch.allclose(grads, ref_grads, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("n_chunks", [1, 2, 4])
def test_update_without_pad_rows_gives_the_same_gradient(tiny, tmp_path, n_chunks):
    """What training really does: pad rows are dropped, the rest is cut into chunks, gradients are accumulated."""
    trainer, model, tok = build(
        tiny, tmp_path, per_device_train_batch_size=WIDTH * 4 // n_chunks, steps_per_generation=n_chunks,
        gradient_accumulation_steps=n_chunks,
    )
    trainer.current_gradient_accumulation_steps = n_chunks
    rows = [{"prompt": p} for p in PROMPTS for _ in range(WIDTH)]
    model.zero_grad()
    seen_rows = 0
    for _ in range(n_chunks):
        chunk = trainer._prepare_inputs(rows)
        assert (chunk["completion_mask"].sum(1) > 0).all()  # no pad row reaches the model
        seen_rows += len(chunk["advantages"])
        trainer.compute_loss(model, chunk).backward()
        trainer._step += 1
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone()
    _, _, ref_grads = reference(model, tok)
    assert seen_rows == sum(COUNTS) == trainer.alloc_stats["update_rows"]
    assert torch.allclose(grads, ref_grads, atol=1e-6, rtol=1e-4)


def test_cut_off_attempts_are_counted_and_dropped(tiny, tmp_path):
    def no_eos(trainer, prompt_ids):  # every second attempt never finishes
        return [c if k % 2 else c[:-1] for k, c in enumerate(scripted_generate(trainer, prompt_ids))]

    model, tok = tiny
    trainer = AllocGRPOTrainer(
        model=model, processing_class=tok, train_dataset=Dataset.from_dict({"prompt": PROMPTS}),
        args=make_args(tmp_path, WIDTH, 4), allocator=Scripted(), reward_fn=reward_fn, generate_fn=no_eos,
    )
    model.train()
    chunk = trainer._prepare_inputs([{"prompt": p} for p in PROMPTS for _ in range(WIDTH)])
    assert trainer.alloc_stats["cut_off"] == 5 and trainer.alloc_stats["rollouts"] == 9
    assert len(chunk["advantages"]) == 4


def half_cut_off(trainer, prompt_ids):  # every second attempt never reaches end-of-sequence
    return [c if k % 2 else c[:-1] for k, c in enumerate(scripted_generate(trainer, prompt_ids))]


@pytest.mark.parametrize("mask_cut_off", [False, True])
@pytest.mark.parametrize("n_chunks", [1, 2])
def test_cut_off_attempts_are_handled_as_configured(tiny, tmp_path, mask_cut_off, n_chunks):
    """Masking off: cut-off attempts take part in the update like any other. Masking on: they are ignored.

    Either way pad rows change nothing, and the gradient matches the from-scratch reference.
    """
    model, tok = tiny
    args = make_args(tmp_path, WIDTH, 4, mask_truncated_completions=mask_cut_off,
                     per_device_train_batch_size=WIDTH * 4 // n_chunks, steps_per_generation=n_chunks,
                     gradient_accumulation_steps=n_chunks)
    trainer = AllocGRPOTrainer(model=model, processing_class=tok, train_dataset=Dataset.from_dict({"prompt": PROMPTS}),
                               args=args, allocator=Scripted(), reward_fn=reward_fn, generate_fn=half_cut_off)
    trainer.current_gradient_accumulation_steps = n_chunks
    model.train()
    rows = [{"prompt": p} for p in PROMPTS for _ in range(WIDTH)]
    model.zero_grad()
    used = 0
    for _ in range(n_chunks):
        chunk = trainer._prepare_inputs(rows)
        used += len(chunk["advantages"])
        trainer.compute_loss(model, chunk).backward()
        trainer._step += 1
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone()
    _, _, ref_grads = reference(model, tok, generate=half_cut_off, skip_cut_off=mask_cut_off)
    assert used == (4 if mask_cut_off else 9)
    assert ref_grads.abs().max() > 1e-4
    assert torch.allclose(grads, ref_grads, atol=1e-6, rtol=1e-4)
