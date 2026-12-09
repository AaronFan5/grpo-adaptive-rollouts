"""Real training steps on the tiny model with real sampling: uniform and VIGOR both run and count correctly."""

import math

import pytest
from datasets import Dataset

from grpo_adaptive_rollouts import AllocGRPOTrainer, make_allocator

from conftest import make_args

PROMPTS = [f"{a}+{b}=" for a in range(10, 18) for b in (21, 34)]  # 16 prompts


@pytest.mark.parametrize("name,kwargs,per_step", [("uniform", {"n": 4}, 8 * 4), ("vigor", {"m0": 2, "rounds": 3}, 8 * 2 * 3)])
def test_training_runs_and_counts(tiny, tmp_path, name, kwargs, per_step):
    model, tok = tiny
    data = Dataset.from_dict({"prompt": PROMPTS, "tag": list(range(len(PROMPTS)))})
    seen = []
    alloc = make_allocator(name, **kwargs)
    before = [p.detach().clone() for p in model.parameters()]
    trainer = AllocGRPOTrainer(
        model=model, processing_class=tok, train_dataset=data,
        args=make_args(tmp_path, alloc.max_group_size, 8, max_steps=3),
        allocator=alloc, reward_fn=lambda p, t, ex: seen.append((p, ex["tag"])) or float(len(t) % 2),  # varies
    )
    out = trainer.train()
    assert math.isfinite(out.training_loss)
    assert trainer.alloc_stats["rollouts"] == 3 * per_step
    assert all(PROMPTS[tag] == p for p, tag in seen)  # each reward call got the dataset row of its own prompt
    assert any((a != b).any() for a, b in zip(before, model.parameters()))  # the model actually moved
