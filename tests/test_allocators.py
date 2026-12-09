import pytest

from grpo_adaptive_rollouts import UniformAllocator, VigorAllocator, make_allocator


def run(allocator, n_prompts, reward_of):
    """Drive an allocator to completion. `reward_of(prompt_index, attempt_index)` supplies each reward."""
    allocator.begin(n_prompts)
    rewards = [[] for _ in range(n_prompts)]
    rounds = []
    while (counts := allocator.step(rewards)) is not None:
        rounds.append(counts)
        for i, c in enumerate(counts):
            rewards[i] += [reward_of(i, len(rewards[i]) + k) for k in range(c)]
    return rounds, rewards


def test_uniform_gives_everyone_the_same():
    rounds, rewards = run(UniformAllocator(8), 5, lambda i, k: 0.0)
    assert rounds == [[8] * 5]
    assert UniformAllocator(8).max_group_size == 8


def test_vigor_paper_defaults_average_8_and_cap_at_30():
    alloc = VigorAllocator()  # m0=2, rounds=4, keep=0.5, growth=2
    assert alloc.max_group_size == 30 and alloc.expected_group_size == 8
    # Prompt i gets right answers with a pattern that makes lower-numbered prompts more mixed (higher variance).
    rounds, rewards = run(alloc, 16, lambda i, k: float(k % (i + 2) == 0))
    assert [sum(r) for r in rounds] == [32, 32, 32, 32]  # each round costs the same: budget-conserving
    assert [sum(c > 0 for c in r) for r in rounds] == [16, 8, 4, 2]
    assert [max(r) for r in rounds] == [2, 4, 8, 16]
    sizes = [len(r) for r in rewards]
    assert sum(sizes) / 16 == 8 and max(sizes) == 30 and min(sizes) == 2


def test_vigor_sends_extra_attempts_to_the_prompts_that_disagree():
    # Prompts 0-3 always wrong, 4-7 always right (variance 0); 8-11 are half right (variance 0.25).
    def reward_of(i, k):
        return 0.0 if i < 4 else 1.0 if i < 8 else float(k % 2)

    rounds, rewards = run(VigorAllocator(m0=2, rounds=2, keep=1 / 3), 12, reward_of)
    assert [i for i, c in enumerate(rounds[1]) if c] == [8, 9, 10, 11]


def test_vigor_ties_do_not_favour_batch_order():
    picked = set()
    for seed in range(20):
        rounds, _ = run(VigorAllocator(m0=2, rounds=2, seed=seed), 8, lambda i, k: 0.0)  # all tied
        picked |= {i for i, c in enumerate(rounds[1]) if c}
    assert picked == set(range(8))


def test_vigor_stops_when_nobody_is_left():
    rounds, _ = run(VigorAllocator(m0=2, rounds=4), 2, lambda i, k: 0.0)  # 2 -> 1 -> 0 active
    assert [sum(c > 0 for c in r) for r in rounds] == [2, 1]


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        VigorAllocator(m0=1)
    with pytest.raises(ValueError):
        UniformAllocator(1)
    with pytest.raises(ValueError):
        make_allocator("nope")
    assert isinstance(make_allocator("vigor", rounds=3), VigorAllocator)
