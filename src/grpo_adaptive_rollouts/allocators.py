"""Allocators decide how many attempts (rollouts) each prompt gets within one training step.

An allocator works in rounds. `begin(n_prompts)` starts a step. Each call to `step(rewards)` receives every
reward seen so far (one list per prompt) and returns how many NEW attempts each prompt gets in the next round,
or None when the step is finished.
"""

from __future__ import annotations

import random
from statistics import pvariance


class Allocator:
    #: Largest number of attempts a single prompt can ever receive. The trainer pads every group to this width.
    max_group_size: int
    #: Average number of attempts per prompt, used only to size update batches.
    expected_group_size: float

    def begin(self, n_prompts: int) -> None:
        raise NotImplementedError

    def step(self, rewards: list[list[float]]) -> list[int] | None:
        raise NotImplementedError


class UniformAllocator(Allocator):
    """Plain GRPO: the same number of attempts for every prompt."""

    def __init__(self, n: int = 8):
        if n < 2:
            raise ValueError("GRPO needs at least 2 attempts per prompt.")
        self.n = n
        self.max_group_size = n
        self.expected_group_size = float(n)

    def begin(self, n_prompts: int) -> None:
        self._n_prompts = n_prompts
        self._done = False

    def step(self, rewards):
        if self._done:
            return None
        self._done = True
        return [self.n] * self._n_prompts


class VigorAllocator(Allocator):
    """VIGOR (arXiv 2607.22002, Algorithm 1).

    Round 1: every prompt gets `m0` attempts. After each round, the prompts still active are ranked by the variance
    of all their rewards so far; the top `keep` fraction stays active and gets `growth` times as many NEW attempts
    as in the previous round. Paper defaults: m0=2, rounds=4, keep=0.5, growth=2, which averages 8 per prompt and
    gives at most 2+4+8+16 = 30 to one prompt.

    The paper does not specify rounding or tie-breaking. Choices made here: keep floor(keep * active) prompts, and
    break variance ties at random (seeded), so that prompt order in the batch never decides who gets more.
    """

    def __init__(self, m0: int = 2, rounds: int = 4, keep: float = 0.5, growth: int = 2, seed: int = 0):
        if m0 < 2:
            raise ValueError("m0 must be at least 2, otherwise a variance cannot be measured.")
        if rounds < 1 or not 0 < keep <= 1 or growth < 1:
            raise ValueError("Need rounds >= 1, 0 < keep <= 1 and growth >= 1.")
        self.m0, self.rounds, self.keep, self.growth = m0, rounds, keep, growth
        self.max_group_size = sum(m0 * growth**t for t in range(rounds))
        self.expected_group_size = float(sum(m0 * (keep * growth) ** t for t in range(rounds)))
        self._rng = random.Random(seed)

    def begin(self, n_prompts: int) -> None:
        self._active = list(range(n_prompts))
        self._n_prompts = n_prompts
        self._round = 0
        self._m = self.m0

    def step(self, rewards):
        if self._round >= self.rounds:
            return None
        if self._round > 0:
            n_keep = int(self.keep * len(self._active))
            ranked = sorted(self._active, key=lambda i: (pvariance(rewards[i]), self._rng.random()), reverse=True)
            self._active = sorted(ranked[:n_keep])
            self._m *= self.growth
        self._round += 1
        if not self._active:
            return None
        counts = [0] * self._n_prompts
        for i in self._active:
            counts[i] = self._m
        return counts
