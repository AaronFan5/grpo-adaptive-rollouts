"""Benchmark analysis. Rules are those frozen in the project doc "benchmark-plan-frozen-2026-11-26", plus the
choices listed below, which were fixed on 2026-11-29 before any benchmark result existed.

    python scripts/analyze.py results            # folder holding bench_<method>_s<seed>.jsonl files

Definitions
  end accuracy       mean of a run's last 3 tests
  target             starting accuracy + 90% of plain GRPO's mean gain (mean over seeds of end - start)
  attempts-to-target each run's tests are smoothed with a centred 3-test average; the answer is where that
                     smoothed curve first crosses the target, read off by straight-line interpolation between
                     tests; the full budget if it never crosses or the collapse guard stopped the run
  saving             plain GRPO's attempts-to-target / the method's, for the same seed
Choices fixed 2026-11-29
  - attempts-to-target was changed from the 2026-11-26 wording ("first test where the mean of that test and the
    two before it reaches the target"). On made-up curves with a known speedup the old rule read a true 1.5x as
    1.40x and a true 2.0x as 1.63x, because the trailing average adds the same delay to both methods. The old
    rule's number is still printed for comparison. Changed before any benchmark result existed.
  - the headline saving is the geometric mean of the per-seed savings (the natural average for ratios)
  - 95% interval: percentile bootstrap, resampling seeds with replacement, 10,000 draws, fixed random seed
  - secondary measure: mean accuracy over all tests after step 0, method minus plain GRPO per seed, same bootstrap
  - a verdict is only given when all 5 seeds are present for both methods
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys

BUDGET = 38_400
SEEDS = [0, 1, 2, 3, 4]
REPRODUCES, DRAWS = 1.5, 10_000


def load(folder, method, seed):
    path = pathlib.Path(folder) / f"bench_{method}_s{seed}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows or None


def end_accuracy(rows):
    last = rows[1:][-3:] or rows
    return sum(r["test_accuracy"] for r in last) / len(last)


def collapsed(rows):
    return any("stopped" in r for r in rows)


def attempts_to_target_trailing(rows, target):
    """The 2026-11-26 rule, kept for comparison only."""
    if collapsed(rows):
        return BUDGET
    for i in range(2, len(rows)):
        if sum(r["test_accuracy"] for r in rows[i - 2 : i + 1]) / 3 >= target:
            return min(rows[i]["attempts"], BUDGET)
    return BUDGET


def attempts_to_target(rows, target):
    if collapsed(rows):
        return BUDGET
    acc = [r["test_accuracy"] for r in rows]
    # smoothed[i] is defined for tests that have a neighbour on both sides; the pre-training test stands as it is
    points = [(rows[0]["attempts"], acc[0])] + [(rows[i]["attempts"], sum(acc[i - 1 : i + 2]) / 3) for i in range(1, len(rows) - 1)]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y1 >= target:
            x = x1 if y0 >= target or y1 == y0 else x0 + (x1 - x0) * (target - y0) / (y1 - y0)
            return min(max(x, 1.0), BUDGET)
    return BUDGET


def mean_accuracy(rows):
    later = rows[1:]
    return sum(r["test_accuracy"] for r in later) / len(later)


def bootstrap(values, stat, rng):
    draws = sorted(stat([rng.choice(values) for _ in values]) for _ in range(DRAWS))
    return draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]


def geo_mean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def mean(xs):
    return sum(xs) / len(xs)


def analyze(folder, method="vigor", out=print):
    base = {s: load(folder, "uniform", s) for s in SEEDS}
    meth = {s: load(folder, method, s) for s in SEEDS}
    have = [s for s in SEEDS if base[s] and meth[s]]
    out(f"runs found: plain GRPO seeds {[s for s in SEEDS if base[s]]}, {method} seeds {[s for s in SEEDS if meth[s]]}")
    if not have:
        out("no complete pairs yet")
        return None
    incomplete = [f"{m}_s{s}" for m, d in (("uniform", base), (method, meth)) for s in have
                  if not collapsed(d[s]) and d[s][-1]["attempts"] < BUDGET]
    if incomplete:
        out(f"NOT FINISHED (ignored for the verdict): {incomplete}")
    uni = [s for s in SEEDS if base[s]]
    start = mean([base[s][0]["test_accuracy"] for s in uni])
    gain = mean([end_accuracy(base[s]) - base[s][0]["test_accuracy"] for s in uni])
    target = start + 0.9 * gain
    out(f"start {100 * start:.1f}% | plain GRPO mean gain {100 * gain:+.1f} points over {len(uni)} seeds | target {100 * target:.1f}%")
    out(f"{'seed':>4} | {'GRPO end':>8} {'to target':>9} | {method + ' end':>10} {'to target':>9} | {'saving':>6} | {'mean acc diff':>13}")
    savings, diffs, old_savings = [], [], []
    for s in have:
        a, b = attempts_to_target(base[s], target), attempts_to_target(meth[s], target)
        savings.append(a / b)
        old_savings.append(attempts_to_target_trailing(base[s], target) / attempts_to_target_trailing(meth[s], target))
        diffs.append(100 * (mean_accuracy(meth[s]) - mean_accuracy(base[s])))
        flag = " (collapsed)" if collapsed(meth[s]) or collapsed(base[s]) else ""
        out(f"{s:>4} | {100 * end_accuracy(base[s]):>7.1f}% {a:>9.0f} | {100 * end_accuracy(meth[s]):>9.1f}% {b:>9.0f} | "
            f"{savings[-1]:>5.2f}x | {diffs[-1]:>+12.1f}{flag}")
    rng = random.Random(0)
    lo, hi = bootstrap(savings, geo_mean, rng)
    dlo, dhi = bootstrap(diffs, mean, rng)
    out(f"saving: {geo_mean(savings):.2f}x fewer attempts (95% interval {lo:.2f}x to {hi:.2f}x), {len(have)} seeds")
    out(f"for comparison, the original trailing-average rule gives {geo_mean(old_savings):.2f}x")
    out(f"secondary, mean accuracy over the run: {mean(diffs):+.1f} points (95% interval {dlo:+.1f} to {dhi:+.1f})")
    complete = have == SEEDS and not incomplete
    if not complete:
        out("VERDICT: none yet. All 5 seeds of both methods must be finished.")
        verdict = None
    elif lo > 1.0 and geo_mean(savings) >= REPRODUCES:
        verdict = "REPRODUCES"
    elif lo > 1.0:
        verdict = "HELPS, LESS THAN CLAIMED"
    else:
        verdict = "NOT CONFIRMED ON THIS SETUP"
    if verdict:
        out(f"VERDICT for {method}: {verdict} (needs interval low end above 1.0; 'reproduces' also needs {REPRODUCES}x)")
    return {"savings": savings, "geo": geo_mean(savings), "ci": (lo, hi), "verdict": verdict, "target": target}


if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else "results", *(sys.argv[2:3]))
