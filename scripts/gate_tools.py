"""Setup-gate verdict, version 2. Rules fixed on 2026-11-26, after gate v1 failed and before this run.

PASS needs all three:
  1. the run was not stopped by the collapse guard
  2. gain: mean of the last 3 tests is at least 5 points above the test before training
  3. stability: mean of the last 3 tests is within 5 points of the best single test
"""

import json
import pathlib
import sys

GAIN_POINTS = 5.0
SAG_POINTS = 5.0


def rows(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


def report(name="gate2"):
    r = rows(f"results/{name}.jsonl")
    last = r[1:][-3:] or r
    end = 100 * sum(x["test_accuracy"] for x in last) / len(last)
    start, best = 100 * r[0]["test_accuracy"], 100 * max(x["test_accuracy"] for x in r)
    collapsed = any("stopped" in x for x in r)
    ok = (not collapsed) and end - start >= GAIN_POINTS and best - end <= SAG_POINTS
    print(f"start {start:.1f}% | end {end:.1f}% | best {best:.1f}% | collapsed {collapsed}")
    print(f"SETUP GATE v2: {'PASS' if ok else 'FAIL'} (gain {end - start:+.1f}, needs +{GAIN_POINTS:.0f}; "
          f"end is {best - end:.1f} below best, allowed {SAG_POINTS:.0f})")


if __name__ == "__main__":
    report(*sys.argv[2:]) if sys.argv[1] == "report" else sys.exit("usage: gate_tools.py report [name]")
