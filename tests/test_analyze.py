"""The analysis script on made-up learning curves where the right answer is known."""

import json
import sys

import pytest

sys.path.insert(0, "scripts")
import analyze as A


def curve(speed, noise_seed, n=16, start=0.29, top=0.49, collapse_at=None):
    """Accuracy rises from `start` towards `top`; a method with speed 2 gets there in half the attempts."""
    import math, random
    rng = random.Random(noise_seed)
    rows = []
    for i in range(n):
        acc = start + (top - start) * (1 - math.exp(-speed * i / 4)) + (rng.uniform(-0.004, 0.004) if i else 0)
        row = {"step": 10 * i, "attempts": 2560 * i, "test_accuracy": acc}
        if collapse_at is not None and i >= collapse_at:
            row["test_accuracy"] = 0.0
            row["stopped"] = "collapse guard"
            rows.append(row)
            break
        rows.append(row)
    return rows


def write(tmp_path, method_speed, seeds=A.SEEDS, **kw):
    for s in seeds:
        (tmp_path / f"bench_uniform_s{s}.jsonl").write_text("\n".join(map(json.dumps, curve(1.0, s))))
        (tmp_path / f"bench_vigor_s{s}.jsonl").write_text("\n".join(map(json.dumps, curve(method_speed, 100 + s, **kw))))


@pytest.mark.parametrize("speed,verdict", [(2.0, "REPRODUCES"), (1.25, "HELPS, LESS THAN CLAIMED"), (1.0, "NOT CONFIRMED ON THIS SETUP"), (0.6, "NOT CONFIRMED ON THIS SETUP")])
def test_known_speedups_get_the_right_verdict(tmp_path, speed, verdict):
    write(tmp_path, speed)
    r = A.analyze(tmp_path, out=lambda *_: None)
    assert r["verdict"] == verdict
    assert r["ci"][0] <= r["geo"] <= r["ci"][1]
    if speed == 2.0:
        assert 1.8 < r["geo"] < 2.2


def test_no_verdict_until_all_seeds_are_in(tmp_path):
    write(tmp_path, 2.0, seeds=[0, 1, 2])
    assert A.analyze(tmp_path, out=lambda *_: None)["verdict"] is None


def test_collapsed_run_counts_as_never_reaching_the_target(tmp_path):
    write(tmp_path, 2.0, collapse_at=3)
    r = A.analyze(tmp_path, out=lambda *_: None)
    assert all(s <= 1.0 for s in r["savings"]) and r["verdict"] == "NOT CONFIRMED ON THIS SETUP"


def test_attempts_to_target_ignores_a_single_lucky_test():
    rows = [{"attempts": 2560 * i, "test_accuracy": a} for i, a in enumerate([0.29, 0.50, 0.30, 0.31, 0.45, 0.46, 0.47, 0.47])]
    got = A.attempts_to_target(rows, 0.45)
    assert 2560 * 4 < got <= 2560 * 5  # the lone 0.50 spike at test 1 does not count; smoothed curve crosses near test 5
    assert A.attempts_to_target_trailing(rows, 0.45) == 2560 * 6


def test_measured_saving_tracks_the_true_one(tmp_path):
    for true in (1.25, 1.5, 2.0):
        d = tmp_path / str(true); d.mkdir(); write(d, true)
        got = A.analyze(d, out=lambda *_: None)["geo"]
        assert abs(got - true) / true < 0.08, (true, got)
