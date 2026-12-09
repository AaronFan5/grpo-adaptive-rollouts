# What was decided when

The order matters: rules were written down before the results they judge. Dates are Pacific time, 2026.

## 25 Nov: plan
- Compare plain GRPO with published allocation methods on one small model, several seeds, confidence intervals.
- Thresholds: "reproduces" = at least 1.5x fewer attempts with the 95% interval's low end above 1.0;
  "helps, less than claimed" = low end above 1.0; "fails" = interval includes 1.0.
- A setup gate first: plain GRPO must gain at least 5 points of held-out accuracy, or the setup is not usable.

## 25 to 26 Nov: setup gate, first attempt. FAIL
- Three short runs chose the learning rate by a rule fixed beforehand (best accuracy after 40 steps): 5e-5.
- The full 300-step run at 5e-5 went 29.0% -> 48.6% (step 25) -> 41.6% (step 100) -> about 0% (step 125 onward).
  The model collapsed into answers that never finish. The run at 2e-4 collapsed by step 40.
- Gain by the rule: -28.7 points. Fail.
- Design mistakes found: a 40-step check cannot see instability that appears at step 100; no automatic stop.

## 26 Nov: setup gate, second attempt. Rules fixed before the run. PASS
- Change: learning rate 1e-5, 150 steps, test every 10 steps, a collapse guard, sample answers saved.
- Pass needs all three: guard did not fire; final accuracy (mean of last 3 tests) at least 5 points above the start;
  final accuracy within 5 points of the best single test.
- Result on 500 held-out problems: 29.0% -> 48.5%, best 50.0% at the last test. Pass.

## 26 Nov: benchmark setup frozen, before any comparison of methods
- The setup in RESULTS.md, with the full 1,319-problem test set instead of 500 (500 gave about 2 points of noise).
- Target = start + 90% of plain GRPO's mean gain. Saving paired by seed. Bootstrap interval over seeds.
- Secondary measure: mean accuracy over the run.
- A run stopped by the collapse guard counts as never reaching the target.

## 29 Nov, about 11:45: amendment, before any benchmark result existed
- The ten runs had been started about 15 minutes earlier and had produced at most their pre-training test.
- While testing the analysis script on made-up curves, the attempts-to-target rule was found to understate known
  speedups (1.5x read as 1.40x, 2.0x as 1.63x). It was replaced by the centred, interpolated rule (1.5x reads 1.47x,
  2.0x reads 1.94x, no difference reads 0.98x). The old rule's figure is still printed by the script.
- Fixed at the same time: geometric mean of per-seed savings as the headline; percentile bootstrap, 10,000 draws;
  no verdict unless all 5 seeds of both methods finished.

## 30 Nov: result
- 1.14x (0.94x to 1.38x). Verdict by the rule: not confirmed on this setup (the third outcome, labelled "fails" in the plan; the label was reworded on 9 Dec, after the result, with no change to the rule or any number). Old rule: 1.13x.

## After the result
- The paper's full text was read and compared with this setup (the table in RESULTS.md). The allocation rule matched
  Algorithm 1; the experimental regime did not match the paper's. This did not change any number; it changed how the
  result is worded.

The gate runs were done on a laptop (RTX 5050 Laptop GPU, 8 GB) and their raw files are not in this repository; the
figures above are from their logs. The ten benchmark runs are in `results/`.
