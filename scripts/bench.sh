#!/usr/bin/env bash
# Benchmark launcher: plain GRPO and VIGOR for the given seeds, several runs at once on one GPU.
# Setup and rules are frozen in the project doc "benchmark-plan-frozen-2026-11-26".
#
#   SEEDS="0 1 2" bash scripts/bench.sh 3        # 6 runs, 3 at a time
#   SEEDS="3 4"   bash scripts/bench.sh 2        # 4 runs, 2 at a time
#   add SHUTDOWN=1 in front to power the machine off when everything has finished (stops cloud billing)
#
# Safe to re-run: a run whose results file already exists is skipped. Each run logs to logs/<name>.log.
set -uo pipefail
JOBS=${1:-3}
SEEDS=${SEEDS:-"0 1 2 3 4"}
EXTRA=${SMOKE:+--smoke}
mkdir -p results logs

if [ -z "${SMOKE:-}" ]; then
  echo "Fetching the model and data once, so parallel runs do not download at the same time..."
  python - <<'PY'
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct"); AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
load_dataset("openai/gsm8k", "main", split="train"); load_dataset("openai/gsm8k", "main", split="test")
PY
fi

for s in $SEEDS; do for a in vigor uniform; do echo "$a $s"; done; done |
  xargs -P "$JOBS" -L 1 bash -c '
    name=bench_$0_s$1
    if [ -f results/$name.jsonl ]; then echo "skip $name (results file exists)"; exit 0; fi
    echo "start $name $(date +%H:%M)"
    python scripts/train_run.py --name $name --allocator $0 --seed $1 --lr 1e-5 --steps 150 --eval-every 10 \
      --eval-size 1319 '"$EXTRA"' > logs/$name.log 2>&1
    echo "done  $name $(date +%H:%M) exit=$?"'

echo "=== all runs finished: summary ==="
grep -h -A2 "^name bench_" logs/*.log | grep -v "^--"
grep -l "STOPPED EARLY\|Traceback" logs/*.log 2>/dev/null | sed "s/^/PROBLEM in /"
echo "=== end ==="
if [ -n "${SHUTDOWN:-}" ]; then echo "powering off in 1 minute"; sudo shutdown -h +1; fi
