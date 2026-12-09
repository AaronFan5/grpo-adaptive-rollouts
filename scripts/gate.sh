#!/usr/bin/env bash
# Setup gate, version 2: one plain-GRPO run at learning rate 1e-5 for 150 steps, tested every 10 steps.
# Why these numbers: in gate v1, 5e-5 peaked near step 25-40 and collapsed by step 125, and 2e-4 collapsed by step 40.
# Usage, from the grpo-adaptive-rollouts folder with the venv active:   bash scripts/gate.sh 2>&1 | tee gate2.log
set -euo pipefail
EXTRA=${SMOKE:+--smoke}
[ -f results/gate2.jsonl ] || python scripts/train_run.py --name gate2 --lr 1e-5 --steps 150 --eval-every 10 $EXTRA
python scripts/gate_tools.py report gate2
echo "=== gate script finished ==="
