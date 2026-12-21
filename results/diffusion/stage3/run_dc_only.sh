#!/bin/bash
# Diffusion-classifier rule on A-diff and A-per-task (Split MNIST, seeds 0-2), added 2026-12-20 at the user's request.
# Same validation procedure as B-reg (n_t in {8, 16, 32} on the same 2,000 validation inputs). Output: runs/.../dc.json
cd "$(dirname "$0")/../../.."
for g in a_diff_r2 a_per_task; do for s in 0 1 2; do
  echo "[$(date '+%m-%d %H:%M:%S')] start $g seed $s"
  .venv/bin/python -m cl_diffusion.run_b2 --dc-only --seed $s --gen $g || echo "FAILED $g seed $s"
done; done
echo DC_ONLY_DONE
