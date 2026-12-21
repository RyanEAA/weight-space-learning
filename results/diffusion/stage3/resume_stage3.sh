#!/bin/bash
# Resume Stage 3 (Split MNIST) from the per-task checkpoints with at most 2 MPS lanes.
# Every launch waits until free disk >= 15 GB and swap used <= 4 GB.  Usage: bash results/diffusion/stage3/resume_stage3.sh
cd "$(dirname "$0")/../../.."
guard() {
  while true; do
    free_g=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
    swap_m=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
    if [ "$free_g" -ge 15 ] && [ "$(echo "$swap_m <= 4096" | bc)" = 1 ]; then break; fi
    echo "[$(date +%H:%M)] GUARD wait: free ${free_g}G swap ${swap_m}M"; sleep 120
  done
  echo "[$(date +%H:%M)] launch (free ${free_g}G swap ${swap_m}M): $*"; "$@"
}
P=.venv/bin/python; C='{"design":"lora","lr_later":3e-3,"beta":0.01}'; L=results/diffusion/stage3
laneA() {
  guard $P -m cl_diffusion.run_gen --seed 2 --method a_diff --tag _r2 --cfg '{"ratio":2.0}'
  guard $P -m cl_diffusion.run_gen --seed 2 --method a_per_task
  guard $P -m cl_diffusion.run_gen --seed 2 --method a_vae
  for s in 1 2; do guard $P -m cl_diffusion.run_replay --seed $s --source a_diff_r2; done
  for s in 0 1 2; do for src in a_per_task a_vae; do guard $P -m cl_diffusion.run_replay --seed $s --source $src; done; done
  echo LANE_A_DONE
}
laneB() {
  for s in 1 2; do
    guard $P -m cl_diffusion.run_gen --seed $s --method b_reg --tag _lora_lr3e-3 --cfg "$C"
    guard $P -m cl_diffusion.run_gen --seed $s --method b_embed_only --tag _lora_lr3e-3 --cfg "$C"
    for g in b_reg_lora_lr3e-3 b_embed_only_lora_lr3e-3; do guard $P -m cl_diffusion.run_b2 --seed $s --gen $g; done
    for g in b_reg_lora_lr3e-3 b_embed_only_lora_lr3e-3; do guard $P -m cl_diffusion.run_replay --seed $s --source $g; done
  done
  echo LANE_B_DONE
}
laneA >> $L/resume2_laneA.log 2>&1 &
laneB >> $L/resume2_laneB.log 2>&1 &
wait
$P -m cl_diffusion.summarize > $L/summarize.log 2>&1
