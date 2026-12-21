#!/bin/sh
# Stops the Opus driver (and its sweep / claude children) if free disk on the data volume falls below 6 GB.
while pgrep -f "scripts/ext_run_opus.py" >/dev/null; do
  free_kb=$(df -k /System/Volumes/Data | awk 'NR==2{print $4}')
  if [ "$free_kb" -lt 6291456 ]; then
    echo "$(date '+%Y-%m-%d %H:%M:%S')  disk watchdog: free ${free_kb} KB < 6 GB; stopping the Opus driver" >> results/ext_arch_datasets/stage6/driver.log
    pkill -f "scripts/ext_run_opus.py"; pkill -f "wsl.sweep results/ext_arch_datasets/stage_runs_tmp"; pkill -f "wsl.llm.mcp_server"
    exit 0
  fi
  sleep 60
done
