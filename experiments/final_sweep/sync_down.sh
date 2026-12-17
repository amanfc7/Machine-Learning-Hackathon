#!/usr/bin/env bash
# Copy every result of the final sweep from the JupyterHub server into presentation/:
#   out/<dataset>/... -> presentation/results/<dataset>/...,  out/figures -> presentation/figures
# Also copies the remote logs (presentation/results/logs/).
set -e
cd "$(dirname "$0")/../.."
python src/remote_jupyter.py sh "cd ~/hackathon/final_sweep && mkdir -p out/logs && cp -f log_*.txt out/logs/ 2>/dev/null; tar czf final_sweep_out.tgz out && ls -la final_sweep_out.tgz" --timeout 900
python src/remote_jupyter.py get hackathon/final_sweep/final_sweep_out.tgz --out /tmp/final_sweep_out.tgz --timeout 900
rm -rf /tmp/final_sweep_x && mkdir -p /tmp/final_sweep_x && tar xzf /tmp/final_sweep_out.tgz -C /tmp/final_sweep_x
mkdir -p presentation/results presentation/figures
if [ -d /tmp/final_sweep_x/out/figures ]; then rsync -a /tmp/final_sweep_x/out/figures/ presentation/figures/; fi
rsync -a --exclude figures /tmp/final_sweep_x/out/ presentation/results/
du -sh presentation/results presentation/figures
