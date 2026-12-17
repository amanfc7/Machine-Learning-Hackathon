#!/usr/bin/env bash
# Upload the sweep code (and src/error_model.py) to ~/hackathon/final_sweep on the JupyterHub server.
cd "$(dirname "$0")/../.."
for f in experiments/final_sweep/*.py src/error_model.py; do
  python src/remote_jupyter.py put "$f" --cwd hackathon/final_sweep >/dev/null && echo "up $f"
done
