#!/usr/bin/env bash
# Run once per fresh GPU box:  bash setup.sh && source ~/.bashrc
set -euo pipefail
cd "$(dirname "$0")"

# Model weights go on the container disk, not on this (smaller, slower) volume.
export HF_HOME=/root/hf_cache
mkdir -p "$HF_HOME"

# A script cannot change its parent shell, so persist the setting for later shells.
line="export HF_HOME=$HF_HOME"
grep -qxF "$line" ~/.bashrc || echo "$line" >> ~/.bashrc

# vllm pulls in matching versions of torch and transformers.
python3 -m pip install vllm datasets pyyaml peft trl

# Record exactly what was installed, so results can be traced to versions.
mkdir -p notes
python3 -m pip freeze > notes/installed_versions.txt

echo "Done. Now run: source ~/.bashrc"
