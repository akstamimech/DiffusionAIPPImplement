#!/bin/bash
# Runs on the rented machine: one flight per physical core, CPU only, stages A (expert budget), B and D.
set -e
cd /workspace/DiffusionAIPPImplement
export CUDA_VISIBLE_DEVICES=""
python -m pip install -q numpy scipy cma psutil pandas matplotlib 2>&1 | tail -n 1
python - <<'P'
import torch, numpy, scipy, cma, platform, os
print("python", platform.python_version(), "torch", torch.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__, "cma", cma.__version__, "cuda", torch.cuda.is_available())
P
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|MHz" || true
# first logical CPU of every physical core
CORES=$(python - <<'P'
import glob
seen, out = set(), []
for f in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"), key=lambda p: int(p.split("cpu")[-1].split("/")[0])):
    sib = open(f).read().strip()
    if sib not in seen:
        seen.add(sib); out.append(int(f.split("/cpu/cpu")[1].split("/")[0]))
print(",".join(map(str, out)))
P
)
echo "physical cores used: $CORES"
nohup python -u experiments/overnight.py --stages AB --tune expert --labels cmaes_expert,cmaes_200,greedy --carry-settings laptop_chosen_settings.json --cores "$CORES" --results results/vast > vast_stdout.log 2> vast_stderr.log &
echo "started pid $!"
