#!/bin/bash
# Expert data collection on one rented machine instead of the cluster.
#
#   bash experiments/vast_collect.sh MAPS [PROCESSES]        e.g.  bash experiments/vast_collect.sh 1-23
#
# Runs DataCollector_3D_randomstart_CMAESregularized.py as PROCESSES independent processes (default: one per physical
# core, at most one per chain), each pinned to its own core. Every process claims the next unfinished (map, start)
# chain, so the chains are balanced over the processes; a finished chain is saved at once as
# CMAES_beamsearch_dataset_3d_randomstart_multimodal_chunks/map_XXX_start_YY_ranked_3d.pt. When all processes are done
# the chunks are combined into dataset_naip_fixedgain_<generations>gen.pt and everything is packed into
# /workspace/collection.tgz, then /workspace/DONE_COLLECTION is written.
#
# Restartable: a second launch skips finished chunks (COLLECTOR_RESUME=1) and only reruns unfinished chains.
# Collector settings come from the collector itself (fixed gain model, 50 generations, 16 rounds, 4 starts per map);
# any of them can be overridden in the environment before launching (CMA_GENERATIONS, COLLECTOR_ROUNDS, ...).
set -u
cd /workspace/DiffusionAIPPImplement
MAPS=${1:?"give the maps, e.g. 1-23"}
export CUDA_VISIBLE_DEVICES=''
export COLLECTOR_MAPS="$MAPS" COLLECTOR_RESUME=1 PYTHONIOENCODING=utf-8

pip install -q scikit-learn==1.6.1 scipy==1.13.1 cma==4.4.4 numpy==2.2.6 psutil imageio matplotlib 2>&1 | grep -v WARNING | tail -n 1
python -c 'from functions import initialize_gp; from legacy.singlemap.CMAES_classic_singlemap import dynamics_3d; from sim.metrics import compute_reconstruction_rmse; print("imports ok")' || exit 1

CORES=($(python - <<'P'
import glob
seen, out = set(), []
for f in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"), key=lambda p: int(p.split("/cpu/cpu")[1].split("/")[0])):
    sib = open(f).read().strip()
    if sib not in seen:
        seen.add(sib); out.append(int(f.split("/cpu/cpu")[1].split("/")[0]))
print(" ".join(map(str, out)))
P
))
CHAINS=$(python -c "import os; os.environ['COLLECTOR_MAPS']='$MAPS'; import re; s='$MAPS'; n=0
for p in s.split(','):
    a,_,b=p.partition('-'); n += (int(b)-int(a)+1) if b else 1
print(n*4)")
N=${2:-${#CORES[@]}}
[ "$N" -gt "$CHAINS" ] && N=$CHAINS
GEN=$(python -c "import os; print(os.environ.get('CMA_GENERATIONS', '50'))")
echo "maps $MAPS: $CHAINS chains, $N processes on ${#CORES[@]} physical cores, $GEN generations"
lscpu | grep -E "Model name|^CPU\(s\)"; free -g | head -2

CHUNKS=CMAES_beamsearch_dataset_3d_randomstart_multimodal_chunks
mkdir -p "$CHUNKS" logs
rm -f "$CHUNKS"/*.claim                                   # claims of a stopped run; finished chunks are kept
for i in $(seq 0 $((N - 1))); do
    core=${CORES[$((i % ${#CORES[@]}))]}
    COLLECTOR_SHARD=$i COLLECTOR_SHARDS=$N OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        taskset -c "$core" python -u datacollection/DataCollector_3D_randomstart_CMAESregularized.py > "logs/collect_$i.log" 2>&1 &
done
echo "started $N processes at $(date)"
wait
echo "all processes finished at $(date)"

DONE=$(ls "$CHUNKS"/map_*_ranked_3d.pt 2>/dev/null | wc -l)
echo "$DONE of $CHAINS chains saved"
python datacollection/compile_dataset_chunks.py --chunk-dir "$CHUNKS" --output "dataset_naip_fixedgain_${GEN}gen.pt" --overwrite > logs/compile.log 2>&1
tail -n 12 logs/compile.log
tar -czf /workspace/collection.tgz "$CHUNKS" "dataset_naip_fixedgain_${GEN}gen.pt" logs 2>/dev/null
date > /workspace/DONE_COLLECTION
