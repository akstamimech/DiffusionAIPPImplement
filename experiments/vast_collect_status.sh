#!/bin/bash
# Progress of a running vast_collect.sh:  bash experiments/vast_collect_status.sh
cd /workspace/DiffusionAIPPImplement
CHUNKS=CMAES_beamsearch_dataset_3d_randomstart_multimodal_chunks
date
echo "chains finished: $(ls $CHUNKS/map_*_ranked_3d.pt 2>/dev/null | wc -l), in progress: $(( $(ls $CHUNKS/*.claim 2>/dev/null | wc -l) - $(ls $CHUNKS/map_*_ranked_3d.pt 2>/dev/null | wc -l) ))"
echo "collector processes running: $(pgrep -fc DataCollector_3D_randomstart_CMAESregularized)"
echo "errors in logs: $(grep -l Traceback logs/collect_*.log 2>/dev/null | wc -l)"
grep -h "round" logs/collect_*.log 2>/dev/null | tail -n 3
[ -f /workspace/DONE_COLLECTION ] && echo "DONE: $(cat /workspace/DONE_COLLECTION)"
uptime
