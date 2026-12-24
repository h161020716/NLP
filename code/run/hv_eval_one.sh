#!/bin/bash
# One fresh, single-attempt public_test episode. Run from the frozen batch directory.
set -euo pipefail
umask 077
task=$1 instance=$2 gpu=$3 slot=$4 name=$5
[[ "$instance" =~ ^[0-9]$ && "$gpu" =~ ^[0-3]$ && "$slot" =~ ^[0-7]$ && "$name" =~ ^t[0-9]{2}-i0$instance$ ]]
unset PYTHONPATH HV_SAM3_SOCKET
export PATH="$HOME/.nvm/versions/node/v24.21.0/bin:$PATH" CUDA_VISIBLE_DEVICES=0,1,2,3
export HV_TASK="$task" HV_INSTANCE="$instance" HV_RUN_GPU="$gpu" HV_RUN_DOMAIN=$((81+slot)) HV_EFFORT="${HV_EFFORT:-high}"
export HV_OPERATION_MEMORY=1 HV_HANDOFF_STATS=1 HV_FRAME_RECALL=committed
export HV_TORSO_POSTURE=1 HV_TORSO_CRUISE=1 HV_POSE_ICL=0
if [[ "$task" == picking_up_trash ]]; then export HV_POSE_ICL=1; fi
if [[ -n "${6:-}" ]]; then
    test -S "$6"
    export HV_SAM3_SOCKET="$6" HV_SAM3_CHECKPOINT=/path/to/checkpoints/sam3/sam3.pt
fi
export OMNIGIBSON_HEADLESS=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
work="$PWD-$name"
export HV_RECALL_TRACE="$work/voxels"
mkdir "$work"
cp -a code revision.txt implementation.sha256 snapshot.sha256 "$work/"
cd "$work"
sha256sum --quiet -c snapshot.sha256
printf '%s\n' "$HV_FRAME_RECALL" > recall_mode
printf '%s\n' "$HV_HANDOFF_STATS" > handoff_stats
printf '%s public_test[%s] gpu=%s slot=%s effort=%s\n' "$task" "$instance" "$gpu" "$slot" "$HV_EFFORT" > resources.txt
py=/path/to/local/env/bin/python
cores=$("$py" -B -c 'import os,sys
print(",".join(map(str, sorted(os.sched_getaffinity(0))[int(sys.argv[1])::8][:24])))' "$slot")
echo "$cores" >cores
exec taskset -c "$cores" "$py" -B -u code/dev/hv_one_explore.py "$PWD" \
    --deadline "$(date -d '+9 hours' --iso-8601=seconds)" >launch.log 2>&1
