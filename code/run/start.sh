#!/bin/bash
# Start the scheduler detached. v2ap-q7QkeT (v2a+): 80 episodes, public_test 0-9 of the 8 tasks; v2a's 13 switches plus
# HV_NO_LOOP=1 HV_MAP_CELLS=1600 HV_FG_RANGE=1 (and HV_MAX_LOAD=200 as in nl1); 60k mem8, code a83b5a72e.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
for key in ${!HV_@}; do unset "$key"; done
unset PYTHONPATH
export HV_AGENT_JUDGE=1 HV_TASK_ICL=/path/to/experience HV_SAM3_REJECT_LOG=1 HV_TORSO_POSTURE=1 HV_NAV_BODY=1 HV_NAV_BOLD=1 HV_NAV_KNOWN=1 HV_ARM_KEEP_WRIST=1 HV_OWN_RECIPE=1 HV_BASE_FRAME=1 HV_COMPACT=80000 HV_EFFORT=medium HV_NAV_SPEED=1.5 HV_FG_RANGE=1 HV_MAP_CELLS=1600 HV_MAX_LOAD=200 HV_NO_LOOP=1
export PYTHONDONTWRITEBYTECODE=1 OMNIGIBSON_HEADLESS=1
export PATH="$HOME/.nvm/versions/node/v24.21.0/bin:$PATH"
sha256sum "$HV_TASK_ICL"/* > logs/books.sha256
env | grep '^HV_' | sort > logs/batch.env
nohup setsid /path/to/local/env/bin/python -B -u hv_eval_batch.py </dev/null >>batch.log 2>&1 &
echo "$!" > batch.pid; echo "scheduler pid $!"
