#!/bin/bash
# Run HarnessVLA (RPent planner + BEHAVIOR tools) on one task instance.
# Usage: hv_run.sh <output-dir> [extra rpent args]. Attaches to servers on HV_ENV_PORT/HV_AM_PORT when HV_ATTACH=1,
# otherwise RPent starts the simulator (GPU $HV_ENV_GPU) and the pi0.5 server (GPU $HV_AM_GPU) itself.
set -euo pipefail
N=/path/to/workspace
OUT=$1; shift
# Model provider: HV_CODEX=home (default) uses the login in ~/.codex; HV_CODEX=env uses CODEX_BASE_URL and CODEX_API_KEY
# from the environment. Machine-specific proxy and key handling was removed from this release.
HV_CODEX="${HV_CODEX:-home}"
if [ "${HV_ATTACH:-0}" = 1 ]; then
    SERVERS=(--env-endpoint "http://127.0.0.1:${HV_ENV_PORT:-18101}" --am-endpoint "http://127.0.0.1:${HV_AM_PORT:-18102}")
else
    SERVERS=(--env-cuda-device "${HV_ENV_GPU:-3}" --am-cuda-device "${HV_AM_GPU:-5}"
        --am-checkpoint "${HV_CHECKPOINT:-/path/to/workspace/outputs/checkpoints/pi05_b1k_scene8/b1k-1012-202816-s8-8x8/29999}")
fi
# Every model response re-sends the whole conversation, and each action adds three camera images to
# it, so the wait per response grows with the episode (5-10 minutes at 280k tokens). Past this many
# tokens Codex replaces the history with its own summary (user decision 2026-12-05).
# Raised from 80000 to 250000 by user decision 2026-12-18: the model window is 500k and 80000 compacted
# 1 to 3 times per episode, losing what had been tried. Set HV_COMPACT=80000 to reproduce h80.
export CODEX_AUTO_COMPACT_TOKEN_LIMIT="${HV_COMPACT:-250000}"
# Start the simulator from the local-disk copy when there is one (see behavior_mem/run.sh).
export BEHAVIOR_LOCAL="${BEHAVIOR_LOCAL:-/path/to/local}"
# HV_RPENT names the RPent directory whose robots/ and memory/ are used (default: the shared clone); the
# planner environment is always the shared clone's.
export RPENT_REPO_ROOT="${HV_RPENT:-$N/src/RPent}"
cd "$RPENT_REPO_ROOT"
# A clean Codex home for the planner: ~/.codex has the user's own plugins, whose hooks ran inside the planner's
# sessions (user 12/6: turn them off).
export CODEX_HOME="${HV_CODEX_HOME:-/path/to/tmp/hvr/codex-home}"
# The probe (hv_run.sh --check-llm: the same environment, one minimal request) gets its own home: it attaches no
# MCP server, and the tool-timeout entry below is only valid together with RPent's server URL.
[ "$OUT" = --check-llm ] && export CODEX_HOME="$CODEX_HOME-check"
mkdir -p "$CODEX_HOME"
if [ "$HV_CODEX" = home ]; then
    # The login is linked, not copied: Codex writes a refreshed token through the link (checked 12/7 with a dummy
    # login) and takes the same lock files as the user's own Codex. Only the provider part of the config is taken.
    for f in auth.json auth.json.lock auth.lock; do ln -sfn "$HOME/.codex/$f" "$CODEX_HOME/$f"; done
    awk '/^\[/ {keep = ($0 ~ /^\[model_providers\./)} keep || /^model_provider *=/' "$HOME/.codex/config.toml" > "$CODEX_HOME/config.toml"
else
    : > "$CODEX_HOME/config.toml"
fi
if [ "$OUT" = --check-llm ]; then
    exec $N/src/RPent/.venv/bin/rpent-check-llm --planner codex --model "${HV_MODEL:-gpt-6.2-sol}" "$@"
fi
# The unified planner gets observations through RPent. Raw simulator traces contain evaluator-only IDs.
if [ "${HV_UNIFIED_AGENT:-0}" = 1 ]; then
    printf '\n[features]\nshell_tool = false\n' >> "$CODEX_HOME/config.toml"
fi
# Codex gives a tool call 300 s by default. In office_cubicles_right a 640-step pi05_skill call takes 100-270 s and
# more (12/7: 40 of them timed out; the simulator kept stepping and every call queued behind it timed out too).
printf '\n[mcp_servers.rpent]\ntool_timeout_sec = %s\n' "${HV_TOOL_TIMEOUT:-1800}" >> "$CODEX_HOME/config.toml"
# Planner: Codex with GPT-6.2 Sol at xhigh (user decision 2026-12-04). The paper's Codex row gave the
# planner an unrestricted shell; on this shared server its shell is read-only and it acts through the
# RPent tools. Only the simulator's step limit ends an episode, so RPent's own caps (default 100 tool
# calls, 1200 s) are set out of reach.
exec $N/src/RPent/.venv/bin/rpent --robot behavior --planner codex --model "${HV_MODEL:-gpt-6.2-sol}" \
    --reasoning-effort "${HV_EFFORT:-xhigh}" --codex-sandbox "${HV_SANDBOX:-read-only}" \
    --max-turns 100000 --planner-timeout-s "${HV_PLANNER_TIMEOUT:-604800}" \
    --task-name "${HV_TASK:-picking_up_trash}" --instance-index "${HV_INSTANCE:-0}" \
    --output-dir "$OUT" "${SERVERS[@]}" "$@"
