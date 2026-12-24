# Source code

This is the code of the evaluated system. It is an overlay on the open-source agent framework [RPent](https://github.com/RLinf/RPent) (commit `2796158`), whose own files are unchanged and not copied here.

## Layout

| Path | Content |
|---|---|
| `rpent/robots/behavior/` | Agent side: tools, prompts, scene graph, stance preparation, navigation commands, experience lookup |
| `rpent/components/sim/behavior/` | Simulator side: BEHAVIOR-1K environment server, SAM 3 detections, occupancy map, A* planning, payload filter |
| `rpent/components/models/pi05_b1k/` | Server for the frozen pi0.5 policy |
| `slam/` | Simulated LiDAR and IMU, and the ROS 2 bridge to FAST-LIO2 |
| `experience/` | Statistics compiled from 200 training demonstrations per task |
| `run/` | Batch scheduler, episode runner, and the compiler of the demonstration statistics |
| `checks/` | Offline tests |

Where the parts of the report are implemented:

| Report | Code |
|---|---|
| 3.1 Closed loop and tools | `rpent/robots/behavior/unified.py`, `prompt_bundle.py` |
| 3.2 Scene graph | `rpent/robots/behavior/unified_scene.py`, `rpent/components/sim/behavior/sam3_scene.py` |
| 3.2 Map and navigation | `rpent/components/sim/behavior/slam_map.py`, `rpent/robots/behavior/primitives.py` |
| 3.2 Payload filter | `rpent/components/sim/behavior/slam_filter.py` |
| 3.3 Stance preparation | `rpent/robots/behavior/torso.py`, `unified.py` |
| 3.4 Experience | `rpent/robots/behavior/task_icl.py`, `phase_state.py`, `operation_memory.py`, `run/hv_task_icl.py` |

## Versions

BEHAVIOR-1K with OmniGibson 3.9.3, RPent `2796158`, ROS 2 Humble with FAST-LIO2, SAM 3, pi0.5 (openpi), GPT-6.2-sol through the Codex SDK.

## Set up

```bash
git clone https://github.com/RLinf/RPent && cd RPent && git checkout 2796158
cp -r <this folder>/rpent/* .
```

Then install BEHAVIOR-1K, SAM 3, and openpi from their own repositories, and build the SLAM environment with `slam/scripts/setup_env.sh` and `slam/scripts/build_ws.sh`. FAST-LIO2 goes into `slam/ws/src/`.

Absolute paths of the original machine were replaced by placeholders that start with `/path/to`. Set them in `run/` and `slam/scripts/` before running. Machine-specific proxy and key handling was removed.

## Run

`run/start.sh` starts the 80 episodes listed in `run/jobs.json` and contains the switches of the reported configuration. It expects a frozen copy of the code, with checksum files, in the batch directory (see the header of `run/hv_eval_batch.py`). One episode needs a GPU with at least 42,500 MiB of free memory next to a running SAM 3 server.

## Test without a simulator

From the RPent folder with the overlay (`numpy`, `scipy`, `opencv-python`, `pillow`, and `pydantic-ai-slim` installed):

```bash
CODE=<this folder>
export PYTHONPATH=$PWD:$CODE/run:$CODE/checks:$CODE/slam
python $CODE/checks/hv_unified_check.py
python -m unittest hv_nav_follow_check hv_phase_state_check hv_task_icl_check hv_eval_batch_check
```

The other tests in `checks/` also need the BEHAVIOR-1K robot assets (`OMNIGIBSON_DATA_PATH`).

## Not included

The pi0.5 weights and training setup, and the raw episode logs and videos.

## License

Files with an RPent header are under the Apache License 2.0 (`LICENSE`). The remaining files are provided for the assessment of the course project.
