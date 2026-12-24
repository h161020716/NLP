# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""BEHAVIOR-1K robot extension — RobotSpec factory, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.behavior.prompt_bundle import system_prompt, user_prompt
from rpent.dashboard.events import DashboardEventSink
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import try_spawn_server, try_wait_server
from rpent.utils.config import (
    add_cuda_device_arg,
    get_memory_dir,
    get_repo_root,
    resolve_cuda_device,
)
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient

INSTANCE_MODES = ("public_test", "train", "hidden_test")

# Instructions of the 2026 challenge demonstrations (meta/tasks.jsonl), which
# are also the prompts pi0.5 is trained with.
TASK_INSTRUCTIONS = {
    "picking_up_trash": "Put the three cans of soda from the living room inside the trash can in the kitchen.",
    "hiding_Easter_eggs": "Take the three Easter eggs out of the wicker basket on the lawn in the garden, then place them on the lawn next to a single tree (choose any tree) so that all three eggs are next to the same tree and none are left in the basket.",
    "putting_shoes_on_rack": "Pick up the two gym shoes and the two sandals from the corridor floor and place them onto the hallstand (shoe rack) in the corridor, making sure they are on the rack and not on the floor. Arrange them so the two gym shoes are next to each other and the two sandals are next to each other.",
    "putting_away_toys": "Pick up all the toy figures from the floor and put them inside the toy boxes.",
    "dispose_of_glass": "Pick up the water glasses and put them into the trash can.",
    "clean_up_broken_glass": "Pick up all of the broken glass pieces and put them into the trash can.",
    "collecting_aluminum_cans": "Collect all of the soda cans and put them into the ice bucket.",
    "dispose_of_batteries": "Pick up all of the batteries and put them into the trash can.",
}


def _behavior_root() -> Path:
    """The BEHAVIOR-1K checkout that holds OmniGibson, its datasets and src/openpi."""
    root = os.environ.get("BEHAVIOR_ROOT")
    # Default layout: <BEHAVIOR-1K checkout>/src/RPent.
    return Path(root).expanduser().resolve() if root else get_repo_root().parents[1]


def get_robot_spec() -> RobotSpec:
    """Return the BEHAVIOR-1K robot identity, prompt bundle, and runner hooks."""
    return RobotSpec(
        name="behavior",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        supports_exploration=True,
        prepare_memory=_prepare_memory,
        finalize_run=_finalize_run,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
):
    """Return the BEHAVIOR-1K toolkit for the current session."""
    if os.environ.get("HV_UNIFIED_AGENT") == "1":
        if os.getenv("HV_TASK_ICL") and os.getenv("HV_ARM_HANDOFF") == "1":
            from robots.behavior.unified import ArmHandoffToolkit as BehaviorToolkit
        elif os.environ.get("HV_TASK_ICL"):
            from robots.behavior.unified import TaskIclToolkit as BehaviorToolkit
        elif os.environ.get("HV_TORSO_POSTURE") == "1":
            from robots.behavior.unified import PostureToolkit as BehaviorToolkit
        else:
            from robots.behavior.unified import UnifiedToolkit as BehaviorToolkit
        if os.getenv("HV_NAV_BODY") == "1":
            from robots.behavior.unified import BodyNavToolkit, PostureToolkit

            if not issubclass(BehaviorToolkit, PostureToolkit):
                raise ValueError("HV_NAV_BODY requires HV_TORSO_POSTURE=1 or HV_TASK_ICL.")
            BehaviorToolkit = type("BodyNavBehaviorToolkit", (BodyNavToolkit, BehaviorToolkit), {})
        if os.getenv("HV_NAV_KNOWN") == "1":
            from robots.behavior.unified import KnownNavToolkit

            BehaviorToolkit = type("KnownNavBehaviorToolkit", (KnownNavToolkit, BehaviorToolkit), {})
    else:
        if os.getenv("HV_NAV_BODY") == "1":
            raise ValueError("HV_NAV_BODY requires HV_UNIFIED_AGENT=1.")
        if os.getenv("HV_NAV_KNOWN") == "1":
            raise ValueError("HV_NAV_KNOWN requires HV_UNIFIED_AGENT=1.")
        from robots.behavior.toolkit import BehaviorToolkit
    from robots.behavior.gripper import judge_enabled

    if judge_enabled():
        from robots.behavior.unified import AgentJudge, PostureToolkit

        if not issubclass(BehaviorToolkit, PostureToolkit):
            raise ValueError("HV_AGENT_JUDGE=1 requires HV_UNIFIED_AGENT=1 with HV_TORSO_POSTURE=1 or HV_TASK_ICL.")
        BehaviorToolkit = type("AgentJudgeToolkit", (AgentJudge, BehaviorToolkit), {})

    # Exploration may write drafts into its own inbox; evaluation only reads.
    access = (
        {"memory_access": "inbox_write", "inbox_cell_tag": config.recipe_tag}
        if mode == "exploration"
        else {}
    )
    return BehaviorToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=MemoryManager(root=config.prompt_vars["memory_dir"], **access),
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        # Memory layers 2-3 keep one directory per task (user 2026-12-12).
        scene_dir=Path(config.prompt_vars["memory_dir"]) / "scene" / str(config.prompt_vars["task_name"]),
        task_name=str(config.prompt_vars["task_name"]),
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    """Register BEHAVIOR-1K CLI flags on the shared ``parser``."""
    add_cuda_device_arg(parser)
    parser.add_argument(
        "--task-name",
        default=None,
        required=not use_dashboard,
        help="BEHAVIOR-1K task name, e.g. picking_up_trash",
    )
    parser.add_argument(
        "--instance-index",
        type=int,
        default=0,
        help="Index into the instance split (public_test: 0-19)",
    )
    parser.add_argument(
        "--instance-mode",
        choices=INSTANCE_MODES,
        default="public_test",
        help="Task instance split, as in omnigibson.eval.eval --mode",
    )
    parser.add_argument(
        "--instruction",
        default=None,
        help="Task instruction; required for tasks outside the built-in table.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Episode timeout in steps (default: 1.5x the mean human demonstration)",
    )
    parser.add_argument(
        "--auto-merge-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge exploration output into layered memory (default: enabled).",
    )
    parser.add_argument(
        "--explore-attempts-per-session",
        type=int,
        default=5,
        help="Attempts per exploration session (default: 5; 0 disables limit).",
    )
    parser.add_argument(
        "--explore-sessions",
        type=int,
        default=3,
        help="Independent planner sessions per exploration run (default: 3).",
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="[protocol://]host:port of an existing env_server",
    )
    parser.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local simulator. Defaults to --cuda-device.",
    )
    parser.add_argument(
        "--am-endpoint",
        default=None,
        help="[protocol://]host:port of an existing pi0.5 server",
    )
    parser.add_argument(
        "--am-checkpoint",
        default=None,
        help="openpi checkpoint step directory, for a local pi0.5 server",
    )
    parser.add_argument(
        "--am-config",
        default="pi05_b1k_mem8",
        help="openpi training config of the checkpoint (default: pi05_b1k_mem8)",
    )
    parser.add_argument(
        "--am-python",
        default=None,
        help="Interpreter of the openpi environment (default: <BEHAVIOR_ROOT>/src/openpi/.venv/bin/python)",
    )
    parser.add_argument(
        "--am-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local pi0.5 server. Defaults to --cuda-device.",
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    """Validate final ``args`` and derive per-run identifiers."""
    if not args.task_name:
        raise ValueError("--task-name is required")
    instruction = args.instruction or TASK_INSTRUCTIONS.get(args.task_name)
    if not instruction:
        raise ValueError(f"--instruction is required for task {args.task_name!r}")

    recipe_tag = f"{args.task_name}_{args.instance_mode}_i{args.instance_index}"
    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = get_repo_root() / "logs" / f"{timestamp}_{recipe_tag}"
    output_dir = Path(output_dir).expanduser().resolve()
    # No published memory for BEHAVIOR: exploration runs fill this directory and
    # evaluation runs read whatever it holds (nothing, before any exploration).
    memory_arg = getattr(args, "memory_dir", None)
    memory_dir = (
        Path(memory_arg).expanduser().resolve()
        if memory_arg
        else get_memory_dir("behavior")
    )
    explore = bool(getattr(args, "explore", False))
    prompt_vars = {
        "task_name": args.task_name,
        "instance_index": args.instance_index,
        "instance_mode": args.instance_mode,
        "instruction": instruction,
        "recipe_tag": recipe_tag,
        "mode": "explore" if explore else "eval",
        "memory_dir": str(memory_dir),
    }
    if explore:
        prompt_vars.update(
            {
                "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
                "session_number": 1,
                "session_max": max(1, args.explore_sessions),
                "explore_attempts_per_session": args.explore_attempts_per_session,
            }
        )

    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars=prompt_vars,
        task_desc={
            "task_name": args.task_name,
            "instance_mode": args.instance_mode,
            "instance_index": args.instance_index,
        },
    )


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    """Make sure the local memory directory exists; nothing is synced from the Hub."""
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)


def _finalize_run(context: RunFinalizationContext) -> Path:
    """Write the environment verdict, the official metrics, and why the run stopped."""
    metrics = dict(context.environment_metrics)
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            "robot": context.robot_name,
            "task": dict(context.task_desc),
            "success": context.environment_success,
            "q_score": (metrics.get("q_score") or {}).get("final"),
            "steps": metrics.get("steps"),
            "max_steps": metrics.get("max_steps"),
            "metrics": metrics,
            "planner": context.planner,
            "model": context.model,
            "elapsed_s": context.elapsed_s,
            "stats": dict(context.stats),
            "finish": dict(context.finish_result) if context.finish_result else None,
            "stop_reason": context.stop_reason,
            "cancelled_reason": context.cancelled_reason,
            "agent_error": context.agent_error,
        },
    )


def _spawn_env_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the BEHAVIOR-1K env_server in the OmniGibson conda environment."""
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)
    root = _behavior_root()
    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "env")
    # Same process settings as <BEHAVIOR_ROOT>/behavior_mem/run.sh. `conda run`
    # is required: the environment's activation sets PYTHONPATH and the Kit EULA.
    env = {
        "OMNIGIBSON_HEADLESS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "16"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "16"),
    }
    if device is not None:
        env["OMNIGIBSON_GPU_ID"] = str(device)
    if "TMPDIR" not in os.environ and Path("/path/to/tmp").is_dir():
        env["TMPDIR"] = "/path/to/tmp"
    launcher = [
        os.environ.get(
            "BEHAVIOR_CONDA_BIN", str(root.parent / "miniconda3" / "bin" / "conda")
        ),
        "run",
        "--no-capture-output",
        "-n",
        os.environ.get("BEHAVIOR_CONDA_ENV", "newbehavior"),
        "python",
    ]
    local = Path(os.environ.get("BEHAVIOR_LOCAL") or "/nonexistent")
    if (local / "COPIED").exists():
        # BEHAVIOR_LOCAL, as in behavior_mem/run.sh: a local-disk copy of the conda
        # env, datasets and Kit caches. A cold start from the shared mount reads tens
        # of thousands of small files and takes 20+ minutes when the mount is busy.
        env.update(
            OMNIGIBSON_DATA_PATH=str(local / "datasets"),
            OMNIGIBSON_APPDATA_PATH=str(local / "appdata"),
            OMNI_KIT_ACCEPT_EULA="YES",
            PYTHONPATH=str(local / "env" / "opt" / "warp-first"),
            PATH=f"{local / 'env' / 'bin'}:{os.environ['PATH']}",
        )
        launcher = [str(local / "env" / "bin" / "python")]
    daemon = ProcessDaemon(
        name="env_server",
        cmd=[
            *launcher,
            "-u",
            str(get_repo_root() / "components" / "sim" / "behavior" / "env_server.py"),
            "--task-name",
            args.task_name,
            "--instance-index",
            str(args.instance_index),
            "--mode",
            args.instance_mode,
            *(["--max-steps", str(args.max_steps)] if args.max_steps else []),
            "--output-dir",
            str(output_dir),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        env_overrides=env,
        log_path=str(Path(output_dir) / "env_server.log"),
        cwd=str(root),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_vla_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the pi0.5 server in the openpi environment."""
    if args.am_endpoint is not None:
        return None, make_rpc_client(args.am_endpoint)
    if not args.am_checkpoint:
        raise ValueError(
            "--am-checkpoint is required when spawning a local pi0.5 server"
        )
    openpi_root = _behavior_root() / "src" / "openpi"
    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "am")
    env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}  # the GPU may be shared
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(device)
    daemon = ProcessDaemon(
        name="vla_server",
        cmd=[
            args.am_python or str(openpi_root / ".venv" / "bin" / "python"),
            "-u",
            str(get_repo_root() / "components" / "models" / "pi05_b1k" / "server.py"),
            "--config",
            args.am_config,
            "--checkpoint",
            args.am_checkpoint,
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        env_overrides=env,
        log_path=str(Path(output_dir) / "vla_server.log"),
        cwd=str(openpi_root),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Initialize the env and pi0.5 servers, or only ``components`` when given."""
    from components.models.pi05_b1k.client import Pi05B1KClient
    from robots.behavior.env_client import BehaviorEnvClient

    starters = {
        "env": lambda: _spawn_env_server(args, output_dir),
        "vla": lambda: _spawn_vla_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env_client": BehaviorEnvClient(
                rpc,
                expected_meta={
                    "task_name": args.task_name,
                    "instance_index": args.instance_index,
                    "mode": args.instance_mode,
                },
            ),
            "instruction": args.instruction or TASK_INSTRUCTIONS[args.task_name],
        },
        "vla": lambda rpc: {"vla_client": Pi05B1KClient(rpc)},
    }
    # Isaac Sim start plus scene load takes minutes; so does reading the checkpoint.
    timeouts = {"env": 1800.0, "vla": 900.0}
    selected = set(starters) if components is None else components
    unknown = selected.difference(starters)
    if unknown:
        raise ValueError(f"unknown BEHAVIOR runtime components: {sorted(unknown)}")

    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    owned_daemons: dict[str, ProcessDaemon] = {}
    for component, starter in starters.items():
        if component in selected:
            pending[component] = try_spawn_server(
                owned_daemons, dashboard_events, component, starter
            )

    runtime_kwargs: dict[str, Any] = {}
    for component, (daemon, rpc) in pending.items():
        runtime_kwargs.update(
            try_wait_server(
                owned_daemons,
                dashboard_events,
                component,
                rpc,
                daemon,
                timeouts[component],
                post_fn=partial(connectors[component], rpc),
            )
        )
    return list(owned_daemons.values()), runtime_kwargs
