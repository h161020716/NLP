"""Run one BEHAVIOR exploration with one Codex session, SLAM and pi0.5.

Run with the behavior interpreter on the GPU host. The run directory must contain
code/{dev,RPent} on local SSD. Only run-owned process groups are stopped.
"""
import argparse
import collections
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/path/to/workspace")
LOCAL = Path("/path/to/local")
LIO = ROOT / "src/LioSlam"
CKPT = ROOT / "src/openpi/outputs/checkpoints/pi05_b1k_mem8/b1k-1218-1623-mem8-60k-4x8/59999"
TASK = os.getenv("HV_TASK", "picking_up_trash")
INSTANCE = int(os.getenv("HV_INSTANCE", "10"))
EFFORT = os.getenv("HV_EFFORT", "xhigh")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def free_gpu():
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=20,
    )
    return {i: (m, u) for i, m, u in (map(int, row.split(",")) for row in lines.splitlines())}


def health(work):
    avail = next(row for row in Path("/proc/meminfo").read_text().splitlines() if row.startswith("MemAvailable:"))
    procs = subprocess.check_output(["ps", "-eo", "pcpu,comm,args"], text=True, timeout=15).splitlines()[1:]
    ofs = sum(float(r.split()[0]) for r in procs if r.split()[1] == "orangefs")
    sims = sum("env_server.py --task-name" in r and "python" in r.split()[1] for r in procs)
    data = dict(time=now(), load=os.getloadavg()[0], available_gib=int(avail.split()[1]) // 2**20,
                ofs_cpu=round(ofs), simulators=sims, ssd_gib=shutil.disk_usage(work).free // 2**30,
                root_mib=shutil.disk_usage("/").free // 2**20, gpu=free_gpu())
    with (work / "health.jsonl").open("a") as f:
        print(json.dumps(data), file=f)
    return data


def healthy(d):
    # HV_MAX_LOAD: the load average counts each simulator's ~1,000 threads, not CPU demand (256 cores).
    return (d["available_gib"] > 200 and d["load"] < float(os.getenv("HV_MAX_LOAD", 130)) and d["ofs_cpu"] < 1100
            and d["simulators"] < 10 and d["root_mib"] > 2048 and d["ssd_gib"] > 25)


def audit(publish):
    def rows(name):
        path = publish / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    steps = json.loads((publish / "states.json").read_text())["steps"]
    actions = [(s.get("command") or {}, s.get("result") or {}) for s in steps]
    scan = [r for c, r in actions if c.get("action") == "initial_scan"]
    nav = [r for _, r in actions if r.get("navigation") == "slam"]
    vla = [r for c, r in actions if c.get("action") in ("pi05_skill", "pi05_arm")]
    slam, reads = rows("slam.jsonl"), rows("graph_reads.jsonl")
    barriers = [r for r in reads if r.get("action")]
    opening = [r for r in barriers if r["action"] == "initial_scan"]
    expected = [((s.get("command") or {}).get("action", "initial"), s["state"]["step"]) for s in steps]
    synced = ([(r["action"], r["through"]) for r in barriers] == expected
              and all(r["through"] == r["step"] for r in reads))
    sq = [sum((r["pose"][i] - r["gt"][i])**2 for i in (0, 1)) for r in slam if r["tracking"]]
    return dict(frames=len(slam), tracked=len(sq), rmse_cm=round(100 * (sum(sq) / len(sq))**0.5, 2) if sq else None,
                scan_views=len(scan), scan_steps=scan[-1]["step"] if scan else 0,
                scan_ready=len(opening) == 6 and all(r["step"] == r["through"] for r in opening),
                scan_wait_s=round(sum(r["waited_s"] for r in opening), 2), synchronized=synced,
                bev_moves=sum(c.get("action") == "navigate_bev" and bool(r.get("plans")) for c, r in actions),
                memory_wait_s=round(sum(r["waited_s"] for r in barriers), 2),
                reads=len(reads), hits=sum(bool(r["ids"]) for r in reads), nav=len(nav),
                plans=sum(r["plans"] for r in nav), vla_calls=len(vla),
                vla_steps=sum(r.get("steps_applied", 0) for r in vla))


def publish_unified(session, publish, status, work):
    """Verify the graph commit for every recorded physical action, including the last one."""
    scene = session / "scene"
    for src in [scene / "commits.jsonl", scene / "live.json", scene / "postures.jsonl",
                work / "sim/torso.jsonl", *scene.glob("bev-*.png")]:
        if src.exists():
            shutil.copyfile(src, publish / src.name)
    required = ("live.json", "commits.jsonl", "states.json")
    if not all((publish / name).exists() for name in required):
        return False
    live = json.loads((publish / "live.json").read_text())
    save(publish / "scene_graph.json", {k: live[k] for k in ("through", "terms", "nodes", "progress")})
    layout = [n for n in live["nodes"] if n["persistent"] and n["status"] == "confirmed"]
    memory = work / "memory/scene" / TASK
    memory.mkdir(parents=True, exist_ok=True)
    save(memory / "agent_layout.json", dict(nodes=layout))
    save(memory / "layout_observations.json", {n["id"]: live["evidence"][n["id"]] for n in layout})
    steps = json.loads((publish / "states.json").read_text())["steps"]
    commits = [json.loads(s) for s in (publish / "commits.jsonl").read_text().splitlines()]
    expected = [s["state"]["step"] for s in steps]
    actions = [((s.get("command") or {}).get("action"), s.get("result") or {}) for s in steps]
    # HV_AGENT_JUDGE: a frame needs no commit when one of the Agent's own hand steps came straight after it.
    chained = {i for i, (a, _) in enumerate(actions[1:]) if a in ("move_to", "move_delta", "set_gripper")}
    records = [c["record"] for c in commits]
    synced = (bool(expected) and records == sorted(set(records)) and set(range(len(steps))) - set(records) <= chained
              and all(r < len(steps) and c["through"] == expected[r] for r, c in zip(records, commits))
              and live["through"] == expected[-1] == status.get("steps"))
    opening = [r["sector"] for a, r in actions if a == "rotate" and r.get("opening")]
    legs = [r for a, r in actions if a == "navigate_bev" and r.get("plans")]
    vla = [r for a, r in actions if a == "manipulate"]
    flow = dict(synchronized=synced, commits=len(commits), through=live["through"],
                scan_ready=opening == list(range(1, 13)), scan_views=len(opening), bev_moves=len(legs),
                navigation_reviews=sum(r.get("reason") == "review" for _, r in actions),
                vla_calls=len(vla), vla_steps=sum(r.get("steps_applied", 0) for r in vla))
    save(publish / "flow.json", flow)
    return bool(synced and flow["scan_ready"] and legs and flow["vla_steps"])


def report(work, publish, status):
    """Publish the episode outcome and the independent synchronization checks."""
    lines = [
        f"# {TASK} · 单次探索",
        "",
        f"阶段 `{status['stage']}`，更新于 {status['updated']}。",
        "",
        "统一 Agent 使用同一 Codex 会话维护场景图、选择 SLAM 导航点并调用 π0.5。"
        f"使用 public_test 下标 {INSTANCE}、seed 0 和 {EFFORT} 推理强度，关闭 ObjectMemory。"
        if status.get("unified") else
        f"使用 public_test 下标 {INSTANCE}、仿真 seed 0、独立的 mem8 π0.5 服务和空记忆目录。"
        "只探索一次，开启 SLAM 和第二层记忆 Agent，关闭 ObjectMemory。任务 Agent 只读图，规则基线使用同一组关键帧。"
        "初始位姿和分割来自仿真，后续导航用 FAST-LIO2、RTAB-Map 和传感器占据栅格。",
        "",
    ]
    if status.get("pose_icl"):
        lines.extend(["统一 Agent 使用训练示范 208、394 和抓取姿态分布，自主选择操作站位与朝向。", ""])
    if status.get("perception") == "sam3":
        lines.extend(["场景图和持物过滤共用 SAM 3 视觉证据。导航坐标原点在起始底盘，未启用仿真实例分割。", ""])
    if "success" in status:
        verdict = {True: "成功", False: "未成功"}.get(status["success"], "未知")
        lines.append(f"任务{verdict}，Q 分数 {status['q_score']}，使用 {status['steps']} / {status['max_steps']} 步。")
    for key in ("error", "agent_error", "stop_reason"):
        if status.get(key):
            lines.append(f"- {key}  {str(status[key])[:350]}")
    if (publish / "states.json").exists():
        steps = json.loads((publish / "states.json").read_text())["steps"]
        actions = collections.Counter(s["command"].get("action", "?") for s in steps if s.get("command"))
        lines.extend(["", "机器人动作与状态更新", "", " · ".join(f"{a} × {n}" for a, n in actions.items())])
    if (publish / "scene_graph.json").exists():
        nodes = json.loads((publish / "scene_graph.json").read_text())["nodes"]
        labels = collections.Counter(n["label"] for n in nodes)
        lines.extend(["", f"全轨迹处理后的图共 {len(nodes)} 个节点，其中 {sum(n['persistent'] for n in nodes)} 个标为跨轮保留。",
                      "", " · ".join(f"{label} × {n}" for label, n in labels.most_common())])
    if status.get("unified") and (publish / "flow.json").exists():
        flow = json.loads((publish / "flow.json").read_text())
        lines.extend(["", f"环视 {flow['scan_views']} 次，场景图提交 {flow['commits']} 次，处理到第 {flow['through']} 步。"
                      f"逐次同步核对 {flow['synchronized']}。BEV 选点 {flow['bev_moves']} 次，"
                      f"途中暂停 {flow['navigation_reviews']} 次，π0.5 实际执行 {flow['vla_steps']} 步。"])
    elif (publish / "flow.json").exists():
        flow = json.loads((publish / "flow.json").read_text())
        lines.extend(["", "## 调用记录", "",
                      f"定位有效 {flow['tracked']} / {flow['frames']} 步，平面位置均方根误差 {flow['rmse_cm']} cm。"
                      f"场景图读取与同步共 {flow['reads']} 次，返回非空结果 {flow['hits']} 次。"
                      f"SLAM 导航 {flow['nav']} 次，规划 {flow['plans']} 次，π0.5 实际执行 {flow['vla_steps']} 步。"])
        if flow.get("scan_views"):
            outcome = "场景图已同步" if flow["scan_ready"] else "场景图未同步"
            lines.extend(["", f"开局环视 {flow['scan_views']} 个方向，占用 {flow['scan_steps']} 步，"
                          f"等待建图 {flow['scan_wait_s']} 秒，{outcome}。"
                          f"BEV 导航 {flow['bev_moves']} 次，全程等待记忆 {flow['memory_wait_s']} 秒，"
                          f"所有动作末帧与场景图一致的检查结果为 {flow['synchronized']}。"])
        if flow["reads"]:
            last = json.loads((publish / "graph_reads.jsonl").read_text().splitlines()[-1])
            lines.extend(["", f"最后一次在线查图发生在第 {last['step']} 步，当时图处理至第 {last['through']} 步。"])
    if (publish / "comparison.json").exists():
        c = json.loads((publish / "comparison.json").read_text())
        stats = c["stats"]
        lines.extend(["", "## 相同关键帧上的建图结果", "",
                      f"状态 `{c['status']}`，处理 {c['blocks']} 组，采用 {stats.get('keyframes', 0)} 帧，"
                      f"导航时本地确认无变化 {stats.get('known_navigation', 0)} 次，"
                      f"无效输出或请求失败 {stats.get('invalid', 0)} 次。", "",
                      "| 方法 | 节点 | 覆盖 / 可见物体 | 漏掉 | 被拆分的物体 | 误合并的节点 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for k, title in (("rule", "规则"), ("agent", "记忆 Agent")):
            s = c[k]
            lines.append(f"| {title} | {s['nodes']} | {s['covered']} / {s['visible']} | {len(s['missing'])} "
                         f"| {len(s['split'])} | {len(s['merged'])} |")
        lines.extend(["", "分母为选中帧里符合词表和像素阈值的真值物体。未入选帧与图外物体不计入分母。"
                      "同一物体出现在多个节点计一次拆分，一个节点含多个物体计一次误合并。",
                      "", f"Agent 区域名与真值匹配 {c['agent']['region_correct']} / {c['agent']['region_total']}，"
                      "只统计能确定单一真值物体及房间的节点，未填区域按错误计。规则对照本身不命名区域。",
                      "", f"模型调用 {stats.get('calls', 0)} 次，耗时合计 {stats.get('seconds', 0)} 秒，"
                      f"输入 {stats.get('input_tokens', 0)} tokens，输出 {stats.get('output_tokens', 0)} tokens。"])
    links = [f"[{title}]({name})" for title, name in (("在线分析", "FINDINGS.md"), ("按动作回放", "REPLAY.html"),
             ("三路相机录像", "episode.mp4"), ("环境评分", "result.json")) if (publish / name).exists()]
    if links:
        lines[2:2] = ["　".join(links), ""]
    lines.extend(["", "原始观测、视频与日志保存在服务器目录", "", f"`{work}`", ""])
    tmp = publish / "report.tmp"
    tmp.write_text("\n".join(lines))
    tmp.replace(publish / "REPORT.md")


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    if proc.stdin:
        proc.stdin.close()
        try:
            proc.wait(timeout=24)
            return
        except subprocess.TimeoutExpired:
            pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if proc.poll() is not None:
            return
        os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            continue


def run(work, deadline, *, unified=True):
    os.umask(0o077)
    code = work / "code"
    dev, rp = code / "dev", code / "RPent"
    publish = ROOT / "outputs/behavior_mem/harness" / work.name
    probe = os.getenv("HV_HANDOFF_PROBE")
    if probe:
        if not unified or probe not in ("arm", "carry"):
            raise ValueError("Expected a unified arm or carry probe.")
        publish = work / "summary"
    publish.mkdir(parents=True, exist_ok=False)
    sim_dir = work / "sim"
    sim_dir.mkdir()
    (work / "tmp").mkdir(exist_ok=True)
    ep = port()
    vp = port()
    while vp == ep:
        vp = port()
    base = dict(os.environ, HV_RPENT=str(rp), BEHAVIOR_ROOT=str(ROOT), HV_MEMORY_LAYERS="2", HV_NAV="slam",
                HV_ENV_WRAPPER="components.sim.behavior.slam_wrapper.SlamRGBDSeg224Wrapper", HV_SCENE_TRACE="1",
                HV_TOOL_TIMEOUT="5400",
                LIOSLAM_ADDRESS=f"ipc://{work}/lio.sock",
                LIOSLAM_FASTLIO_CONFIG=str(Path(__file__).with_name("hv_fastlio.yaml")),
                LIOSLAM_CAMERA="1", ROS_DOMAIN_ID=os.getenv("HV_RUN_DOMAIN", "101"), ROS_LOCALHOST_ONLY="1",
                OMNIGIBSON_HEADLESS="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(work / "tmp"),
                OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="2",
                NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    if base.get("HV_NAV2") == "1":
        base["HV_NAV2_ADDRESS"] = f"ipc://{work}/nav2.sock"
    base["HV_UNIFIED_AGENT"] = "1" if unified else "0"
    own_sam = unified and not base.get("HV_SAM3_SOCKET")
    if unified:
        base["HV_ENV_WRAPPER"] = "components.sim.behavior.slam_wrapper.SlamSam3Wrapper"
        if own_sam:
            base["HV_SAM3_SOCKET"] = str(work / "sam3.sock")
        base.pop("HV_AGENT_GRAPH", None)
        base.pop("HV_INITIAL_SCAN", None)
    else:
        if base.get("HV_SAM3_SOCKET"):
            raise ValueError("The historical dual-agent comparison requires simulator segmentation")
        base.update(HV_AGENT_GRAPH=str(work / "compare/live.json"), HV_INITIAL_SCAN="1")
    status = dict(task=TASK, instance=INSTANCE, split="public_test", seed=0, layers="2", attempts=1, unified=unified,
                  started=now(), deadline=deadline.isoformat(), checkpoint=str(CKPT), work=str(work), pids={})
    status.update(navigation="SLAM BEV", perception="sam3" if unified else "legacy_simulator",
                  effort=EFFORT, handoff_stats=base.get("HV_HANDOFF_STATS") == "1",
                  operation_memory=unified and base.get("HV_OPERATION_MEMORY", "1") == "1",
                  frame_recall=base.get("HV_FRAME_RECALL", "committed"),
                  pose_icl=unified and base.get("HV_POSE_ICL") == "1",
                  memory="unified" if unified else "synchronous agent",
                  object_memory=False)
    if base.get("HV_TORSO_TRACE") == "1" or base.get("HV_TORSO_POSTURE") == "1":
        manual = bool(base.get("HV_TASK_ICL")) and base.get("HV_ARM_HANDOFF") == "1"
        status.update(torso_posture=base.get("HV_TORSO_POSTURE") == "1", torso_trace=True,
                      arm_handoff=manual, thin_grip=base.get("HV_THIN_GRIP") == "1",
                      payload_origin=base.get("HV_PAYLOAD_ORIGIN") == "1",
                      torso_cruise=base.get("HV_TORSO_POSTURE") == "1" and not manual
                      and base.get("HV_TORSO_CRUISE", "1") == "1")
    sim = vla = planner = comparison = bridge = sam = nav2 = None
    cutoff = deadline.timestamp()
    active = []
    last_health = 0

    def stage(name):
        status.update(stage=name, updated=now())
        print(now(), name, flush=True)
        save(work / "status.json", status)
        save(publish / "status.json", status)
        if not probe:
            report(work, publish, status)

    def launch(name, args, env, cwd, pipe=False):
        with (work / f"{name}.log").open("w") as log:
            p = subprocess.Popen(args, cwd=cwd, env=env, start_new_session=True,
                                 stdin=subprocess.PIPE if pipe else subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT)
        status["pids"][name] = p.pid
        print(now(), name, p.pid, flush=True)
        return p

    def check():
        nonlocal last_health
        if (work / "STOP").exists() or time.time() >= cutoff:
            raise RuntimeError("STOP or time limit")
        if (work / "sync_failed").exists():
            raise RuntimeError((work / "sync_failed").read_text())
        if time.time() - last_health > 30:
            d = health(work)
            last_health = time.time()
            if (d["load"] > float(os.getenv("HV_MAX_LOAD", 175)) or d["ofs_cpu"] > 1500 or d["available_gib"] < 150 or d["ssd_gib"] < 15
                    or d["root_mib"] < 1400 or any(d["gpu"][g][0] < 6000 for g in active)):
                raise RuntimeError(f"resource guard: {d}")
        for p in (sim, vla, bridge, comparison, sam, nav2):
            if p is not None and p.poll() is not None:
                raise RuntimeError(f"service {p.pid} exited {p.returncode}")

    def ready(port, name, limit):
        end = time.time() + limit
        while time.time() < end:
            check()
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=2):
                    return
            except OSError:
                time.sleep(5)
        raise TimeoutError(f"{name} startup timeout")

    try:
        if unified:
            address = Path(base["HV_SAM3_SOCKET"])
            if own_sam:
                interpreter = Path(base.get("HV_SAM3_PYTHON", ROOT.parent / "miniconda3/envs/sam3/bin/python"))
                checkpoint = Path(base.get("HV_SAM3_CHECKPOINT", ROOT.parent / "checkpoints/sam3/sam3.pt"))
                for path in (interpreter, checkpoint):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                if address.exists():
                    raise FileExistsError(address)
                status["sam3_checkpoint"] = str(checkpoint)
            elif not address.is_socket():
                raise FileNotFoundError(address)
            else:
                status.update(sam3_shared=True, sam3_socket=str(address),
                              sam3_checkpoint=base.get("HV_SAM3_CHECKPOINT"))
        stage("waiting_for_headroom")
        limit = min(time.time() + 5400, cutoff - 3600)
        while time.time() < limit:
            if (work / "STOP").exists():
                raise RuntimeError("STOP before launch")
            d = health(work)
            candidates = sorted((g for g, (free, util) in d["gpu"].items() if free >= 21000 and util < 45),
                                key=lambda g: d["gpu"][g][0], reverse=True)
            # Reserve 19.5 GiB for the simulator and 22,500 MiB for policy startup, plus a private SAM 3 if needed.
            if "HV_RUN_GPU" in base:
                slot = int(base["HV_RUN_GPU"])
                required = 42500 if unified and not own_sam else 62000
                if healthy(d) and slot in candidates and d["gpu"][slot][0] >= required:
                    vg = sg = gpu = slot
                    break
            elif healthy(d) and len(candidates) >= 2 + int(own_sam) and d["gpu"][candidates[0]][0] >= 25000:
                vg, sg = candidates[:2]
                if own_sam:
                    gpu = candidates[2]
                break
            time.sleep(60)
        else:
            raise RuntimeError("insufficient resource headroom")
        status.update(sim_gpu=sg, vla_gpu=vg, env_port=ep, vla_port=vp)
        if own_sam:
            active.append(gpu)
            status["sam3_gpu"] = gpu
            stage("starting_sam3")
            sam_env = dict(base, CUDA_VISIBLE_DEVICES=str(gpu))
            sam_env.pop("PYTHONPATH", None)
            sam = launch("sam3", [interpreter, "-u", dev / "hv_sam3.py", "--socket", address,
                                  "--checkpoint", checkpoint], sam_env, work)
            for _ in range(600):
                check()
                if address.is_socket():
                    break
                time.sleep(1)
            else:
                raise TimeoutError("SAM 3 startup timeout")
        stage("starting_slam")
        (work / "ros").mkdir()
        # HV_NO_LOOP=1: FAST-LIO2 odometry alone; RTAB-Map's accepted loop closures moved the SLAM pose by >= 2 m.
        bridge = launch("bridge", ["bash", "-ec", """
            source "$1/scripts/ros_env.sh"
            export ROS_HOME="$2/ros" ROS_LOG_DIR="$2/ros/log"
            mkdir -p "$ROS_LOG_DIR"
            exec python -u "$1/ros/bridge.py" --address "$LIOSLAM_ADDRESS" --out "$2/ros" $3
        """, "lioslam", LIO, work, "" if base.get("HV_NO_LOOP") == "1" else "--rtabmap"], base, work)
        for _ in range(90):
            check()
            if (work / "lio.sock").is_socket():
                break
            time.sleep(1)
        else:
            raise RuntimeError("SLAM bridge did not start")
        if base.get("HV_NAV2") == "1":
            # Nav2 drives the legs of our routes (HV_NAV2=1). Its own ROS domain: RTAB-Map owns /map on the SLAM one.
            status["nav2"] = True
            stage("starting_nav2")
            (work / "nav2").mkdir()
            nav2 = launch("nav2", ["bash", "-ec", """
                source /path/to/miniconda3/etc/profile.d/conda.sh
                conda activate /path/to/tmp/nav2/env
                export ROS_HOME="$2" ROS_LOG_DIR="$2/log"
                mkdir -p "$ROS_LOG_DIR"
                exec python -u "$1/nav2_side.py" --address "$HV_NAV2_ADDRESS" --out "$2"
            """, "nav2", rp / "components/sim/behavior", work / "nav2"],
                dict(base, ROS_DOMAIN_ID=str(int(base["ROS_DOMAIN_ID"]) - 40)), work)
            for _ in range(180):
                check()
                if (work / "nav2.sock").is_socket():
                    break
                time.sleep(1)
            else:
                raise RuntimeError("Nav2 did not start")
        active.append(sg)
        se = dict(base, OMNIGIBSON_GPU_ID=str(sg), OMNIGIBSON_DATA_PATH=str(LOCAL / "datasets"),
                  OMNIGIBSON_APPDATA_PATH=str(LOCAL / "appdata"), OMNI_KIT_ACCEPT_EULA="YES",
                  PYTHONPATH=f"{LOCAL}/env/opt/warp-first:{LIO}", PATH=f"{LOCAL}/env/bin:{os.environ['PATH']}")
        sim = launch("sim", [LOCAL / "env/bin/python", "-u", rp / "components/sim/behavior/env_server.py",
                             "--task-name", TASK, "--instance-index", str(INSTANCE), "--mode", "public_test",
                             "--output-dir", sim_dir, "--transport", "http", "--host", "127.0.0.1",
                             "--port", str(ep), "--parent-watch"], se, ROOT, True)
        stage("starting_simulator")
        ready(ep, "simulator", 1500)
        d = health(work)
        if not healthy(d) or d["gpu"][vg][0] < 22500:
            raise RuntimeError("insufficient headroom for a private policy server")
        active.append(vg)
        ve = dict(base, CUDA_VISIBLE_DEVICES=str(vg), XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.22")
        vla = launch("vla", [ROOT / "src/openpi/.venv/bin/python", "-u", rp / "components/models/pi05_b1k/server.py",
                             "--config", "pi05_b1k_mem8", "--checkpoint", CKPT, "--transport", "http",
                             "--host", "127.0.0.1", "--port", str(vp), "--parent-watch"], ve, ROOT / "src/openpi", True)
        stage("starting_policy")
        ready(vp, "policy", 1100)
        pe = dict(base, PYTHONPATH=str(rp), HV_ATTACH="1", HV_ENV_PORT=str(ep), HV_AM_PORT=str(vp),
                  HV_TASK=TASK, HV_INSTANCE=str(INSTANCE),
                  HV_CODEX=os.getenv("HV_CODEX", "home"), HV_CODEX_HOME=str(work / "task-codex"),
                  HV_MODEL=os.getenv("HV_MODEL", "gpt-6.2-sol"), HV_EFFORT=EFFORT,
                  HV_PLANNER_TIMEOUT=str(max(60, int(cutoff - time.time() - 300))))
        if probe:
            status.update(probe=probe, variant=base["HV_HANDOFF_VARIANT"])
            planner = launch("probe", [ROOT / "src/RPent/.venv/bin/python", "-u", dev / "hv_handoff_probe.py",
                                       work], pe, rp)
            stage("segment_probe")
        else:
            planner = launch("planner", ["bash", dev / "hv_run.sh", work / "run", "--explore", "--explore-sessions", "1",
                                         "--explore-attempts-per-session", "1", "--no-auto-merge-memory",
                                         "--memory-dir", work / "memory"], pe, rp)
            stage("exploring")
        while planner.poll() is None:
            check()
            if not unified and comparison is None and (sim_dir / "trace/r001.jsonl").exists():
                comparison = launch("compare", [sys.executable, "-u", dev / "hv_compare_scene.py", work,
                                    "--deadline", str(int(cutoff - 90))], base, rp)
                stage("exploring_and_comparing")
            time.sleep(10)
        status["planner_exit"] = planner.returncode
    except Exception as exc:
        status["error"] = str(exc)
        print(now(), repr(exc), flush=True)
    finally:
        if status.get("error"):
            stop(comparison)
        stop(planner)
        stop(vla)
        stop(sim)
        stop(bridge)
        stop(nav2)
        stop(sam)
        if sam is not None and address.is_socket():
            address.unlink()
        active.clear()
        status["services_stopped"] = now()
        stage("simulation_stopped")
        (work / "recording_done").touch()

    if probe:
        stage("probe_complete" if status.get("planner_exit") == 0 and (work / "probe.json").is_file()
              and not status.get("error") else "probe_incomplete")
        return
    result_path = work / "run/result.json"
    session = work / "run/sessions/session_001"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        status.update({k: result.get(k) for k in ["success", "steps", "max_steps", "q_score", "stop_reason", "agent_error"]})
        shutil.copyfile(result_path, publish / "result.json")
    for src in [work / "graph_reads.jsonl", sim_dir / "slam.jsonl", sim_dir / "occupancy.npz",
                work / "health.jsonl", session / "states.json"]:
        if src.is_file():
            shutil.copyfile(src, publish / src.name)
    if (work / "memory/scene" / TASK / "object_memory.jsonl").exists() or (session / "scene/object_memory.jsonl").exists():
        status["error"] = "unexpected object memory file"
    if unified:
        status["flow_verified"] = publish_unified(session, publish, status, work)
        if not result_path.exists() or status.get("error") or status.get("agent_error") or status.get("planner_exit"):
            stage("incomplete")
        else:
            stage("complete" if status["flow_verified"] else "incomplete_call_flow")
        return
    try:
        if comparison is not None:
            stage("comparing")
            while comparison.poll() is None and time.time() < cutoff and not (work / "STOP").exists():
                time.sleep(10)
            stop(comparison)
            status["comparison_exit"] = comparison.returncode
    finally:
        stop(comparison)
        for src in (work / "compare").glob("*.json"):
            shutil.copyfile(src, publish / src.name)
        if (work / "compare/blocks.jsonl").is_file():
            shutil.copyfile(work / "compare/blocks.jsonl", publish / "blocks.jsonl")
        if (work / "compare/live.json").exists():
            live = json.loads((work / "compare/live.json").read_text())
            graph = {"terms": live["terms"], "nodes": live["nodes"]}
            save(publish / "scene_graph.json", graph)
            layout = [n for n in live["nodes"] if n["persistent"]]
            fixed = {n["id"]: live["evidence"][n["id"]] for n in layout}
            scene = work / "memory/scene" / TASK
            scene.mkdir(parents=True, exist_ok=True)
            for path in (publish, scene):
                save(path / "agent_layout.json", dict(nodes=layout))
                save(path / "layout_observations.json", fixed)
        if (publish / "states.json").exists():
            flow = audit(publish)
            status["flow_verified"] = bool(flow["synchronized"] and flow["scan_ready"] and flow["scan_views"] == 6
                                           and flow["hits"] and flow["bev_moves"] and flow["vla_steps"]
                                           and flow["tracked"] and (work / "compare/live.json").exists()
                                           and live["through"] == status.get("steps") and live["status"] == "complete")
            save(publish / "flow.json", flow)
        if not result_path.exists() or status.get("error") or status.get("agent_error") or status.get("planner_exit"):
            stage("incomplete")
        elif not status.get("flow_verified"):
            stage("incomplete_call_flow")
        elif comparison is None or comparison.returncode:
            stage("exploration_complete_comparison_partial")
        else:
            stage("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    parser.add_argument("--dual-agent", action="store_true", help="Historical comparison with simulator segmentation")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *args: sys.exit(143))
    run(args.work.resolve(), args.deadline, unified=not args.dual_agent)
