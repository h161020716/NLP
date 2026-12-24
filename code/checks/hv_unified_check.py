"""Exercise the unified RPent entry point on CPU, without starting a simulator or a planner."""

import copy
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, ".")
from hv_one_explore import publish_unified  # noqa: E402
from robots.behavior.gripper import TURN_STEP_RAD  # noqa: E402
from robots.behavior.operation_memory import EXPERIENCE  # noqa: E402
from robots.behavior.primitives import SlamPrimitives  # noqa: E402
from robots.behavior.prompt_bundle import LAST_STEP, OWN_RECIPE, system_prompt, user_prompt  # noqa: E402
from robots.behavior.robot_spec import TASK_INSTRUCTIONS, get_toolkit  # noqa: E402
from robots.behavior.unified import KEEP_WRIST, _robot_frame  # noqa: E402
from rpent.dashboard.events import NullDashboardEventSink  # noqa: E402
from rpent.robots.prompt_bundle import PromptBundle  # noqa: E402
from rpent.utils.logging import init_output_dir  # noqa: E402

TASK = "picking_up_trash"
INSTRUCTION = TASK_INSTRUCTIONS[TASK]
FLAGS = dict(HV_UNIFIED_AGENT="1", HV_MEMORY_LAYERS="2", HV_NAV="slam", HV_SCENE_TRACE="1",
             HV_AGENT_GRAPH="", HV_FRAME_RECALL="committed", HV_HANDOFF_STATS="0", HV_OPERATION_MEMORY="1")


class TestEnv:
    def __init__(self):
        self.yaw = 3.05
        self.xy = np.zeros(2)
        self.routes = []
        self.boxes = []
        self.last_obs = dict(step=0, max_steps=7901, finished=False, success=False, terminated=False, truncated=False,
                             base_pose=[0., 0., self.yaw], eef_pose={"left": [0., 0., 0.], "right": [0., 0., 0.]},
                             gripper_width={"left": .1, "right": .1}, hold_action=[0.] * 23,
                             slam={"tracking": False, "scan_step": 0}, objects={"SECRET": "SECRET"})

        self.actions = []
        if os.getenv("HV_TORSO_POSTURE") == "1":
            from robots.behavior.torso import joints

            self.last_obs["trunk_qpos"] = joints(.25, -.02).tolist()
            self.last_obs["hold_action"][3:7] = self.last_obs["trunk_qpos"]
            self.last_obs["hold_action"][7:] = [.2] * 16

    def get_state(self):
        return self.last_obs

    def get_action_layout(self):
        return dict(base=[0, 1, 2], trunk=[3, 4, 5, 6], gripper_left=[14], gripper_right=[22],
                    arm_left=list(range(7, 14)), arm_right=list(range(15, 22)))

    def policy_obs(self):
        return {}

    def render_camera(self, camera):
        return np.zeros((224, 224, 3), np.uint8)

    def world_map(self, camera):
        return np.zeros((224, 224, 3), np.float32)

    def scene_observation(self):
        detections = [dict(category=category, name="SECRET", fixed=True, pixels=23,
                           center=[.3 * i, .2, .5], px_box=[i * 20, 1, i * 20 + 8, 9])
                      for i, category in enumerate(("trash_can", "door", "soda_can", "soda_can"))]
        return dict(step=self.last_obs["step"], camera=[0, 0, 1, 0, 0, 0, 1], detections=detections, rooms="SECRET")

    def step(self, action):
        # The RPC client replaces the state dict, so pre-action observations remain immutable.
        s = self.last_obs = copy.deepcopy(self.last_obs)
        s["step"] += 1
        self.actions.append(np.array(action))
        if "trunk_qpos" in s:
            s["trunk_qpos"] = list(map(float, action[3:7]))
            s["hold_action"] = [0.] * 3 + list(map(float, action[3:]))
        if "arm_qpos" in s:
            s["arm_qpos"] = s["hold_action"][7:14] + s["hold_action"][15:22]
        self.yaw += action[2] / 30
        self.xy += np.array([np.cos(self.yaw), np.sin(self.yaw)]) * action[0] / 40
        if s["step"] >= 5 and s["step"] % 3 == 0:
            s["slam"].update(tracking=True, scan_step=s["step"])
            s["base_pose"] = [*self.xy.tolist(), float((self.yaw + np.pi) % (2 * np.pi) - np.pi)]

    def navigation_bev(self):
        cells = np.full((101, 101), 3, dtype=np.uint8)
        cells[20:25, 30:35] = 1
        return dict(cells=cells, pose=self.last_obs["base_pose"], offset=[-2.5, -2.5], resolution=.05,
                    step=self.last_obs["step"], scan_step=self.last_obs["slam"]["scan_step"])

    def slam_path(self, xy, tol, yaw=None, body=True, known=None):
        self.routes.append(list(xy))
        self.boxes.append(known)
        return [list(xy)]

    def chunk_step(self, actions):
        for action in actions:
            self.step(action)


class Policy:
    def __init__(self):
        self.calls = 0

    def predict(self, obs, params):
        assert params["prompt"] == INSTRUCTION
        self.calls += 1
        return np.zeros((16, 23))


def create(root, env, policy):
    variables = dict(mode="explore", task_name=TASK, instruction=INSTRUCTION, session_max=1,
                     explore_attempts_per_session=1, memory_dir=str(root / "memory"))
    config = SimpleNamespace(recipe_tag=TASK, prompt_vars=variables)
    toolkit = get_toolkit(config=config, state_output_dir=root / "session", dashboard_events=NullDashboardEventSink(),
                          mode="exploration", attempts_per_session=1,
                          runtime_kwargs=dict(env_client=env, vla_client=policy, instruction=INSTRUCTION))
    bundle = PromptBundle(system=system_prompt, user=user_prompt)
    return toolkit, bundle.render("system", variables=variables), bundle.render("user", variables=variables)


def check_last_waypoint():
    # Instance 311, step 1933: the target is 8.75 cm away, but A* ends one grid cell short.
    env = TestEnv()
    env.xy = np.array([-3.4631, -3.4902])
    env.yaw = -2.7832
    env.last_obs.update(step=1933, base_pose=[*env.xy, env.yaw], slam=dict(tracking=True, scan_step=1933))
    nav = SlamPrimitives(env, Policy(), INSTRUCTION)
    with patch.object(env, "slam_path", return_value=[[-3.5, -3.5]]):
        result = nav.follow_path([-3.55, -3.5], .08, 60, pause_for_review=True, final_yaw=np.deg2rad(-165)).data
    assert result["reason"] == "arrived" and result["final_dist"] <= .08, result
    assert env.actions[0][0] > 0

    for path, expected in [([], "blocked"), ([[.019, 0.]], "blocked"), ([[.02, 0.]], "max_steps")]:
        env = TestEnv()
        env.yaw = 0.
        env.last_obs.update(base_pose=[0., 0., 0.], slam=dict(tracking=True, scan_step=1))
        with patch.object(env, "slam_path", return_value=path):
            result = SlamPrimitives(env, Policy(), INSTRUCTION).follow_path([.1, 0.], .08, 1, pause_for_review=False)
        assert result.data["reason"] == expected, result.data
        assert len(env.actions) == (expected != "blocked")


def check(root):
    init_output_dir(root)
    env, policy = TestEnv(), Policy()
    kit, system, user = create(root, env, policy)
    assert INSTRUCTION in user and "sole controller" in system and "memory agent" not in system
    section = "Prior manipulation experience"
    assert section in system and section not in user and "arm then body, right grasp" in system
    variables = dict(mode="explore", task_name="other", session_max=1, explore_attempts_per_session=1)
    assert section not in system_prompt(variables)
    assert len(EXPERIENCE) == 8
    for task, example in EXPERIENCE.items():
        variables["task_name"] = task
        enabled = system_prompt(variables)
        assert enabled[section].endswith(example)
        assert all(other not in enabled[section] for name, other in EXPERIENCE.items() if name != task)
        assert all(key not in example for key in ("mem8-", "_1", "base_pose", "head_box", "public_test"))
        if task in {"hiding_Easter_eggs", "clean_up_broken_glass", "dispose_of_batteries"}:
            assert "forward_m" not in example
        with patch.dict(os.environ, HV_OPERATION_MEMORY="0"):
            assert system_prompt(variables) == {k: v for k, v in enabled.items() if k != section}
    print("Task-specific operation memory, independent opt-out and prompt isolation OK")
    assert {t.name for t in kit.list_tools()} == {
        "observe", "read_scene_graph", "view_keyframe", "update_scene_graph", "rotate",
        "get_bev", "preview_handoff", "navigate_bev", "continue_navigation", "manipulate", "finish",
        "inspect_hands", "declare_payload",
    }

    def call(name, reject=False, **args):
        result = kit.execute_tool(name, args)
        assert result.is_error == reject, (name, result.data)
        assert "SECRET" not in result.to_text()
        return result

    def commit(edits=None, **kwargs):
        return call("update_scene_graph", step=env.last_obs["step"], edits=edits or [], **kwargs)

    def check_views(view, *, wrists=False):
        cameras = ["head", "left_wrist", "right_wrist"] if wrists else ["head"]
        assert [image["camera"] for image in view.data["images"]] == cameras
        assert view.images == kit._view.images[:len(cameras)]
        assert "recall" not in view.data and "recall_note" not in view.data
        assert all("recall" not in item for item in view.data["detections"])

    view = call("observe")
    check_views(view)
    assert len(view.images) == 1 and view.data["step"] == 0
    check_views(call("observe", terms=kit.scene.terms))
    assert [d["label"] for d in view.data["detections"]] == ["trash can", "door", "soda can", "soda can"]
    new = dict(node="new")
    for name in ("rotate", "manipulate", "finish", "get_bev", "continue_navigation"):
        call(name, reject=True)
    commit([dict(new, obs=0), dict(new, obs=0)], reject=True)
    assert kit.scene.through == -1 and not kit.scene.nodes
    initial = commit([dict(new, obs=0, status="tentative"), dict(new, obs=1), dict(new, obs=2), dict(new, obs=3)],
                     progress="Check the bin.")
    assert initial.data["assignments"][0] == "trash_can_1"
    assert call("view_keyframe", node="trash_can_1").images[0].startswith(b"\x89PNG")
    commit(reject=True)
    call("get_bev", reject=True)
    call("finish", reject=True, status="success", summary="Not solved.")
    pair = [["trash_can_2", "trash_can_1"]]
    for i in range(12):
        turn = call("rotate")
        check_views(turn)
        view = turn.data
        assert view["opening_turns_left"] == 11 - i and view["review_required"]
        assert abs(view["log"]["result"]["swept_deg"] - (i + 1) * 30) < 5
        call("rotate", reject=True)
        call("update_scene_graph", reject=True, step=0, edits=[])
        if i == 0:
            assert not commit(merge=[["soda_can_1", "soda_can_2"]], reject=True).images
            commit([dict(obs=0, node="door_1")])
            assert kit.scene.nodes["door_1"]["labels"] == ["door", "trash can"]
            continue
        if i == 1:
            kit._raw["detections"][0].update(
                source="sam3_text", category="trash can", recall=[dict(step=0, votes=14, px_box=[12, 15, 100, 105])]
            )
            kit._annotate()
            check_views(call("observe"))
            assert not commit([dict(new, obs=0)]).images
            continue
        if i == 2:
            commit([dict(new, obs=1)])
            continue
        if i == 3:
            old = kit._raw["detections"]
            old[0].update(source="sam3_text", recall=[dict(step=0, votes=11, px_box=[1, 2, 9, 8])])
            kit._annotate()
            sent = call("observe")
            check_views(sent)
            env.last_obs["perception"] = "sam3"
            far = dict(label=kit.scene.terms[0], score=.857, pixels=4)
            with patch.object(env, "scene_observation", return_value=dict(kit._raw, far_candidate=far)):
                tiny = call("observe", label=far["label"], point=[5, 6]).data
            got = tiny.pop("far_candidate")
            assert got.pop("note").startswith("SAM 3 returned") and got == dict(far, score=.86, point=[5, 6]), got
            assert "far_candidate" not in kit._raw and tiny == sent.data, tiny
            click = dict(old[0], source="sam3_point", category=kit.scene.terms[0], px_box=[0, 0, 3, 4],
                         recall=[dict(step=s, votes=12, px_box=[1, 2, 9, 8]) for s in list(kit.scene.history)[:3]])
            with patch.object(env, "scene_observation", return_value=dict(kit._raw, detections=old + [click])):
                extra = call("observe", label=click["category"], point=[1, 1])
                assert extra.data["detections"][:-1] == sent.data["detections"] and "far_candidate" not in extra.data
                check_views(extra)
            env.last_obs.pop("perception")
            before = kit.scene.through
            paths = [kit.scene.folder / name for name in ("commits.jsonl", "live.json")]
            saved = [path.read_bytes() for path in paths]
            review = commit([dict(obs=len(old), node="trash_can_1")], merge=pair, progress="Proposed only")
            assert review.data["committed"] is False and review.data["review_required"]
            assert len(review.images) == 2 and [h["image_index"] for h in review.data["recall"]] == [0, 1]
            assert [h["node"] for h in review.data["recall"]] == pair[0]
            assert all(h["matches"] == [dict(obs=len(old), votes=12)] for h in review.data["recall"])
            assert kit.scene.through == before and [path.read_bytes() for path in paths] == saved
            call("rotate", reject=True)
            check_views(call("observe"))
            assert not commit().images and "trash_can_2" in kit.scene.nodes
            continue
        if i == 4:
            review = commit(merge=pair)
            assert len(review.images) == 2 and all(not hit["matches"] for hit in review.data["recall"])
            accepted = commit(merge=pair)
            assert not accepted.images and accepted.data["through"] == view["step"]
            assert "trash_can_2" not in kit.scene.nodes and kit._frame["image_count"] == 3
            continue
        if i == 5:
            with patch.dict(os.environ, HV_FRAME_RECALL="0"):
                assert not commit(merge=[["door_2", "door_1"]]).images and "door_2" not in kit.scene.nodes
            continue
        commit()
    view = call("get_bev")
    assert not kit._board.points and all(n["label"] != "door" for n in kit._board.nodes)
    assert kit.scene.nodes["trash_can_1"]["status"] == "tentative"
    assert view.data["map_step"] == kit.scene.through and "waypoints" not in view.data
    before = env.last_obs["step"]
    call("navigate_bev", reject=True, map_step=before, row=1, col=1)
    assert env.last_obs["step"] == before
    col, row = kit._board._pixel([1.4, 0.])
    nav_view = call("navigate_bev", map_step=before, row=row, col=col)
    reviews = []
    while nav_view.data["navigation_paused"]:
        check_views(nav_view)
        event = nav_view.data["log"]["result"]
        assert event["xy"] == [1.4, 0.] and event["reason"] == "review"
        turn = event["base_pose"][2] - event["start_pose"][2]
        angle = abs(np.degrees((turn + np.pi) % (2 * np.pi) - np.pi))
        assert angle >= 29.99 or event["moved"] >= .5
        reviews.append((event["moved"], angle))
        call("continue_navigation", reject=True)
        commit([dict(obs=0, node="trash_can_1", status="confirmed")])
        call("navigate_bev", reject=True, map_step=before, row=row, col=col)
        nav_view = call("continue_navigation")
        assert len(reviews) < 18
    assert nav_view.data["log"]["result"]["reason"] == "arrived"
    check_views(nav_view, wrists=True)
    check_views(call("observe"))
    assert any(d >= .5 for d, _ in reviews) and any(a >= 30 for _, a in reviews)
    assert all(xy == [1.4, 0.] for xy in env.routes)
    assert env.boxes and all(boxes is None for boxes in env.boxes)  # without HV_NAV_KNOWN nothing is sent
    commit()
    assert call("read_scene_graph").data["nodes"][0]["status"] == "confirmed"
    assert kit.scene.progress == "Check the bin."
    call("continue_navigation", reject=True)
    original_view = env.scene_observation

    def with_recall():
        frame = original_view()
        frame["detections"][0].update(source="sam3_text", recall=[dict(step=0, votes=9, px_box=[1, 2, 9, 8])])
        return frame

    with patch.object(env, "scene_observation", side_effect=with_recall):
        moved = call("manipulate", max_chunks=2)
    check_views(moved, wrists=True)
    check_views(call("observe"))
    assert kit._frame["image_count"] == 4
    assert policy.calls == 3 and moved.data["log"]["result"]["steps_applied"] == 32
    call("finish", reject=True, status="stuck", summary="Test")
    assert not commit([dict(obs=0, node="trash_can_1")], remove=["soda_can_2"]).images
    assert "soda_can_2" not in kit.scene.nodes
    env.last_obs["hands"] = dict(
        left=dict(binding="unbound", grasped=False, width_m=.1),
        right=dict(binding="unconfirmed", grasped=True, width_m=.0064, unconfirmed_since=101))
    env.last_obs["eef_in_base"] = {a: [0., 0., .6, 0., 0., 0., 1.] for a in ("left", "right")}
    env.last_obs["hold_action"][22] = -1.
    kit._view.images[1:] = [b"left", b"right"]
    view = call("observe")
    assert view.images == [kit._view.images[0], b"right"]
    assert [m["camera"] for m in view.data["images"]] == ["head", "right_wrist"]
    assert view.data["hands"]["right"]["unconfirmed_since"] == 101
    call("declare_payload", arm="left", state="held", reject=True)
    step = kit.scene.through
    with patch.object(env, "declare_payload", create=True, return_value=env.last_obs["hands"]) as declare:
        assert call("declare_payload", arm="right", state="held").data["declared"] == "held"
        declare.assert_called_once_with("right", "held")
    assert step == env.last_obs["step"] == kit.scene.through
    plan = dict(targets={a: [0, 0, .6] for a in ("left", "right")}, trajectory=np.ones((3, 14)))
    with patch.object(env, "inspection_plan", create=True, return_value=plan):
        inspected = call("inspect_hands")
    check_views(inspected, wrists=True)
    assert inspected.data["log"]["result"]["steps"] == 3 and policy.calls == 3
    for action in env.actions[-3:]:
        assert not action[:7].any() and action[14] == 0 and action[22] == -1
        assert (action[7:14] == 1).all() and (action[15:22] == 1).all()
    call("inspect_hands", reject=True)
    commit()
    print("Per-hand visibility, declaration, simultaneous inspection and preserved gripper commands OK")
    assert call("finish", status="stuck", summary="End of CPU test.").data["_finish"]
    assert not kit.solved()
    call("rotate", reject=True)
    assert not list(root.rglob("object_memory.jsonl"))
    publish = root / "publish"
    publish.mkdir()
    (publish / "states.json").write_bytes((root / "session/states.json").read_bytes())
    status = {"steps": env.last_obs["step"]}
    assert publish_unified(root / "session", publish, status, root)
    print("Merge-only history, cancellation, confirmation and disabled retrieval OK")
    print("Unified toolkit OK", (publish / "flow.json").read_text().strip())
    assert not publish_unified(root / "session", publish, {"steps": status["steps"] + 1}, root)

    # A final success flag still needs a committed observation. Exercise an early route change.
    env = TestEnv()
    kit, _, _ = create(root / "terminal", env, Policy())
    commit()
    for _ in range(12):
        call("rotate")
        commit()
    call("get_bev")
    col, row = kit._board._pixel([1.4, 0.])
    call("navigate_bev", map_step=kit.scene.through, row=row, col=col)
    commit([dict(obs=0, node="new", status="tentative")])
    call("get_bev")
    col, row = kit._board._pixel([0., 1.4])
    changed = call("navigate_bev", map_step=kit.scene.through, row=row, col=col)
    assert changed.data["log"]["result"]["xy"] == [0., 1.4]
    commit([dict(obs=0, node="trash_can_1", status="confirmed")])
    call("rotate", direction="right")
    commit()
    call("continue_navigation", reject=True)
    original = env.chunk_step

    def terminal(actions):
        original(actions[:5])
        env.last_obs.update(success=True, terminated=True, finished=True)

    env.chunk_step = terminal
    end = call("manipulate", mode="body").data
    assert end["success"] and end["review_required"] and end["log"]["result"]["steps_applied"] == 5
    call("finish", reject=True, status="success", summary="Done")
    commit()
    call("manipulate", reject=True)
    assert call("finish", status="success", summary="Done").data["_finish"]
    print("Route change, right turn and terminal sync OK")

    # Agent-selected offsets, with a final heading distinct from the direction of travel.
    env, policy = TestEnv(), Policy()
    with patch.dict(os.environ, HV_POSE_ICL="1"):
        kit, prompted, _ = create(root / "pose", env, policy)
        assert "Example 208" in prompted and "Example 394" in prompted
        other = dict(mode="explore", task_name="other", session_max=1, explore_attempts_per_session=1)
        assert "Training pose examples" not in system_prompt(other)
        task = dict(other, task_name=TASK)
        section = "Pickup demonstration statistics"
        with patch.dict(os.environ, HV_TORSO_POSTURE="1"):
            baseline = system_prompt(task)
            assert section not in baseline
            with patch.dict(os.environ, HV_HANDOFF_STATS="1"):
                treatment = system_prompt(task)
                assert section not in system_prompt(other)
                stats = treatment.pop(section)
                assert "143 of 188" in stats and "191/209/218" in stats and "197 of 200" in stats
                assert baseline == treatment
            assert section not in system_prompt(task)
            for name, sample in [
                ("hiding_Easter_eggs", "easter egg (600"),
                ("putting_shoes_on_rack", "shoe (800"),
                ("putting_away_toys", "toy figure (1598"),
                ("dispose_of_glass", "water glass (800"),
                ("clean_up_broken_glass", "broken glass (600"),
                ("collecting_aluminum_cans", "can of soda (1201"),
                ("dispose_of_batteries", "battery (602"),
            ]:
                variables = dict(other, task_name=name)
                baseline = system_prompt(variables)
                with patch.dict(os.environ, HV_HANDOFF_STATS="1"):
                    treatment = system_prompt(variables)
                    stats = treatment.pop(section)
                    assert sample in stats and "row" not in stats and "Peak crouch" in stats
                    assert "Training pose examples" not in treatment and treatment == baseline
                assert section not in system_prompt(variables)
        print("Handoff A/B differs only by task-specific demonstration statistics across eight tasks OK")
    assert "Example 208" not in system
    commit([dict(obs=2, node="new")])
    for _ in range(12):
        call("rotate")
        commit([dict(obs=2, node="soda_can_1")])
    board = call("get_bev").data
    step = board["map_step"]
    assert board["task_nodes"][0]["node"] == "soda_can_1"
    args = dict(map_step=step, node="soda_can_1", forward_m=.55, left_m=.25, yaw_deg=90.)
    call("preview_handoff", reject=True, **dict(args, node="bad"))
    blocked = call("preview_handoff", **dict(args, forward_m=8.)).data
    assert not blocked["reachable"]
    plan = call("preview_handoff", **args)
    assert plan.images and plan.data["reachable"] and env.last_obs["step"] == step
    assert plan.data["expected"] == {"forward_m": .55, "left_m": .25}
    drive = {k: plan.data[k] for k in ("row", "col", "map_step", "yaw_deg")}
    call("navigate_bev", reject=True, **dict(drive, yaw_deg=210.))
    obs = call("navigate_bev", **drive).data
    for _ in range(20):
        result = obs["log"]["result"]
        assert result["yaw_deg"] == 90 and result["xy"] == [.85, -.35]
        call("manipulate", reject=True)
        commit([dict(obs=2, node="soda_can_1")])
        call("preview_handoff", reject=True, **args)
        if not obs["navigation_paused"]:
            break
        obs = call("continue_navigation").data
    assert result["ok"] and abs(result["yaw_error_deg"]) < 3 and result["final_dist"] <= .08
    call("manipulate", reject=True, target="missing")
    step = env.last_obs["step"]
    move = call("manipulate", target="soda_can_1", max_chunks=1).data
    h = move["log"]["result"]["handoff"]
    assert h["step"] == step and h["target"]["last_seen"] == step
    assert abs(h["target"]["forward_m"] - .55) < .12 and abs(h["target"]["left_m"] - .25) < .12
    assert policy.calls == 2 and move["review_required"]
    print("Training-only context, pose preview, yaw across reviews and policy handoff OK")

    assert "preview_posture" not in system and "torso" not in view.data
    with patch.dict(os.environ, HV_TORSO_POSTURE="1"):
        from robots.behavior.torso import Guard, decompose, head, joints, project
        from scipy.spatial.transform import Rotation

        class MovingPolicy(Policy):
            def predict(self, obs, params):
                actions = super().predict(obs, params)
                actions[:, 3:7] = [.62, -.55, .03, .15]  # policy may leave the manifold
                return actions

        env, policy = TestEnv(), MovingPolicy()
        kit, system, _ = create(root / "torso", env, policy)
        assert "preview_posture" in system and "torso" in call("observe").data
        node = "soda_can_1"
        edit = [dict(obs=2, node=node)]
        commit([dict(obs=2, node="new")])
        for _ in range(12):
            call("rotate")
            commit(edit)
        board = call("get_bev").data
        plan = call("preview_handoff", **dict(args, map_step=board["map_step"]))
        first = len(env.actions)
        obs = call("navigate_bev", **{k: plan.data[k] for k in ("row", "col", "map_step", "yaw_deg")}).data
        for _ in range(20):
            call("preview_posture", reject=True, target=node)
            commit(edit)
            if not obs["navigation_paused"]:
                break
            obs = call("continue_navigation").data
        assert "posture_decision_due" not in obs and obs["log"]["result"]["ok"]
        assert decompose(env.actions[first][3:7])[0] > .25
        assert np.allclose(env.actions[-1][3:7], joints(.5, 0.), atol=1e-6)

        def arrive(yaw):
            step = call("get_bev").data["map_step"]
            result = call("navigate_bev", map_step=step, row=plan.data["row"], col=plan.data["col"], yaw_deg=yaw)
            assert result.data["log"]["result"]["reason"] == "arrived"
            assert "posture_decision_due" not in result.data
            commit(edit)

        # Route again directly after arrival. Preview and adjustment remain available by choice.
        arrive(75)
        first = len(env.actions)
        pre = call("preview_posture", target=node).data
        options = pre["candidates"]
        assert 4 <= len(options) <= 6 and options[1]["in_demo_p10_p90"] and not pre["stale"]
        assert len(env.actions) == first
        cmd = dict(candidate_id=options[1]["candidate_id"], reason="test reference")
        adjusted = call("adjust_torso", **cmd)
        check_views(adjusted, wrists=True)
        assert adjusted.data["review_required"] and adjusted.data["log"]["result"]["ok"]
        steps = np.array(env.actions[first:])
        assert np.all(steps[:, :3] == 0) and np.allclose(steps[:, 7:], .2)
        ct = np.array([decompose(a[3:7]) for a in env.actions[first - 1:]])
        assert np.max(ct[:, 2]) < 1e-6
        assert np.all(np.abs(np.diff(ct[:, :2], axis=0)) <= np.array([.1, .05]) / 30 + 1e-6)
        call("manipulate", reject=True, target=node)
        commit(edit)
        call("adjust_torso", reject=True, **cmd)
        moved = call("manipulate", target=node, mode="arm", max_chunks=1).data["log"]["result"]
        assert moved["handoff"]["head_box_xyxy"] and moved["handoff"]["posture_decision"]["reason"]
        assert moved["end_torso"]["trunk_qpos"] == [.62, -.55, .03, .15]
        commit()
        refused = call("manipulate", reject=True, target=node)
        assert refused.data["error"] == "target_not_in_head_view" and policy.calls == 2
        pre = call("preview_posture", target=node, target_row=150).data
        assert pre["stale"] and pre["evidence_step"] < pre["step"]
        kept = call("adjust_torso", candidate_id=pre["candidates"][0]["candidate_id"], reason="keep").data
        assert kept["steps"] == 0 and kept["torso"]["trunk_qpos"][-1] == .15
        call("manipulate", reject=True, target=node, skip_head_check=True)
        moved = call("manipulate", target=node, mode="body", skip_head_check=True,
                     skip_reason="intentional test", max_chunks=1).data
        assert moved["log"]["result"]["handoff"]["skip_head_check"] and policy.calls == 3
        commit(edit)
        arrive(90)
        direct = call("manipulate", target=node, max_chunks=1).data["log"]["result"]
        assert direct["handoff"]["posture_decision"] is None and policy.calls == 4
        assert direct["steps_applied"] == 16 and direct["handoff"]["head_box_xyxy"]
        commit(edit)
        arrive(75)
        explicit = call("adjust_torso", crouch=.52, tilt_deg=-1., reason="inspect").data
        assert explicit["log"]["result"]["decision"]["selected"]["kind"] == "explicit"
        commit(edit)
        print("Direct navigation, pi0.5 handoff and optional torso adjustment without preview OK")
        env.last_obs["hold_action"][22] = -1
        env.last_obs["gripper_width"]["right"] = .04
        env.last_obs["eef_pose"]["right"] = [.6, -.2, .29]
        pre = call("preview_posture", target=node).data
        assert not any(x["feasible"] for x in pre["candidates"])
        block = call("adjust_torso", crouch=.9, tilt_deg=0., reason="guard").data
        assert block["reason"] == "eef_height_guard" and block["steps"] == 0
        env.last_obs["eef_pose"]["right"][2] = .85
        advance = env.step

        def drop_hand(action):
            advance(action)
            env.last_obs["eef_pose"]["right"][2] = .28

        env.step = drop_hand
        block = call("adjust_torso", crouch=.75, tilt_deg=0., reason="test feedback").data["log"]["result"]
        assert block["blocked_hand"] == "right" and block["steps"] == 1
        q = joints(1.1, .07)
        p, r = head(q)
        _, xy, visible = project(q, (np.zeros(3), Rotation.identity()), p + r.apply([0, 0, -1]))
        assert visible and xy == [112, 112]
        # A navigation turn far from the map origin must give the same held height forecast.
        estimates = []
        for base in [(np.zeros(3), Rotation.identity()), (np.array([5., 4., 0.]), Rotation.from_euler("z", 2.1))]:
            point = base[0] + base[1].apply([.55, -.25, .65])
            state = dict(trunk_qpos=q, eef_pose={"right": point})
            estimates.append(Guard(state, {"right": True}, base, .3).heights(joints(.5, 0.))["right"])
        assert abs(estimates[0] - estimates[1]) < 1e-8
        # Only the measured initial q may be off the manifold. JoyLo rates are on translate and tilt.
        from robots.behavior.torso import Limits, preview

        lim = Limits.configured()
        off_q = np.array([.89230, -1.56085, -.48909, .15])
        assert abs(decompose(off_q)[2] - .16964) < 1e-3
        retract_cmds = list(lim.path(off_q, (.5, 0.)))
        step_cap = np.array([lim.translate, lim.tilt]) / 30 + 1e-9
        coords = [decompose(cmd)[:2] for cmd in [off_q, *retract_cmds]]
        assert all(np.allclose(cmd, joints(*ct), atol=1e-8) for cmd, ct in zip(retract_cmds, coords[1:]))
        diffs = np.abs(np.diff(coords, axis=0))
        assert np.all(diffs <= step_cap) and np.allclose(retract_cmds[-1], joints(.5, 0.), atol=1e-8)
        cam_p, cam_r = head(off_q)
        cam7 = [*cam_p.tolist(), *cam_r.as_quat().tolist()]
        carry_state = dict(trunk_qpos=off_q.tolist(), eef_pose={"left": [.5, .2, .7], "right": [.55, -.2, .302]})
        cand = preview(carry_state, cam7, [.8, 0., .2], None, 175., {"left": False, "right": True}, lim)
        cruise_cand = next(x for x in cand if x["kind"] == "cruise")
        assert cruise_cand["min_eef_m"]["right"] < .30 and not cruise_cand["feasible"]
        env.step = advance
        env.last_obs["trunk_qpos"] = off_q.tolist()
        env.last_obs["hold_action"][3:7] = off_q.tolist()
        env.last_obs["hold_action"][22] = -1
        env.last_obs["gripper_width"]["right"] = .04
        env.last_obs["eef_pose"]["right"] = [.55, -.2, .302]
        commit(edit)
        guarded = call("adjust_torso", crouch=.9, tilt_deg=0., reason="off-manifold guard").data
        res_g = guarded.get("log", {}).get("result", guarded)
        assert res_g["reason"] == "eef_height_guard" and min(res_g["min_eef_m"].values()) >= .29
        print("Torso preview, posture decision, cruise, JoyLo rates, carry guard and both policy modes OK")

        import json

        from robots.behavior.gripper import GRIPPER_EMPTY_M

        card = root / "training.json"
        row = dict(skill="pick up bag", move=None, held_hint="empty", after="R")
        pose = dict(episode=4, frame=10, payload="empty", crouch=.27, tilt_deg=-1., left_rad=[.3] * 7,
                    right_rad=[.4] * 7, edge_xy_m={"R_close": [.45, -.25]})
        card.write_text(json.dumps(dict(schema=1, task=TASK, episodes=1, grip_min_m=GRIPPER_EMPTY_M,
                                        modes=[dict(count=1)], pickups_before_place={},
                                        example=[row], example_episode=4,
                                        phases={"1": {"pick up bag": {"empty": {"n": 1, "poses": [pose]}}}})))
        with patch.dict(os.environ, HV_TASK_ICL=str(card), HV_ARM_HANDOFF="0"):
            simple, prompt, _ = create(root / "phase", TestEnv(), Policy())
            assert "query_demo" in prompt and "adjust_arms" not in prompt
            assert not {"adjust_arms", "query_demo_poses"} & {t.name for t in simple.list_tools()}
        with patch.dict(os.environ, HV_TASK_ICL=str(card), HV_ARM_HANDOFF="1"):
            env, policy = TestEnv(), Policy()
            env.last_obs.update(arm_qpos=[.2] * 14, arm_limits=[[-1., 1., 4.]] * 14,
                                eef_in_base=dict(left=[.5, .25, .65], right=[.5, -.25, .65]))
            env.last_obs["hold_action"][14] = 1.
            env.last_obs["hold_action"][22] = -1.
            env.last_obs["eef_pose"]["right"] = [.5, -.25, .65]
            kit, system, _ = create(root / "icl", env, policy)
            assert "query_demo" in system and "pick up bag" in system
            assert kit.execute_tool("query_demo", dict(phase=1, hands="LR")).data["status"] == "check_hands"
            assert "adjust_arms" in system and "query_demo_poses" in system
            assert call("observe").data["arms_rad"]["right_rad"] == [.2] * 7
            example = call("query_demo_poses", phase=1, hands="empty", edge="R_close", xy_m=[.45, -.25])
            assert example.data["matches"] == 1 and example.data["candidates"][0]["distance_m"] == 0
            assert example.data["candidates"][0]["from_current"]["crouch"] == .02
            assert not env.actions and kit.scene.through == -1
            try:
                system_prompt({**variables, "task_name": "other"})
            except ValueError as exc:
                assert "Incompatible training reference" in str(exc)
            else:
                raise AssertionError("Cross-task reference accepted")
            print("Training reference isolation and read-only phase lookup OK")
            commit([dict(obs=2, node="new")])
            for _ in range(12):
                call("rotate")
                commit(edit)
            board = call("get_bev").data
            plan = call("preview_handoff", **dict(args, map_step=board["map_step"])).data
            nav = call("navigate_bev", **{k: plan[k] for k in ("row", "col", "map_step", "yaw_deg")})
            assert "cruise" not in nav.data["log"]["result"]
            assert np.allclose(np.array(env.actions)[:, 3:7], joints(.25, -.02))
            commit(edit)
            first = len(env.actions)
            call("adjust_arms", reject=True)
            call("adjust_arms", reject=True, left_rad=[2.] * 7)
            assert len(env.actions) == first
            # Agent chooses an off-example right-arm target before any policy rollout.
            move = call("adjust_arms", right_rad=[.205] + [.2] * 6)
            check_views(move, wrists=True)
            assert move.data["arms_rad"]["right_rad"][0] == .205
            assert np.allclose(np.array(env.actions[first:])[:, 7:14], .2)
            commit(edit)
            dual = call("adjust_arms", left_rad=pose["left_rad"], right_rad=pose["right_rad"])
            assert dual.data["log"]["result"]["ok"] and policy.calls == 1
            assert np.allclose(np.array(env.actions[first:])[:, 3:7], joints(.25, -.02))
            commit(edit)
            assert call("query_demo_poses", phase=1, hands="empty").data["candidates"][0][
                "from_current"]["right_l2_rad"] == 0
            waist = call("adjust_torso", crouch=.27, tilt_deg=-1., reason="match the chosen pose")
            assert waist.data["log"]["result"]["ok"]
            assert np.all(np.array(env.actions)[:, [14, 22]] == [1., -1.])
            assert np.allclose(env.last_obs["arm_qpos"], [.3] * 7 + [.4] * 7)
            print("Agent-selected arm and torso targets with unchanged left and right gripper commands OK")

        from robots.behavior.gripper import GripTracker, grip_settings
        from robots.behavior.phase_state import evidence

        with patch.dict(os.environ, HV_TASK_ICL=str(card), HV_PHASE_STATE="1", HV_GRIP_TRISTATE="1",
                        HV_ARM_HANDOFF="0"):
            book = json.loads(card.read_text())
            book.update(grip_settings())
            book["phases"] = {
                "1": {"pick up can_of_soda from floors": {"empty": {"n": 10, "poses": [
                    dict(episode=i, payload="empty", after="R") for i in range(10)]}}},
                "2": {"place can_of_soda in trash_can": {"R": {"n": 10, "poses": [
                    dict(episode=i, payload="R=can_of_soda", after="empty") for i in range(10)]}}},
            }
            card.write_text(json.dumps(book))
            env, policy = TestEnv(), Policy()
            env.last_obs["hands"] = {arm: dict(grasped=False, binding="unbound", evidence=evidence(1, .1, 20))
                                     for arm in ("left", "right")}
            kit, prompt, _ = create(root / "tri", env, policy)
            assert "phase_state_mismatch" in prompt
            assert call("query_demo", phase=1, hands="empty").data["status"] == "reference"
            commit([dict(obs=2, node="new")])
            for _ in range(12):
                call("rotate")
                commit(edit)
            panel = env.last_obs["hands"]
            with patch.object(env, "declare_payload", create=True, return_value=panel):
                claim = call("declare_payload", arm="right", state="held").data
                assert claim["status"] == "declared_unverified" and claim["evidence"]["command"] == "open"
                panel["right"].update(grasped=None, evidence=evidence(-1, .002, 16))
                assert call("declare_payload", arm="right", state="held").data["status"] == "declared_unverified"
            env.last_obs["eef_pose"]["right"] = [.6, -.2, .29]
            guard = call("adjust_torso", crouch=.9, tilt_deg=0., reason="uncertain").data
            assert guard["reason"] == "eef_height_guard" and guard["steps"] == 0
            answer = call("query_demo", phase=1, hands="unknown").data
            assert len(answer["state_candidates"]) == 2
            result = call("manipulate", target=node, max_chunks=1).data["log"]["result"]
            assert result["grasped"]["right"] is None and result["grip"]["right"]["grip"] == "uncertain"
            assert result["exit_check"]["right"]["match"] is None
            assert result["handoff"]["entry_check"]["status"] == "unknown"
            commit(edit)
            tracker = GripTracker()
            for _ in range(20):
                tracker.update(-1, .095)
            current = evidence(-1, .095, 20, "soda can", "confirmed", tracker=tracker)
            env.last_obs["hands"]["right"].update(grasped=True, binding="confirmed", evidence=current)
            assert call("query_demo", phase=1, hands="R").data["status"] == "phase_state_mismatch"
            before = len(env.actions), policy.calls
            assert call("manipulate", reject=True, target=node).data["error"] == "phase_state_mismatch"
            assert before == (len(env.actions), policy.calls)
            result = call("manipulate", target=node, skip_reason="verified wrist", max_chunks=1).data["log"]["result"]
            assert result["exit_check"]["right"]["match"] and policy.calls == before[1] + 1
            print("Live hand panel, declaration, height guard, phase warning, bypass and exit comparison OK")

        with patch.dict(os.environ, HV_AGENT_JUDGE="1"):
            for clash in (dict(HV_GRIP_TRISTATE="1"), dict(HV_PHASE_STATE="1"), dict(HV_TORSO_POSTURE="0")):
                with patch.dict(os.environ, clash):
                    try:
                        create(root / "clash", TestEnv(), Policy())
                    except ValueError as exc:
                        assert "HV_AGENT_JUDGE" in str(exc)
                    else:
                        raise AssertionError(f"Incompatible switches accepted: {clash}")
            env, policy = TestEnv(), Policy()
            fields = dict(command="open", width_mm=100., declared=None, binding="unbound", unconfirmed_since=None,
                          awaiting_motion=False)
            env.last_obs["hands"] = dict(left=dict(fields), right=dict(fields))
            # A depth frame whose point at pixel column x, row y is [x, y, 1].
            env.world_map = lambda camera: np.dstack([*np.meshgrid(np.arange(224.), np.arange(224.)),
                                                      np.ones((224, 224))]).astype(np.float32)
            said = []

            def declare(arm, state):
                # The simulator stores the statement in the live panel and returns it.
                said.append((arm, state))
                env.last_obs["hands"][arm]["declared"] = {"held": "holding", "empty": "empty"}[state]
                return env.last_obs["hands"]

            env.declare_payload = declare
            assert "set_subtasks" not in system and "judge_manipulation" not in system
            kit, system, _ = create(root / "judge", env, policy)
            assert "judge_manipulation" in system and "width_mm is 0 fully closed" in system
            assert "grasped estimate" not in system and '"held"' not in system
            tools = {t.name for t in kit.list_tools()}
            # The first HarnessVLA's arm and gripper tools replace the hand inspection and the open-only tool.
            assert {"set_subtasks", "judge_manipulation", "move_to", "move_delta", "set_gripper",
                    "back_project_batch"} <= tools
            assert not {"open_gripper", "inspect_hands", "release", "move_base", "navigate_to"} & tools
            assert "set_gripper" in system and "hand_xyz" in system
            assert "open_gripper" not in system and "inspect_hands" not in system
            view = call("observe").data
            assert view["subtasks"] == [] and view["pending_judgment"] is None and view["hands"]["right"] == fields
            # Pixels are [x, y] as everywhere else in this toolkit. The measurement needs no committed frame.
            measured = call("back_project_batch", pixels=[[5, 9], [300, 0]], camera="left_wrist").data
            assert measured["results"][0] == dict(pixel=[5, 9], world_xyz=[5., 9., 1.], valid=True, error=None)
            assert not measured["results"][1]["valid"] and measured["results"][1]["pixel"] == [300, 0]
            assert measured["summary"] == dict(valid_count=1, total_count=2, median_xyz=[5., 9., 1.])
            assert measured["step"] == env.last_obs["step"] and measured["camera"] == "left_wrist"
            commit([dict(obs=2, node="new")])
            for _ in range(12):
                call("rotate")
                commit(edit)
            # The torso guard follows the statement. A closed hand with no statement counts as carrying.
            env.last_obs["hands"]["right"].update(command="closed", width_mm=95.)
            env.last_obs["hold_action"][22] = -1.
            env.last_obs["eef_pose"]["right"] = [.6, -.2, .29]
            lower = dict(crouch=.3, tilt_deg=0., reason="test guard")
            assert call("adjust_torso", **lower).data["reason"] == "eef_height_guard"
            assert call("declare_payload", arm="right", state="empty").data["hands"]["right"]["declared"] == "empty"
            assert call("adjust_torso", **lower).data["log"]["result"]["ok"]
            commit(edit)
            call("declare_payload", arm="right", state="holding")
            assert said == [("right", "empty"), ("right", "held")]
            assert call("adjust_torso", **dict(lower, crouch=.35)).data["reason"] == "eef_height_guard"
            assert "open" in call("declare_payload", reject=True, arm="left", state="holding").data["error"]

            assert "set_subtasks" in call("manipulate", reject=True, subtask=1, target=node).data["error"]
            names = ["pick up the bin", "put can 1 in the bin"]
            for bad in ([], ["a", "a"], ["x" * 121]):
                call("set_subtasks", reject=True, subtasks=bad)
            listed = call("set_subtasks", subtasks=names).data["subtasks"]
            assert listed == [dict(id=i, name=name, done=False, attempts=0) for i, name in enumerate(names, 1)]
            call("manipulate", reject=True, target=node)
            call("manipulate", reject=True, subtask=3, target=node)
            calls, steps, sent = policy.calls, len(env.actions), len(said)
            moved = call("manipulate", subtask=1, target=node, max_chunks=1)
            check_views(moved, wrists=True)
            result = moved.data["log"]["result"]
            assert not {"grasped", "grip"} & set(result) and result["gripper_width"] and result["subtask"] == 1
            pending = dict(subtask=1, name=names[0], attempt=1)
            assert moved.data["pending_judgment"] == pending and moved.data["subtasks"][0]["attempts"] == 1
            assert call("rotate", reject=True).data["pending_judgment"] == pending
            commit(edit)
            for name, kwargs in (("rotate", {}), ("set_subtasks", dict(subtasks=names)),
                                 ("manipulate", dict(subtask=1, target=node)), ("adjust_torso", lower),
                                 ("declare_payload", dict(arm="left", state="empty")),
                                 ("set_gripper", dict(arm="left", gripper=-1)),
                                 ("move_delta", dict(arm="left", dxyz=[0, 0, .05]))):
                assert "judge_manipulation" in call(name, reject=True, **kwargs).data["error"]
            assert call("read_scene_graph").data["pending_judgment"] == pending
            call("get_bev")
            assert policy.calls == calls + 1 and len(env.actions) == steps + 16 and len(said) == sent
            refused = call("judge_manipulation", reject=True, success=True, left="holding", right="holding").data
            assert "left" in refused["error"] and refused["pending_judgment"] == pending and len(said) == sent
            judged = call("judge_manipulation", success=False, left="empty", right="holding", note="rim slipped").data
            # Only the hand whose statement is new reaches the simulator.
            assert said[sent:] == [("left", "empty")] and judged["pending_judgment"] is None
            assert judged["judged"] == dict(id=1, name=names[0], done=False, attempts=1)
            call("judge_manipulation", reject=True, success=True, left="empty", right="holding")
            again = call("manipulate", subtask=1, target=node, max_chunks=1).data
            assert again["subtasks"][0]["attempts"] == 2 and again["review_required"]
            # A judgment and a checklist revision need no committed frame. Motion still does.
            done = call("judge_manipulation", success=True, left="empty", right="holding").data
            assert len(said) == sent + 1 and done["judged"] == dict(id=1, name=names[0], done=True, attempts=2)
            revised = call("set_subtasks", subtasks=[names[0], "put can 2 in the bin"]).data["subtasks"]
            assert revised == [done["judged"], dict(id=2, name="put can 2 in the bin", done=False, attempts=0)]
            call("rotate", reject=True)
            commit(edit)
            assert call("observe").data["subtasks"] == revised == call("read_scene_graph").data["subtasks"]
            rows = [json.loads(line) for line in (root / "judge/session/scene/subtasks.jsonl").read_text().splitlines()]
            assert [row["event"] for row in rows] == ["set", "attempt", "judgment", "attempt", "judgment", "set"]
            assert rows[2]["hands"] == dict(left="empty", right="holding") and rows[2]["note"] == "rim slipped"
            # The Agent opens a gripper itself: 15 held steps, that finger only, and the opened hand is stated empty.
            steps, sent = len(env.actions), len(said)
            check_views(call("set_gripper", arm="right", gripper=-1), wrists=True)
            assert len(env.actions) == steps + 15 and said[sent:] == [("right", "empty")]
            assert env.last_obs["hold_action"][22] == 1. and all(a[22] == 1. and not a[:3].any() for a in env.actions[steps:])

            # Hand steps chain without a commit. Its own arm step: the servo holds both gripper commands and returns the hand in the detections' frame.
            def servo(arm, step, quat, in_base):
                hand = env.last_obs["eef_in_base" if in_base else "eef_pose"][arm]
                hand[:3] = np.add(hand[:3], step).tolist()
                return [.2] * 7

            env.arm_joint_targets = servo
            steps, height = len(env.actions), env.last_obs["eef_pose"]["left"][2]
            lifted = call("move_delta", arm="left", dxyz=[0, 0, .06])
            check_views(lifted, wrists=True)
            assert lifted.data["log"]["result"]["ok"] and len(env.actions) == steps + 3 and len(said) == sent + 1
            assert all(a[14] == env.actions[steps - 1][14] and a[22] == 1. for a in env.actions[steps:])
            assert lifted.data["hand_xyz"]["left"][2] == round(height + .06, 3)
            assert lifted.data["review_required"]
            # HV_BASE_FRAME=1: the same tools in the robot's base frame. The map pose only converts measured pixels.
            with patch.dict(os.environ, HV_BASE_FRAME="1"):
                robot_kit, robot_system, _ = create(root / "robot_frame", TestEnv(), Policy())
                texts = {t.name: t.description + json.dumps(t.input_schema) for t in robot_kit.list_tools()}
                assert "robot frame" in robot_system and "world frame" not in robot_system
                assert all("robot" in texts[n] and "world" not in texts[n].lower() for n in ("move_to", "move_delta"))
                env.last_obs["eef_in_base"] = {a: [.4, y, .6, 0., 0., 0., 1.] for a, y in (("left", .2), ("right", -.2))}
                env.last_obs["base_frame"] = [1., 2., 0., 0., 0., 2 ** -.5, 2 ** -.5]  # at (1, 2), facing +y
                world = dict(env.last_obs["eef_pose"])
                reached = call("move_delta", arm="left", dxyz=[.04, 0, 0]).data
                assert reached["hand_xyz"] == dict(left=[.44, .2, .6], right=[.4, -.2, .6])
                assert reached["log"]["result"]["ok"] and env.last_obs["eef_pose"] == world
                measured = call("back_project_batch", pixels=[[5, 9], [300, 0]]).data
                assert measured["results"][0] == dict(pixel=[5, 9], robot_xyz=[7., -4., 1.], valid=True, error=None)
                assert measured["results"][1]["robot_xyz"] is None and measured["summary"]["median_xyz"] == [7., -4., 1.]
            # HV_ARM_KEEP_WRIST=1: one sentence more on move_to and move_delta, the same in either frame and order.
            with patch.dict(os.environ, HV_ARM_KEEP_WRIST="1"):
                kept_kit = create(root / "keep_wrist", TestEnv(), Policy())[0]
                with patch.dict(os.environ, HV_BASE_FRAME="1"):
                    both_kit = create(root / "keep_wrist_robot", TestEnv(), Policy())[0]
            plain, robot, kept, both = ({t.name: (t.description, t.input_schema) for t in k.list_tools()}
                                        for k in (kit, robot_kit, kept_kit, both_kit))
            assert plain.keys() == robot.keys() == kept.keys() == both.keys()
            for name in plain:
                extra = f" {KEEP_WRIST}" if name in ("move_to", "move_delta") else ""
                assert kept[name] == (plain[name][0] + extra, plain[name][1]), name
                assert both[name] == (robot[name][0] + extra, robot[name][1]), name
                assert both[name][0] == _robot_frame(kept[name][0]), name
            assert f"(about {round(np.degrees(TURN_STEP_RAD))} degrees)" in KEEP_WRIST  # the text follows the limit
            # A hand stated as holding stops once its wrist is past one servo step's turn (0.1 rad). The stub servo,
            # called exactly as before the switch, turns every wrist 4 degrees a step.
            arm_env, calls = TestEnv(), []
            arm_env.last_obs.update(hands=dict(left=dict(declared="holding"), right=dict(declared="empty")),
                                    eef_pose=dict(left=[.4, .2, .6, 0., 0., 0., 1.],
                                                  right=[.4, -.2, .6, 0., 0., 0., 1.]))

            def turning(arm, step, quat, in_base):
                calls.append(arm)
                hand = arm_env.last_obs["eef_pose"][arm]
                hand[:3] = np.add(hand[:3], step).tolist()
                angle = 2 * np.arctan2(hand[5], hand[6]) + np.radians(4)
                hand[3:] = [0., 0., np.sin(angle / 2), np.cos(angle / 2)]
                return [.2] * 7

            arm_env.arm_joint_targets = turning
            prims = SlamPrimitives(arm_env, Policy(), INSTRUCTION)
            with patch.dict(os.environ, HV_ARM_KEEP_WRIST="1"):
                held, empty = [prims.move_delta(dxyz=[0, 0, .1], arm=arm).data for arm in ("left", "right")]
            off = prims.move_delta(dxyz=[0, 0, .1], arm="left").data
            assert (held["ok"], held["steps"], held["final_dist"], held["wrist_turn_deg"]) == (False, 2, .06, 8.)
            assert empty["ok"] and empty["steps"] == 5 and empty["wrist_turn_deg"] == 20.
            assert off["ok"] and off["steps"] == 5 and off.keys() == held.keys() - {"wrist_turn_deg"}
            assert calls == ["left"] * 2 + ["right"] * 5 + ["left"] * 5
            # HV_ARM_LAST_STEP=1 swaps one passage of the checklist, in either frame. HV_ARM_KEEP_WRIST=1 adds none.
            task_vars = dict(mode="explore", task_name=TASK, session_max=1, explore_attempts_per_session=1)
            for frame in ("0", "1"):
                with patch.dict(os.environ, HV_BASE_FRAME=frame):
                    default = system_prompt(task_vars)
                    with patch.dict(os.environ, HV_ARM_LAST_STEP="1"):
                        last = system_prompt(task_vars)
                    with patch.dict(os.environ, HV_ARM_KEEP_WRIST="1"):
                        assert system_prompt(task_vars) == default
                checklist = default["Subtask checklist"]
                assert last.keys() == default.keys()
                assert [k for k in last if last[k] != default[k]] == ["Subtask checklist"]
                assert LAST_STEP[0] in checklist and LAST_STEP[1] not in checklist
                assert last["Subtask checklist"] == checklist.replace(*LAST_STEP)
            # HV_OWN_RECIPE=1 adds the same lines after one sentence of the checklist, whatever the other two switches.
            added = OWN_RECIPE[1].removeprefix(OWN_RECIPE[0])
            for frame, step in [(f, s) for f in "01" for s in "01"]:
                with patch.dict(os.environ, HV_BASE_FRAME=frame, HV_ARM_LAST_STEP=step):
                    without = system_prompt(task_vars)
                    with patch.dict(os.environ, HV_OWN_RECIPE="1"):
                        recipe = system_prompt(task_vars)
                head, tail = without["Subtask checklist"].split(OWN_RECIPE[0])
                assert recipe.keys() == without.keys() and added.startswith("\nTo put") and added not in tail
                assert [k for k in recipe if recipe[k] != without[k]] == ["Subtask checklist"]
                assert recipe["Subtask checklist"] == head + OWN_RECIPE[0] + added + tail
            with patch.dict(os.environ, HV_OWN_RECIPE="1"):
                recipe_kit = create(root / "own_recipe", TestEnv(), Policy())[0]
            assert {t.name: (t.description, t.input_schema) for t in recipe_kit.list_tools()} == plain
            assert "world frame" in system and "world" in next(t for t in kit.list_tools() if t.name == "move_to").description
            call("declare_payload", arm="left", state="empty")
            # Everything else still waits for the latest frame to be committed.
            for name, kwargs in (("rotate", {}), ("adjust_torso", lower), ("manipulate", dict(subtask=2, target=node)),
                                 ("tuck_arms", {}), ("get_bev", {})):
                if name in tools:
                    assert "Commit step" in call(name, reject=True, **kwargs).data["error"], name
            commit(edit)
            # With no pi0.5 call waiting, the Agent judges its own work by naming the subtask.
            call("judge_manipulation", reject=True, success=True, left="empty", right="empty")
            own = call("judge_manipulation", success=True, left="empty", right="empty", subtask=2).data["judged"]
            assert own == dict(id=2, name="put can 2 in the bin", done=True, attempts=0)
            rows = [json.loads(line) for line in (root / "judge/session/scene/subtasks.jsonl").read_text().splitlines()]
            assert [row["event"] for row in rows[-4:]] == ["set_gripper", "move_delta", "move_delta", "judgment"]
            assert rows[-1]["own"]
            # finish is read-only, so an unjudged call cannot trap the end of an episode.
            call("manipulate", subtask=2, target=node, max_chunks=1)
            commit(edit)
            assert call("finish", status="stuck", summary="End of CPU test.").data["_finish"]
            # The flow audit accepts the two frames left uncommitted between the chained hand steps, and no other.
            publish = root / "judge/publish"
            publish.mkdir()
            states = json.loads((root / "judge/session/states.json").read_text())
            (publish / "states.json").write_text(json.dumps(states))
            publish_unified(root / "judge/session", publish, {"steps": env.last_obs["step"]}, root / "judge")
            flow = json.loads((publish / "flow.json").read_text())
            assert flow["synchronized"] and flow["commits"] == len(states["steps"]) - 2
            gap = next(i for i, s in enumerate(states["steps"]) if (s.get("command") or {}).get("action") == "move_delta")
            states["steps"][gap]["command"]["action"] = "rotate"
            (publish / "states.json").write_text(json.dumps(states))
            publish_unified(root / "judge/session", publish, {"steps": env.last_obs["step"]}, root / "judge")
            assert not json.loads((publish / "flow.json").read_text())["synchronized"]
            print("Agent-judged outcome, subtask attempts, judgment gate, hand statements and guard OK")


def check_known(root):
    """HV_NAV_KNOWN: each plan gets the boxes of known nodes with no relation, less those the Agent ignores."""
    variables = dict(mode="explore", task_name=TASK, session_max=1, explore_attempts_per_session=1)
    plain = system_prompt(variables)
    tools = {t.name: (t.description, t.input_schema)
             for t in create(root / "plain", TestEnv(), Policy())[0].list_tools()}
    env = TestEnv()
    seen = env.scene_observation

    def boxed():
        frame = seen()
        for i, det in enumerate(frame["detections"]):
            det.update(lo=[.3 * i - .05, .15, 0.], hi=[.3 * i + .05, .25, .1])
        return frame

    env.scene_observation = boxed
    with patch.dict(os.environ, HV_NAV_KNOWN="1"):
        prompt = system_prompt(variables)
        kit = create(root / "known", env, Policy())[0]
    # Only the navigation text and navigate_bev's ignore are new.
    assert [k for k in prompt if prompt[k] != plain[k]] == ["Navigation"] and "ignore" not in plain["Navigation"]
    assert prompt["Navigation"].startswith(plain["Navigation"]) and "navigate_bev's ignore" in prompt["Navigation"]
    known = {t.name: (t.description, t.input_schema) for t in kit.list_tools()}
    assert "ignore" in known["navigate_bev"][1]["properties"] and "ignore" not in tools["navigate_bev"][1]["properties"]
    assert known.keys() == tools.keys() and all(known[k] == tools[k] for k in tools if k != "navigate_bev")

    def call(name, reject=False, **args):
        result = kit.execute_tool(name, args)
        assert result.is_error == reject, (name, result.data)
        return result.data

    def commit(edits=()):
        return call("update_scene_graph", step=env.last_obs["step"], edits=list(edits))

    assert all("lo" not in d and "hi" not in d for d in call("observe")["detections"])
    commit([dict(obs=i, node="new") for i in range(3)] + [dict(obs=3, node="new", relation="in trash_can_1")])
    for _ in range(12):
        call("rotate")
        commit()
    evidence = kit.scene.evidence
    assert all("lo" in evidence[k] for k in ("trash_can_1", "door_1", "soda_can_1", "soda_can_2"))
    expected = [[evidence[k]["lo"], evidence[k]["hi"]] for k in ("trash_can_1", "door_1")]
    call("get_bev")
    col, row = kit._board._pixel([1.4, 0.])
    call("navigate_bev", reject=True, map_step=kit.scene.through, row=row, col=col, ignore=["soda_can_9"])
    view = call("navigate_bev", map_step=kit.scene.through, row=row, col=col, ignore=["soda_can_1"])
    assert view["navigation_paused"]
    commit()
    # A refused selection leaves the paused route and its ignore as they were.
    call("navigate_bev", reject=True, map_step=-1, row=row, col=col, ignore=["trash_can_1"])
    while view["navigation_paused"]:
        view = call("continue_navigation")
        commit()
    assert view["log"]["result"]["reason"] == "arrived"
    assert len(env.boxes) > 2 and all(boxes == expected for boxes in env.boxes), env.boxes
    # Reachable only without the known boxes: say so, with the closest approach.
    call("get_bev")
    col, row = kit._board._pixel([0., 1.4])
    env.slam_path = lambda xy, tol, yaw=None, body=True, known=None: [[xy[0], xy[1] - .3]] if known else [list(xy)]
    refused = call("navigate_bev", reject=True, map_step=kit.scene.through, row=row, col=col)
    assert refused["known_objects_block"] and refused["closest"]["short_m"] == .3, refused
    print("Known low objects: ignore, relation, paused routes, refusal and unchanged surface without the switch OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, **FLAGS, HV_POSE_ICL="0", HV_TORSO_POSTURE="0"):
        check_last_waypoint()
        check(Path(tmp))
        check_known(Path(tmp))
