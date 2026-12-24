"""Training-only phase index and causal hand observations. No policy actions or simulator truth."""

import os
import re
from collections import Counter, defaultdict

from robots.behavior.gripper import GRIPPER_EMPTY_M, GRIPPER_OPEN_M, tri_enabled

SIDES = ("left", "right")


def enabled():
    return bool(os.getenv("HV_TASK_ICL")) and os.getenv("HV_PHASE_STATE") == "1"


def panel_enabled():
    return enabled() or tri_enabled()


def category(value):
    label = re.sub(r"_\d+$", "", (value or "").strip().lower().replace(" ", "_"))
    return {"soda_can": "can_of_soda", "shoe_rack": "hall_tree", "shelf": "hall_tree"}.get(label, label)


def evidence(command, width, stable, hint=None, binding="unbound", since=None, declared=None, tracker=None):
    """On old traces only command age is available. Do not invent width stability."""
    if command > 0:
        grip = "empty"
    elif command == 0 or width >= GRIPPER_OPEN_M or .001 <= width <= GRIPPER_EMPTY_M:
        grip = "uncertain"
    else:
        grip = "held" if width > GRIPPER_EMPTY_M else "empty"
    if (declared == "held" and grip != "held") or (declared == "empty" and grip != "empty"):
        grip = "uncertain"
    if binding != "unbound" and grip == "empty":
        grip = "uncertain"
    if tracker is not None:
        command, grip = tracker.command, tracker.grip
    return dict(command="close" if command < 0 else "open" if command > 0 else "neutral",
                width_mm=round(1000 * width, 3), command_steps=tracker.age if tracker else stable,
                stable_steps=tracker.stable if tracker else None, grip=grip, hint=category(hint) or None,
                confirmed=bool(hint and binding == "confirmed"), binding=binding, since=since, declared=declared)


def signature(panel, placed):
    hands = "".join(k for k, s in zip("LR", SIDES) if panel[s]["grip"] == "held")
    uncertain = any(panel[s]["grip"] == "uncertain" or
                    panel[s].get("declared") not in (None, panel[s]["grip"]) for s in SIDES)
    sig = dict(hands="unknown" if uncertain else hands or "empty", placed=placed,
               hints={k: panel[s]["hint"] for k, s in zip("LR", SIDES) if k in hands},
               unverified=[k for k, s in zip("LR", SIDES) if k in hands and not panel[s]["confirmed"]])
    if uncertain:
        # Keep positives and negatives for the other hand. A near-limit, verified egg is a useful
        # visual hint even when the width alone cannot establish a grasp.
        sig["known"] = {}
        for k, s in zip("LR", SIDES):
            hand = panel[s]
            if hand["grip"] != "uncertain" and hand.get("declared") in (None, hand["grip"]):
                sig["known"][k] = hand["grip"] == "held"
            elif hand.get("hint"):
                sig["hints"][k] = hand["hint"]
                sig["unverified"].append(k)
    return sig


class ReleaseHistory:
    """Count observed transitions from holding to an open command, never infer task completion."""

    def __init__(self):
        self.placed = 0
        self.held = {}

    def update(self, panel):
        opened = []
        for side in SIDES:
            hand = panel[side]
            if hand["grip"] == "held":
                self.held[side] = hand["hint"]
            if hand["command"] == "open" and side in self.held:
                opened.append(self.held.pop(side))
        # A simultaneous release can be a single bimanual placement. Keep the conservative estimate.
        self.placed += len(set(opened))
        return signature(panel, self.placed)


def transition_index(book):
    """Index real transitions by the number of preceding place annotations, including intermediate places."""
    placed = Counter()
    index = defaultdict(list)
    for phase, skills in sorted(book["phases"].items(), key=lambda item: int(item[0])):
        for skill, groups in skills.items():
            for hands, group in groups.items():
                if "poses" not in group:
                    raise ValueError("Rebuild the task book with the per-demo pose index")
                for pose in group["poses"]:
                    ep = pose["episode"]
                    index[placed[ep], hands, pose["payload"]].append((int(phase), skill, pose))
                    placed[ep] += int(skill.startswith("place "))
    return dict(index)


def payload_map(payload):
    return dict(item.split("=", 1) for item in payload.split(",") if "=" in item)


def targets(skill):
    words = skill.split()
    if skill.startswith("pick up "):
        return {words[2]}
    if skill.startswith("place "):
        # The carried item may itself be a destination in another phase, e.g. the bin.
        return {words[3], words[-1]} if len(words) >= 4 else set()
    return set()


class PhaseIndex:
    def __init__(self, book):
        self.book = book
        self.groups = []
        index = transition_index(book)
        prev = {(p["episode"], phase): (skill, p["after"])
                for rows in index.values() for phase, skill, p in rows}
        self.preceding = {}
        for (placed, hands, payload), rows in index.items():
            by_skill = defaultdict(list)
            for phase, skill, pose in rows:
                by_skill[phase, skill].append(pose)
            for (phase, skill), poses in by_skill.items():
                if phase > 1:
                    counts = Counter(prev[p["episode"], phase - 1] for p in poses)
                    self.preceding[phase, skill, placed, hands, payload] = counts.most_common(1)[0][0]
                self.groups.append(dict(phase=phase, skill=skill, placed=placed, hands=hands, payload=payload,
                                        n=len(poses), after=Counter(p["after"] for p in poses)))

    def candidates(self, sig):
        """Rank exact grip matches by observed release count, hints and support. Keep competing branches."""
        def rank(g):
            labels = payload_map(g["payload"])
            hits = sum(bool(v) and labels.get(k) == v for k, v in sig["hints"].items())
            wrong = sum(bool(v) and labels.get(k) not in (v, None, "?") for k, v in sig["hints"].items())
            unlikely = sum((k in g["hands"]) != held for k, held in sig.get("known", {}).items())
            return unlikely, wrong, abs(g["placed"] - sig["placed"]), -hits, -g["n"], g["phase"], g["skill"]

        pool = [g for g in self.groups if g["hands"] != "unknown"
                and sig["hands"] in ("unknown", g["hands"])]
        ranked = sorted(pool, key=rank)[:2]
        if len(ranked) < 2 and sig["unverified"]:
            rest = [g for g in self.groups if g["hands"] not in (sig["hands"], "unknown")]
            ranked += [dict(g, relaxed=True) for g in sorted(rest, key=rank)[:2 - len(ranked)]]
        return ranked

    def for_target(self, target, sig):
        """Use the target category and prior place count, never the future result of the invocation."""
        label = category(target)
        names = {"gym_shoe", "sandal"} if label == "shoe" else {label}
        pool = [g for g in self.groups if targets(g["skill"]) & names]
        if not pool or not label:
            return []
        # The bin/basket may be both the pickup and a subsequent destination. When carried,
        # include its own floor placement, even if the Agent is still finishing the lift.
        carry = label in sig["hints"].values()
        put_down = [g for g in self.groups if g["skill"].startswith(f"place {label} on ")]
        if put_down and sig["hints"]:
            # At a bin with both hands occupied the target can also mean "put an item in the bin".
            # Keep placements at the observed count. Do not infer a bin pickup from a missing label.
            placing = [g for g in pool if g["skill"].startswith("place ")]
            if any(g["skill"].split()[1] in sig["hints"].values() for g in placing):
                # A vessel can be the target for depositing an item even if an earlier release
                # went unobserved. Do not turn that into a new pickup of the vessel.
                pool = placing
            elif carry or all(v is None for v in sig["hints"].values()):
                pool = placing + put_down
        exact = [g for g in pool if g["placed"] == sig["placed"]]
        return exact or pool

    def assess(self, target, sig):
        pool = self.for_target(target, sig)
        if not pool:
            return dict(status="unknown", reason="target_missing" if not target else "target_ambiguous")
        # Consider all plausible pickup/placement phases for this target. A first and second pickup
        # can share a place count. A normal entry to either must not cause a warning.
        branches = defaultdict(list)
        for g in pool:
            branches[g["phase"], g["skill"]].append(g)
        options = []
        for groups in branches.values():
            counts = Counter()
            for g in groups:
                counts[g["hands"]] += g["n"]
            total = sum(counts.values())
            best = max(groups, key=lambda g: g["n"])
            match = counts[sig["hands"]] if sig["hands"] != "unknown" else 0
            known = total - counts["unknown"]
            common = max((v for k, v in counts.items() if k != "unknown"), default=0)
            size = len(sig["hands"].replace("empty", ""))
            different_size = max((counts["empty"] if size != 0 else 0,
                                  counts["L"] + counts["R"] if size != 1 else 0,
                                  counts["LR"] if size != 2 else 0))
            incompatible = sum(g["n"] for g in groups if g["hands"] == sig["hands"] and any(
                v and k not in sig["unverified"] and payload_map(g["payload"]).get(k) not in (None, "?", v)
                for k, v in sig["hints"].items()))
            if sig["hands"] == "unknown":
                verdict, reason = "unknown", "uncertain_grip"
            elif incompatible * 10 >= 9 * total:
                verdict, reason = "mismatch", "entry_payload"
            elif incompatible and incompatible == match:
                verdict, reason = "unknown", "mixed_payloads"
            elif match and match * 10 > total:
                verdict, reason = "consistent", "entry_seen"
            elif known * 10 < 9 * total:
                verdict, reason = "unknown", "demo_hands_unknown"
            elif max(common, different_size) * 10 >= 9 * total:
                verdict, reason = "mismatch", "entry_hands"
            else:
                verdict, reason = "unknown", "mixed_entries"
            options.append(dict(status=verdict, reason=reason, phase=best["phase"], skill=best["skill"],
                                expected=dict(counts), n=total, matched=match))
        answer = min(options, key=lambda x: (["consistent", "unknown", "mismatch"].index(x["status"]),
                                              -x["matched"], -x["n"], x["phase"]))
        answer["warn"] = answer["status"] == "mismatch" and not sig["unverified"]
        return answer

    @staticmethod
    def condition(skill, hands):
        name = {"empty": "both hands empty", "L": "only left holding", "R": "only right holding",
                "LR": "both hands holding", "unknown": "grip unresolved"}[hands]
        goal = skill.removeprefix("place ")
        if skill.startswith("pick up "):
            goal = skill.split()[2] + " lifted"
        return f"Check {goal} and {name} in the views."

    def brief(self, g):
        after, count = g["after"].most_common(1)[0]
        item = dict(phase=g["phase"], skill=g["skill"], entry=g["payload"], n=g["n"], exit={after: count})
        if g.get("relaxed"):
            item["different_grip"] = True
        return item

    def card(self, g, detail=False):
        hand = g["after"].most_common(1)[0][0]
        data = {k: g[k] for k in ("phase", "skill", "hands", "payload", "placed", "n")}
        if g.get("relaxed"):
            data["different_grip"] = True
        data["after"] = dict(g["after"])
        data["done_if"] = self.condition(g["skill"], hand)
        if detail:
            key = tuple(g[k] for k in ("phase", "skill", "placed", "hands", "payload"))
            data["previous"] = self.condition(*self.preceding[key]) if key in self.preceding else "start"
            raw = self.book["phases"][str(g["phase"])][g["skill"]][g["hands"]]
            data["hand_xy_m_at_start"] = {
                event: edge["start"]["xyz"][1][:2] for event, edge in raw.get("edges", {}).items()
                if edge.get("start", {}).get("n", 0) >= 5
            }
            data["next"] = Counter(raw.get("next", {})).most_common(2)
            for when in ("start", "arrival"):
                if raw.get(when, {}).get("n", 0) >= 5:
                    data[when] = {k: raw[when][k][1] for k in ("crouch", "tilt_deg")}
        return data

    def query(self, phase, hands, skill, payload, sig):
        choices = [g for g in self.groups if g["phase"] == phase and (not skill or g["skill"] == skill)]
        options = self.candidates(sig)
        out = dict(state=sig, phase=phase)
        if not choices:
            return dict(out, status="unknown_phase_or_skill", state_candidates=[self.brief(g) for g in options])
        # Never silently substitute a different phase, grip or declared payload.
        compatible = [g for g in choices if hands in ("unknown", g["hands"])
                      and (not payload or g["payload"] == payload)]
        def fit(g):
            expected = payload_map(g["payload"])
            wrong = any(v and k not in sig["unverified"] and expected.get(k) not in ("?", None, v)
                        for k, v in sig["hints"].items())
            return sig["hands"] not in ("unknown", g["hands"]), wrong, g["placed"] != sig["placed"]

        selected = min(compatible or choices, key=lambda g: (*fit(g), -g["n"]))
        conflict = not compatible or any(fit(selected))
        uncertain = sig["hands"] == "unknown" or sig["unverified"]
        out["status"] = "phase_state_mismatch" if conflict else "check_hands" if uncertain else "reference"
        out["requested"] = self.card(selected, True)
        if not compatible:
            out["no_exact_entry"] = dict(hands=hands, payload=payload)
        if conflict or uncertain or (not skill and len({g["skill"] for g in choices}) > 1):
            out["state_candidates"] = [self.brief(g) for g in options]
            out["requested"].pop("next")
            if options and conflict:
                xy = self.card(options[0], True)["hand_xy_m_at_start"]
                if xy:
                    out["state_candidates"][0]["hand_xy_m_at_start"] = xy
        return out

    def exit_check(self, assessment, sig, panel):
        matching = [g for g in self.groups if g["phase"] == assessment.get("phase")
                    and g["skill"] == assessment.get("skill")]
        if not matching:
            matching = self.candidates(sig)
        if not matching:
            return dict(status="no_reference", actual={s: panel[s]["grip"] for s in SIDES})
        g = min(matching, key=lambda g: (g["hands"] != sig["hands"], abs(g["placed"] - sig["placed"]), -g["n"]))
        expected = g["after"].most_common(1)[0][0]
        card = self.card(g)
        card["tentative"] = assessment["status"] != "consistent"
        card["placement"] = "verify visually"
        for hand, side in zip("LR", SIDES):
            want = "unknown" if expected == "unknown" else "held" if hand in expected else "empty"
            actual = panel[side]["grip"]
            match = None if want == "unknown" or actual == "uncertain" else want == actual
            card[side] = dict(expected=want, actual=actual, match=match)
        return card
