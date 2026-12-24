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
"""Memory layer 2: the preset scene vocabulary, 12 broad classes (user 2026-12-14; replaces the 49 fine names of the
morning). The always-on names of the scene-level graph: a node with one of these labels is scene (kept across
episodes) by default. With SAM3 these are the standing prompts; with the simulator's instance segmentation (today)
``covers`` gives the class SAM3 would give each category. Classes are coarse on purpose: two nodes of one class
(a dining table and a coffee table) are told apart by the region and description the agent writes on them.

Not here (the agent adds them as search terms when a task needs them, and may mark such a node as scene):
microwave, dishwasher, washer, dryer, bathtub, shower, bench, booth, stairs and landmarks (tv, plants,
lamps, trees, cars, pool). Task objects and task containers move between instances. A drawer is part of a cabinet.
"""

# name: (kind, may_move, BEHAVIOR categories it covers)
#   kind     surface: things are put on it; storage: on or in it; appliance, fixture, seating, passage (doors)
#   may_move the robot can push it out of place, so its remembered position needs a look before use
SCENE_VOCAB = {
    "table": ("surface", True, ("breakfast_table", "pedestal_table", "coffee_table", "desk", "conference_table",
                                "commercial_kitchen_table")),
    "chair": ("seating", True, ("straight_chair", "swivel_chair", "eames_chair", "garden_chair", "armchair", "taboret",
                                "ottoman")),
    "sofa": ("seating", False, ("sofa",)),
    "bed": ("surface", False, ("bed",)),
    "counter": ("surface", False, ("countertop", "bar")),
    "cabinet": ("storage", False, ("bottom_cabinet", "bottom_cabinet_no_top", "metal_bottom_cabinet", "top_cabinet",
                                   "nightstand", "wardrobe")),
    "shelf": ("storage", False, ("shelf", "bookcase", "hall_tree")),  # hall_tree: the rack of task 22 (shoes)
    "refrigerator": ("appliance", False, ("fridge", "freezer")),
    "sink": ("fixture", False, ("drop_in_sink", "furniture_sink", "wall_mounted_sink", "commercial_kitchen_sink",
                                "tabletop_sink", "pedestal_sink", "multi_station_furniture_sink")),
    "stove": ("appliance", False, ("stove", "burner", "flat_top_grill", "oven")),
    "door": ("passage", False, ("door", "sliding_door", "garage_door", "elevator_door")),
    "toilet": ("fixture", False, ("toilet", "urinal")),
}  # fmt: skip

# Ground-truth segmentation stand-in: category -> the scene class SAM3 would give it.
CATEGORY_TERM = {category: name for name, (*_, covers) in SCENE_VOCAB.items() for category in covers}
assert len(CATEGORY_TERM) == sum(len(v[2]) for v in SCENE_VOCAB.values()), "a category is under two scene classes"


def initial_terms(task_name):
    """Shared public instruction nouns, replaceable by the agent before its first action."""
    return ["soda can", "trash can"] if task_name == "picking_up_trash" else []


def kind(label: str) -> str | None:
    entry = SCENE_VOCAB.get(label)
    return entry[0] if entry else None


def may_move(label: str) -> bool:
    entry = SCENE_VOCAB.get(label)
    return bool(entry and entry[1])
