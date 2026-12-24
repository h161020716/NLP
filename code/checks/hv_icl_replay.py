"""Offline state lookup for comparison with phase lookup. No runtime actions or progress inference."""

from collections import Counter

from robots.behavior.phase_state import transition_index as transition_index


def query_state(index, placed, hands, payload):
    """Return compact evidence. Do not infer a release, a successful placement or a hand identity."""
    if placed is None or hands == "unknown" or (hands != "empty" and not payload):
        return dict(status="check_state")
    matches = index.get((placed, hands, payload or hands), [])
    if not matches:
        return dict(status="no_match")
    counts = Counter((phase, skill) for phase, skill, _ in matches)
    candidates = []
    for (phase, skill), count in counts.most_common(3):
        poses = [pose for i, name, pose in matches if (i, name) == (phase, skill)]
        candidates.append(dict(phase=phase, skill=skill, n=count, after=dict(Counter(p["after"] for p in poses)),
                               examples=[[p["episode"], p["frame"]] for p in poses[:3]]))
    return dict(status="reference", n=len(matches), candidates=candidates)
