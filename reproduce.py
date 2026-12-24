"""Recompute the main numbers of the SceneRUA report from the per-episode results.

    python reproduce.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
METHODS = [("pi05", "pi0.5"), ("harness_vla", "Harness VLA"), ("scenerua", "SceneRUA")]

rows = list(csv.DictReader(open(DATA / "episodes.csv", encoding="utf-8")))
by = defaultdict(dict)
for r in rows:
    by[r["method"]][r["task"], int(r["instance"])] = r
episodes = sorted(by["scenerua"])
q = {m: np.array([float(by[m][e]["q_score"]) for e in episodes]) for m, _ in METHODS}
ok = {m: np.array([by[m][e]["success"] == "1" for e in episodes]) for m, _ in METHODS}

print("Table 1: Q-score / success rate (%)")
print(f"{'task':28s}" + "".join(f"{n:>18s}" for _, n in METHODS))
for task in dict.fromkeys(r["task"] for r in rows):
    k = np.array([e[0] == task for e in episodes])
    print(f"{task:28s}" + "".join(f"{q[m][k].mean():>10.3f} /{100 * ok[m][k].mean() + 1e-9:6.1f}" for m, _ in METHODS))
print(f"{'average':28s}" + "".join(f"{q[m].mean():>10.3f} /{100 * ok[m].mean() + 1e-9:6.1f}" for m, _ in METHODS))

# spread: bootstrap over the ten instances within each task
tasks = np.array([e[0] for e in episodes])
rng = np.random.default_rng(0)
draws = [rng.choice(np.flatnonzero(tasks == t), (50000, int((tasks == t).sum()))) for t in sorted(set(tasks))]
index = np.concatenate(draws, axis=1)
ci = lambda v, f="%.3f": f"[{f}, {f}]" % tuple(np.percentile(v[index].mean(1), [2.5, 97.5]))
print("\n95% bootstrap intervals (instances resampled within each task)")
for m, n in METHODS:
    print(f"  {n:12s} Q-score {ci(q[m])}   success rate {ci(100.0 * ok[m], '%.1f')}")

# paired comparison with the policy alone
ours, base = ok["scenerua"], ok["pi05"]
a, b = int((ours & ~base).sum()), int((base & ~ours).sum())
p = min(1.0, 2 * sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))
diff = q["scenerua"] - q["pi05"]
print(f"\nSceneRUA - pi0.5: {diff.mean():.3f} {ci(diff)}; only SceneRUA solves {a}, only pi0.5 solves {b}, exact McNemar p = {p:.1e}")

# efficiency
col = lambda m, c: np.array([float(by[m][e][c]) for e in episodes])
for m, n in (("pi05", "pi0.5"), ("scenerua", "SceneRUA")):
    print(f"{n:10s} drives {col(m, 'drive_m').sum() / ok[m].sum():.1f} m per solved task")
both = ours & base
print(f"{both.sum()} instances solved by both: policy steps {col('scenerua', 'policy_steps')[both].mean():.0f} vs {col('pi05', 'policy_steps')[both].mean():.0f}, "
      f"driving {col('scenerua', 'drive_m')[both].mean():.1f} m vs {col('pi05', 'drive_m')[both].mean():.1f} m")

print("\nExperience ablation (instance 4 of each task)")
for r in csv.DictReader(open(DATA / "experience_ablation.csv", encoding="utf-8")):
    print(f"  {r['experience']:28s} Q {float(r['q_score']):.3f}  solved {r['solved']}/{r['episodes']}  completed calls {r['completed_calls']}/{r['policy_calls']} ({100 * int(r['completed_calls']) / int(r['policy_calls']):.0f}%)")
