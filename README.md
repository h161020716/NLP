# SceneRUA: A Scene-Grounded Robot-Use Agent Harness for General Mobile Manipulation

**Question.** How much can a robot-use agent improve a frozen vision-language-action (VLA) policy on household mobile manipulation?

**Headline number.** On 80 episodes of eight BEHAVIOR-1K tasks, SceneRUA reaches a success rate of 58.8% (Q-score 0.757). The same frozen pi0.5 checkpoint alone reaches 23.8% (0.580).

This repository accompanies the course report of Group 127. It contains the source code of the system, the score of every episode, and the script that recomputes the reported numbers.

## Reproduce the tables

```bash
pip install -r requirements.txt
python reproduce.py
```

The script prints Table 1, the bootstrap intervals, the McNemar test, the efficiency numbers, and the experience ablation.

## Contents

| File | Content |
|---|---|
| `data/episodes.csv` | Q-score and success of 3 methods on 8 tasks x 10 instances; steps and driving distance for pi0.5 and SceneRUA |
| `data/experience_ablation.csv` | Results with 1, 10, and 200 demonstrations per task and with exploration notes |
| `reproduce.py` | Recomputes the reported numbers from these files |
| `code/` | Source code of the evaluated system, with its own [README](code/README.md) |

## Evaluation setup

- **Benchmark:** BEHAVIOR-1K, public test instances 0-9, simulator seed 0, one run per instance. Success and Q-score come from the simulator's goal checker.
- **Tasks:** picking_up_trash, hiding_Easter_eggs, putting_shoes_on_rack, putting_away_toys, dispose_of_glass, clean_up_broken_glass, collecting_aluminum_cans, dispose_of_batteries.
- **Step limit:** 1.5 times the mean demonstration length.
- **Models:** GPT-6.2-sol (medium reasoning effort) through the Codex SDK; pi0.5 fine-tuned on 1,600 demonstrations for 60,000 steps; SAM 3; FAST-LIO2.
- **Harness VLA** used an earlier pi0.5 checkpoint (30,000 steps), which alone reaches a Q-score of 0.426 and a success rate of 13.8%.
- **Hardware:** four NVIDIA RTX 6000D GPUs for the evaluation of SceneRUA.

## Not included

The pi0.5 weights, the raw episode logs, and the videos are not included. `reproduce.py` works from the recorded scores and does not rerun the simulation. Rerunning the episodes needs BEHAVIOR-1K, the weights, and the setup described in `code/README.md`.
