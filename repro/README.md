# VegaRUA replication materials

The 2 January 2027 release adds [seven paired comparisons against PyRUA-Lean](lean/README.md) with the model weights fixed on both sides. Run `python3 -IB lean/replay.py` to reproduce the [summary](lean/results.csv), [中文表](lean/results.zh.csv) and [group results](lean/groups.csv) from [all assigned pairs](lean/pairs.csv) using the Python standard library. The full audit also tests the controller changes on synthetic examples.

The 1 January 2027 release includes [five-benchmark results](benchmarks/README.md), [the full-grid Gemma evaluations](scale/README.md), [the three external task studies](external/README.md), [fixed rule policies](benchmarks/controllers/README.md) and [a corrected RoboTwin pilot](benchmarks/robotwin/README.md). The [English](benchmarks/results.csv) and [Chinese](benchmarks/results.zh.csv) tables have the same 23 endpoint rows. They overlap with the 31 December inventory and include reused episodes.

The 31 December 2026 release added the revised Qwen experiment and paired interface tests to the earlier public data. The [inventory check](release_check.py) reads the episode tables and verifies that every study has the expected conditions and unique keys.

## Run the audit

On Linux with Python 3.12, Bash and GNU patch, run the following in this directory.

```sh
python3 -m pip install -r requirements.txt
python3 -IB benchmarks/check.py
python3 -IB release_check.py
bash verify.sh
```

Install the [analysis packages](requirements.txt) in an isolated environment. The benchmark check reconstructs the 23 rows. The release check verifies the earlier 34,240-episode inventory, its condition counts and the reuse of Qwen completions. The shell command runs both checks and all statistical reports, rebuilds interface variants and tests synthetic controls. These CPU checks require no network, weights, inference server or simulator once the dependencies are installed.

## Which episodes enter the 31 December inventory?

| Directory | New episodes in this directory | What to inspect |
|---|---:|---|
| [closed](closed/README.md) | 16,000 | Original Qwen and Gemma 4, revised Gemma 4 and the four-perturbation LIBERO-PRO study |
| [paired](paired/README.md) | 3,840 | Original Gemma on the exact revised starts. The paired estimates also use 3,840 existing revised rows from closed |
| [replication](replication/README.md) | 4,800 | Revised Qwen3.8-27B on the 960 Fresh starts, including the failed primary replication and the separate completion result |
| [ablation](ablation/README.md) | 9,600 | 7,680 Gemma and 1,920 Qwen episodes. The Qwen comparison reuses 1,920 revised episodes from replication |
| **Total** | **34,240** | Accepted rows counted once within each run. Repeated experimental runs on the same start are distinct episodes |

The 960 Fresh resets cover 40 familiar tasks with 24 new layouts each. The model replication uses all five conditions per start. The paired original Gemma run uses four. Each arm of the ablation uses the two ordinary conditions. A contrast can reuse an accepted episode without increasing the inventory.

## Other records and code

- [History](history/README.md) describes 4,320 earlier controls and 54,525 sampled choices. It also checks historical comparisons with published SPARK and Free-RUA aggregates. The comparisons have different protocols and cannot support paired tests against those systems.
- [Diagnosis](diagnosis/README.md) supplies 2,168 original and 904 revised event records for attribution checks. These are observations within episodes.
- [Decisions](decisions/README.md) includes four complete questions, an adapter for a policy and reference statistics for the 368-question first-cell subset. The complete image bank is held separately.
- [Interface](interface/README.md) covers feedback logic, version checks, an offline pick example and 960 reset records. Use [the paired plotting script](paired/figures.py) with Matplotlib for the earlier Gemma figures.

See [origins and terms](TERMS.md) for software, record and image usage. The files support audits of simulated behavior. They exclude model weights, the full simulator, raw model conversations and the complete policy runtime.
