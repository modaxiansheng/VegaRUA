# VegaRUA results across five benchmarks

[Downloadable table](results.csv) · [中文验收表与结论边界](results.zh.csv) · [Rebuild the tables](check.py) · [Record definitions](../README.md)

The release contains **14 study groups and 23 endpoint rows**. Two suites have full assigned grids for two separate policies. Three additional benchmarks test specific tasks or a programming interface. All experiments use frozen weights. The sampling plans, observations and control policies differ, so there is no cross-benchmark average or leaderboard claim.

## Reproduce the tables

Use Linux with Python 3.12. From the `repro` directory, install [the pinned analysis requirements](../requirements.txt) in a clean environment. After installation the commands run offline.

```sh
python3 -IB benchmarks/check.py
python3 -IB benchmarks/check.py --csv > rebuilt.csv
cmp rebuilt.csv benchmarks/results.csv
bash verify.sh
```

The short check reconstructs every displayed count from compressed records, checks unique start and arm keys, recalculates controller summaries and compares both languages. The full check also runs the statistical analyses, inventory, renderer and interface tests. Keep assertions enabled. To verify an individual study, follow the links below.

## Paired programming agents

For each row the agent can act and request ordinary observations in both conditions. Text returns a candidate list. Show adds candidate images when a report qualifies. The comparison estimates the effect of making that interface available. Each fraction uses the indicated number of starts per condition.

| Benchmark and protocol | Text, ever | Show, ever | Text, valid finish | Show, valid finish |
| --- | ---: | ---: | ---: | ---: |
| LIBERO · Gemma 4, revised | 410/960 | 533/960 | 377/960 | 499/960 |
| LIBERO · Qwen3.8-27B, revised | 490/960 | 573/960 | 446/960 | 527/960 |
| LIBERO-PRO · Gemma 4, four perturbations | 350/800 | 408/800 | 329/800 | 386/800 |
| RoboTwin 2.0 · original route, two models | 29/930 | 26/930 | — | — |
| RoboTwin 2.0 · corrected pilot, two models | 20/100 | 21/100 | — | — |

**LIBERO.** The two revised agents use the same 960 assigned starts. Completion and sensitivity to the recommended object answer different questions. Qwen's completion increase is a secondary result. The reduction in sensitivity failed the prespecified test B (16.53 percentage points, task interval −0.43 to 35.09, p = .12433). See the [closed-loop tests](../closed/) and [replication](../replication/). The paired PRO comparison covers four perturbations. Its 800 show records also enter the 10,000-start evaluation below.

**RoboTwin 2.0.** The original programming study assigned two models and three conditions to each of 473 starts covering 50 clean tasks. Nine technical gaps excluded eight starts from all arms. The analysis retains 465 × 2 matched comparisons. A later audit found that all three arms had used RoboDojo kinematics and gripper readings. The recorded show–text difference was −0.32 points (p = .78125). It describes the faulty route only. The fixed-action block study below used the native motion path.

The [corrected pilot](robotwin/) used one **new** layout for each of the 50 tasks. Text, unmarked view and show completed 20, 18 and 21 of 100 assignments respectively. The show–text difference was +1.00 point (95% task interval −2.00 to +5.00, p = 1). Show versus unmarked view had a Holm-adjusted p = 1. Neither comparison met the joint criterion. Only 17 show assignments received a marked pair. Among those 17, both arms succeeded on three and both failed on 14. All three discordant pairs came from assignments with no marked pair. This exposure breakdown is descriptive. The two batches use different starts and cannot identify the effect of the repair.

## Full assigned grids

Each policy has one condition per grid. The base grid has four suites × ten tasks × 50 starts. PRO repeats this design for position, object, language, task and environment perturbations. The environment variant uses fixed generated states. The other four use distributed states. The counts below are within-policy descriptions. There is no full-grid text arm.

| Benchmark | Policy | Ever within budget | At exit | Valid finish | Technical gaps |
| --- | --- | ---: | ---: | ---: | ---: |
| LIBERO | Fixed rules | 1,905/2,000 (95.25%) | 1,850 (92.50%) | — | 0 |
| LIBERO | Gemma 4, show | 1,083/2,000 (54.15%) | 1,021 (51.05%) | 1,017 (50.85%) | 0 |
| LIBERO-PRO | Fixed rules | 8,081/10,000 (80.81%) | 7,852 (78.52%) | — | 0 |
| LIBERO-PRO | Gemma 4, show | 5,297/10,000 (52.97%) | 5,034 (50.34%) | 5,005 (50.05%) | 3 |

* **Ever** counts a native simulator success at any step within the assigned budget.
* **At exit** checks the predicate at termination. Loss of a previously attained state matters for this endpoint.
* **Valid finish** additionally requires an accepted success declaration. A dash means the endpoint is inapplicable or outside the reported study.
* The [fixed controller](controllers/) uses task-specific language rules, calibrated RGB-D observations, robot masks, frozen SigLIP 2 crop scores for basket requests and PyRUA-Lean motion tools. No language model writes its actions. The [programming agent](../scale/) runs Gemma 4 with the marked interface. Their inputs and action generation differ. Comparing the percentages cannot isolate an interface gain.
* The full PRO Gemma denominator retains three technical gaps with zero credit. It combines 800 reused assignments and 9,200 new assignments. The 23-row index follows the accepted endpoint selection. The additional Gemma at-exit counts in this table are checked in both the scale audit and the five-benchmark check.

## Paired choices under fixed action routines

The same two models select an object within a fixed procedure. T0 uses text, P0 repeats an unmarked view and V0 supplies the marked view. Percentages and differences use the pooled model–start denominator. The p values below are the study's within-family Holm-adjusted tests for V0 minus T0.

| Benchmark and task | T0 | P0 | V0 | Change, points | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoboTwin 2.0 · four block tasks | 410/782 | 429/782 | 499/782 | +11.38 | 3.81 × 10⁻⁹ |
| RoboDojo · ordered stacking | 1/80 | 5/80 | 9/80 | +10.00 | .09375 |
| RoboCasa365 · OpenDrawer | 163/240 | 162/240 | 164/240 | +0.42 | 1 |

Only the four-block comparison met this criterion. RoboDojo assigns 40 ordered and 40 free-stack layouts, with only the ordered tasks in this table. OpenDrawer uses 120 starts per model. Equivalent selections share outcomes from 225 distinct native motion executions. These outcomes measure selection with a fixed controller. None of the three benchmarks qualified for the planned suite-wide expansion. The [external study guide](../external/README.md) covers the original decision families, neutral outlines, technical gaps, fixed questions, and separate joint adjustments.

## Development comparisons

These are generated layouts, separate from the benchmark state grids. Both versions see the same layout. The analyses flip signs at the level of 40 base tasks. Task intervals use 20,000 paired resamples.

| Benchmark | Before → after, ever | Before → after, at exit | Interpretation |
| --- | ---: | ---: | --- |
| LIBERO | 710 → 763 of 800 | 684 → 740 of 800 | Second development round. Raw p = .048828, two-round Holm p = .097656. |
| LIBERO-PRO | 607 → 648 of 800 | 589 → 630 of 800 | Four layouts per perturbation and task. Raw p = .000103. |

LIBERO shares a single execution in 300 pairs with identical code paths. PRO has no such reuse. The [paired controller files](controllers/) preserve the shared flag. Do not add the two arms or the table denominators to the earlier 34,240-episode inventory. These tables select, reuse and summarize overlapping records.

## File conventions

The English CSV has one line per study and selected endpoint. Counts are integers and percentages use decimal half-up rounding to two places. Differences use the raw counts before rounding. Blank baseline columns mean a single condition. The source path in both CSVs is relative to `repro/`. Compressed JSON files store one JSON value. Files ending in `.jsonl.gz` store one JSON object per line. See [terms and dependencies](../TERMS.md).

## 中文说明

[中文结果表](results.zh.csv)保留验收表中的分母、计数、比例、百分点差值和结论边界，来源列直接指向包内数据。LIBERO 与 LIBERO-PRO 有完整初态网格的单条件评测，规则控制器与编程智能体分别计分。RoboTwin 2.0 保留了旧接口问题和新初态小试，RoboDojo 与 RoboCasa365 只覆盖表中子任务。五个基准没有统一总分。请分别报告预算内达成、退出时满足和有效结束，勿把开发布局或复用记录重复计入总量。
