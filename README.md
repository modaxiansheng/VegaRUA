# VegaRUA

**When Do Candidate Images Help Robot Agents?**

[Reproduction guide](repro/README.md) · [ModelScope dataset](https://www.modelscope.ai/datasets/songziying/VegaRUA) · [Preprint](docs/paper.pdf) · [Project page](https://modaxiansheng.github.io/VegaRUA/)

A robot may follow a perception tool's recommendation even when the tool reports ambiguity. We switch which object it recommends, keep both candidates visible and trace the first accepted pick to a physical object. VegaRUA pauses unresolved motions and returns alternatives and action feedback. All model weights stay fixed.

## Paired tests against PyRUA-Lean · 2 January 2027

[Methods and replay](repro/lean/README.md) · [Study results](repro/lean/results.csv) · [中文结果表](repro/lean/results.zh.csv) · [Paired records](repro/lean/pairs.csv) · [Task groups](repro/lean/groups.csv)

We compared the original PyRUA-Lean controller and VegaRUA using the same frozen Gemma 4 31B IT Q8 model. Each pair shares a simulator start, model seed and budget. The seven completed studies cover **428 assigned pairs, 409 complete pairs and 19 technical gaps**. The six pilots and one formal comparison are reported separately.

| Benchmark | Completed studies | What we found |
| --- | --- | --- |
| LIBERO-PRO | 3 pilots and 1 formal comparison | On 194 complete pairs in the formal comparison, PyRUA-Lean solved 69 and VegaRUA solved 73. Six missing pairs leave the overall difference between −1.00 and +5.00 percentage points. |
| RoboCasa365 | 2 pilots | The first pilot gave 16 versus 18 successes in 29 complete pairs and the second gave 16 versus 15 in 32. Neither met the expansion criterion. |
| RoboDojo | 1 RGB pilot | Each method solved 0 of 36 complete pairs. Four other pairs were incomplete. |

**The formal result is inconclusive.** A later LIBERO-PRO pilot with a revised controller reached 18/39 versus 13/39 for PyRUA-Lean (two-sided paired p = .267). It qualified for independent evaluation. This local comparison uses a different backbone from the published PyRUA-Lean scores.

## Five-benchmark data and code · 1 January 2027

[Study guide](repro/benchmarks/README.md) · [Results CSV](repro/benchmarks/results.csv) · [中文结果表](repro/benchmarks/results.zh.csv) · [Recompute all 23 rows](repro/benchmarks/check.py)

This release covers **14 study groups**. Each percentage below counts a native success at any time within budget. The two full grids are single-condition evaluations. Rows with arrows are paired comparisons with a common denominator.

| Benchmark | Evaluation | Result |
| --- | --- | ---: |
| LIBERO | Fixed rules, 40 known tasks | 1,905/2,000 (95.25%) |
| LIBERO | Gemma 4, marked interface | 1,083/2,000 (54.15%) |
| LIBERO-PRO | Fixed rules, five perturbations | 8,081/10,000 (80.81%) |
| LIBERO-PRO | Gemma 4, marked interface | 5,297/10,000 (52.97%) |
| RoboTwin 2.0 | Corrected programming pilot, text → show | 20 → 21 of 100 |
| RoboTwin 2.0 | Four block tasks, fixed routine | 410 → 499 of 782 |
| RoboDojo | Ordered stacking, fixed routine | 1 → 9 of 80 |
| RoboCasa365 | OpenDrawer, fixed routine | 163 → 164 of 240 |

The [rule controller](repro/benchmarks/controllers/README.md) uses calibrated RGB-D, masks and frozen language rules for known tasks. It has different inputs and actions from the [Gemma programming agent](repro/scale/README.md). The full grids have no text-only comparison. The PRO agent denominator retains three technical gaps and reuses 800 earlier show records.

The [RoboTwin pilot](repro/benchmarks/robotwin/README.md) used new starts after a motion-interface error was found in all arms of the original program study. Its primary comparison did not pass (p = 1). Only the four-block contrast passed among the three [fixed-action comparisons](repro/external/README.md). These task subsets cannot establish suite-wide rankings. The tables retain negative results, exit checks, valid finishes and development comparisons. Counts overlap across studies.

## Reproduce the results

Use Linux with Python 3.12, Bash and GNU patch. Install the analysis packages in a clean environment. All checks then run offline on CPU.

```sh
sha256sum --check --quiet SHA256SUMS
cd repro
python3 -m pip install -r requirements.txt
python3 -IB lean/replay.py
python3 -IB benchmarks/check.py
bash verify.sh
```

[Qwen replication](repro/replication/README.md) · [Interface ablations](repro/ablation/README.md) · [Inspect a pick](repro/interface/README.md) · [Evaluate another policy](repro/decisions/README.md)

## What changed on 31 December 2026?

The 31 December inventory covers **34,240 accepted closed-loop episodes** on LIBERO and LIBERO-PRO. That release added 4,800 Qwen episodes and 9,600 interface comparisons. It retained the original 19,840 episodes. The linked preprint and project page describe the earlier release.

**Qwen3.8-27B completed more tasks with images, but the prespecified mechanism did not replicate.** The revised agent finished 527 of 960 starts with images and 446 with text. That secondary difference was +8.44 percentage points (paired p = .00117). The primary question was whether images reduce the influence of the recommended object on the first accepted pick. Of 960 starts, 242 met the four-way matching rule. Under text, moving the recommendation changed the selection rate by 30.99 points (p = .00482). The reduction with images was 16.53 points (95% task interval −0.43 to 35.09, p = .12433). Both tests had to pass. The estimates do not establish a difference between Qwen and Gemma.

**Which interface changes helped?** A separate experiment compared the image gain, defined as the completion rate with numbered images minus the rate with text. Each version used the same 960 starts. The table gives the change in that gain from the original interface **in this experiment**.

| Model and change | Text finishes | Image finishes | Change in image gain | Test p |
|---|---:|---:|---:|---:|
| Gemma 4, original | 413 | 414 | Reference | — |
| Gemma 4, guide only | 402 | 447 | +4.58 points | .01022 |
| Gemma 4, pause and report rules | 390 | 516 | +13.02 points | .00637 |
| Qwen3.8-27B, original | 415 | 488 | Reference | — |
| Qwen3.8-27B, revised | 446 | 527 | +0.83 points | .63758 |

The two Gemma tests use Holm adjustment. The pause version retains the selector, refusal of unresolved motion and feedback together. Its result applies to that bundle. Qwen already gained 7.60 points with images in the original interface. The revised Qwen rows were reused from the 4,800-episode run. The Gemma ablation collected its own original and full runs, so those counts can differ from the earlier comparison.

## Earlier Gemma 4 comparison

The [original paired experiment](repro/paired/README.md) used the same 960 LIBERO starts in two batches. The original agent completed 405 with text and 415 with pictures. The revised agent completed 377 with text and 499 with pictures. The change in image gain was +11.67 points (95% task interval 3.65 to 20.52, p = .00976). The original batch ran after the revised results were known. The pick analysis retained 170 common starts and is sensitive to exclusions. These comparisons do not establish that an earlier pick caused the change in completion.

## Scope and access

The [historical audit](repro/history/README.md) covers 4,320 earlier control episodes and 54,525 sampled choices separately. The fixed-choice runner includes four worked examples. The full 368-item bank is held separately. [Ask about access](https://github.com/modaxiansheng/VegaRUA/issues/new) without including credentials.

The data describe simulated tasks. This package supports statistical replay and offline interface tests. It omits model weights, private logs and the full simulator installation. See [origins and terms](repro/TERMS.md). The files in `docs/` retain the preprint release. Use `repro/` for the current data and checks.
