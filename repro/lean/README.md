# VegaRUA and PyRUA-Lean on matched simulator starts

These seven closed studies compare the original [PyRUA-Lean controller](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/989fada08e6b2f4c63d6cca8679860a3f847e873) with fixed VegaRUA changes. Both arms use the same local Gemma 4 31B IT Q8 model and BF16 vision projection. All weights stay frozen. This comparison estimates the effect of changing the interface on this backbone. The published PyRUA-Lean scores use a different setup.

**The first full LIBERO-PRO comparison was inconclusive.** On 194 complete starts the baseline solved 69 and VegaRUA solved 73. VegaRUA won 30 pairs and lost 26. With six missing pairs, the advantage can range from −1.00 to +5.00 percentage points over the 200 planned starts. The third pilot met the rule for starting a separate larger run. Its 39 observed pairs alone cannot establish that the improvement generalizes.

[Pair records](pairs.csv) · [Study results](results.csv) · [中文结果表](results.zh.csv) · [Group results](groups.csv) · [Controller and source hashes](studies.json)

## Reproduce the tables

From the repository root or the directory containing the extracted `repro` folder, run these offline checks.

```sh
python3 -IB repro/lean/replay.py
python3 -IB repro/lean/replay.py --csv
python3 -IB repro/lean/replay.py --zh
python3 -IB repro/lean/replay.py --groups
```

The first command uses the Python standard library to verify the record and method hashes, check the design, recompute all three tables and compare them byte for byte. The other commands write a selected table to standard output. [test.py](test.py) exercises the actual controller functions on synthetic inputs and rejects damaged records. It needs NumPy and Pillow from [the offline requirements](../requirements.txt).

```sh
python3 -IB repro/lean/test.py
```

## What was measured

| Study | Benchmark and stage | Method | Complete / assigned | PyRUA-Lean | VegaRUA | Paired difference, pp | Missing-data bounds, pp | Exact p |
|---|---|---|---:|---:|---:|---:|---:|---:|
| c10 | LIBERO-PRO pilot 1 | feedback | 39 / 40 | 16 | 18 | +5.13 | +2.50 to +7.50 | .754 |
| c20 | LIBERO-PRO formal | feedback | 194 / 200 | 69 | 73 | +2.06 | −1.00 to +5.00 | .689 |
| c40 | LIBERO-PRO pilot 2 | motion | 40 / 40 | 15 | 14 | −2.50 | −2.50 to −2.50 | 1.000 |
| c70 | LIBERO-PRO pilot 3 | completion | 39 / 40 | 13 | 18 | +12.82 | +10.00 to +15.00 | .267 |
| c12 | RoboCasa365 pilot 1 | feedback | 29 / 34 | 16 | 18 | +6.90 | −8.82 to +20.59 | .500 |
| c42 | RoboCasa365 pilot 2 | compact | 32 / 34 | 16 | 15 | −3.125 | −8.82 to +2.94 | 1.000 |
| d01 | RoboDojo RGB pilot 1 | visual | 36 / 40 | 0 | 0 | 0.00 | −10.00 to +10.00 | 1.000 |

Success counts use the simulator verdict on complete pairs only. Each row compares two conditions on the same starts. Revisions use distinct development starts. Their differences should not be used as estimates of one revision versus another. The formal study evaluates the first intervention. We do not combine it with the later pilots. The January 1 [benchmark archive](../benchmarks/README.md) uses other protocols and comparison conditions.

- **LIBERO-PRO** has ten tasks in each of four families. The pilots use initial-state indices 7, 8 and 12, respectively. The formal grid uses indices 0 through 4 for each of the 40 tasks. The six unavailable formal pairs failed their initial-image comparisons. In c70 the object family accounts for all five net wins. Goal lost one pair, the long-horizon family gained one, and Spatial broke even. See the group table for the full breakdown.
- **RoboCasa365** uses 18 atomic and 16 seen composite tasks per pilot. The seed is 20270102 for c12 and 20270103 for c42. Four c12 context overflows occurred in the intervention arm. Missingness may depend on the method. Neither pilot cleared the conservative criterion.
- **RoboDojo** uses one position in development bank 2 for each of 40 distinct RGB tasks. This is a task-balanced sample, separate from the 42-task five-dimension score. Two setups failed before either policy started. After a correction to the initial conveyor-state measurement, each produced one paired evaluation. These positions appear once each. Four other positions remain unpaired. The archived summary identifies the 36 complete pairs and reports zero successes in each arm. These totals uniquely determine every complete pair’s two zero entries in the CSV.

## How to read a record

`pairs.csv` lists all 428 assigned positions, including 409 complete pairs and 19 technically incomplete pairs. The key is `study` plus `pair`. Benchmark, group, suite and task identify the task. For the first two benchmarks, `scene_seed` identifies the initial-state index or simulator seed. For RoboDojo use `bank`, `task` and `position`. The separate `model_seed` is shared by both methods and `first` gives execution order. Each study balances which method runs first. The two score fields contain 0 or 1 for complete pairs and are both empty for a missing pair. The files omit prompts, raw imagery, model completions, accounts, scheduler logs and weights.

Let W and L count VegaRUA-only and PyRUA-Lean-only successes, K complete pairs, M missing pairs and N assigned pairs. The reported change in percentage points is 100(W − L)/K. The lower and upper bounds are 100(W − L − M)/N and 100(W − L + M)/N. A positive lower bound across the whole study was the rule for expanding a pilot. Group indicators are descriptive only. A positive bound does not imply statistical significance.

The exact two-sided sign test uses only discordant pairs. Pair intervals use 20,000 bootstrap samples of complete pairs with seed 20270102 and sorted positions 500 and 19500, counting from zero. We also report a stratified task bootstrap and task sign test for c20. They use the 35 tasks with all five starts observed. The task-level mean gain is 2.29 points with a 95% interval of −5.14 to +9.71. The p-values are unadjusted across studies. Missing-data bounds and sampling intervals answer different questions.

## Controller integration

The files below are the archived controller modules. Their byte hashes are in [studies.json](studies.json), along with the hashes of the private terminal and released-result records. The CSV replay needs only this directory. A fresh physics rollout also requires the upstream SDK, the corresponding simulator, assets, models, a local inference service and a compatible environment bridge.

| Directory | Change on the VegaRUA arm |
|---|---|
| [feedback](methods/feedback/action_review.py) | Pause further motion in a reply after a reported execution problem or a completed policy segment. Return evidence from the action and recorded views. |
| [motion](methods/motion/action_review.py) | Explain a rejected motion and propose an optional shorter step without executing it. |
| [completion](methods/completion/action_review.py) | Add a check for a success declaration when the live environment has not terminated and budget remains. |
| [compact](methods/compact/action_review.py) | Report changes in pose and gripper state and limit repeated visual comparisons. |
| [visual](methods/visual/vega_review.py) | De-duplicate SAM 3 detections and ask for a choice among visible candidates before contact. |

For the RPent interface, place [common](methods/common/vr_policy.py) and **one** intervention directory on the Python module path in a fresh process. The controller imports that directory's `action_review` on the VegaRUA arm. The [backend proxy](methods/common/vr_link.py) relays task cards, public tool arguments and observations over a local stream. The driver calls `vr_policy.run(backend, arm, seed, turns, root, transport)`. Use the paired model seed, a fresh output directory, and a transport callable accepting URL, request body and timeout. The baseline arm is `lean` and the intervention arm is `vega`. For [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/c178b386181aba4caeed02c4b64d7df7d8401a38), put the visual directory on the path and supply the original RGB channel and SAM service to [pilot_planner.run](methods/visual/pilot_planner.py).

Both arms use the upstream Python cells loop, on-demand observations and the same sampling settings. Temperature is 0.6, top-p 0.95, top-k 20, and generation is capped at 8,192 tokens per reply. The per-arm time and call limits are recorded in each row. LIBERO-PRO uses Pi0.5 and SAM 3, RoboCasa365 uses RLDX-1, and RoboDojo uses RGB with SAM 3 and no VLA. Feedback and image handling count against the original budget. No training, cross-episode memory or extra action allowance is used.

Consult [origins and terms](../TERMS.md) before using any upstream component. These studies concern simulated tasks only.
