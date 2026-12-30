# Historical controls and five-model audit

Run in this directory with Python 3.10 or later (tested with 3.12). Only the standard library is needed. The script runs offline, checks each comparison against the archived statistics and writes JSON to standard output. A mismatch stops the audit.

```sh
python3 -IB check.py > replay.json
cmp replay.json audit.json
```

The included `audit.json` is the expected output. Differences and confidence limits use proportions. Multiply by 100 for percentage points. For a comparison labeled A minus B, `a` and `b` count events in A and B over the same `n` pairs. The interval is a percentile bootstrap resampling whole base tasks, including all their states and perturbations. The usual test is an exact two-sided sign flip of task totals, with 10,000 bootstrap draws for intervals. Exceptions are listed below.

## Episode data

`episodes.csv.gz` contains 4,320 rows from the selected completed runs. The unit is a task, initial state and condition, plus perturbation on LIBERO-PRO. The original panels stay separate.

| Panel | Policy and benchmark | States | Rows | Primary comparison |
|---|---|---|---:|---|
| PRO | Qwen3.8-27B, LIBERO-PRO | 0–4 | 1,600 | Finish success, show vs text |
| FORM | Qwen3.8-27B, LIBERO | 10–15 | 1,440 | Same first object under list reversal, show vs text |
| GEM | Gemma 4-31B-it, LIBERO | 10–15 | 480 | Finish success, show vs text |
| FRESH | Qwen3.8-27B, LIBERO | 47–49 | 480 | Show vs text, then show vs view |
| SCREEN | Qwen3.8-27B, LIBERO | 40–41 | 320 | Development screen for a separate question |

* PRO, FORM and GEM retain per-episode fields from the scoring tables. FRESH and SCREEN use the Duplex rows from the run logs. The archive contains no images, prompts or transcripts. Simulation, segmentation and assignment of object identities cannot be rerun from these tables.
* `finish` requires a successful finish call and a true simulator goal at that point. The historical PRO rows also contain `solved_at_end` (goal true at termination irrespective of declaration) and `solved_within_budget` (goal true at any step within the budget). The latter two fields are blank outside PRO. Blank cells carry no measurement. Both fields come from the same 40 archived run files as the original 1,600 PRO rows, joined by suite including perturbation, task, state and arm. The join reproduces all 1,600 original finish flags. The selected run per group and the primary endpoint are unchanged.
* `picked` indicates a non-refused pick after a doubt. `object` identifies its target within that state across conditions. Unknown objects have blank IDs and never count as a match. `right` indicates a still-unplaced goal object. The paired right-object analyses require `pictured` in both arms, meaning the first doubt was eligible for pictures. `right_clear` further uses the original geometry filter. `default_status=later` indicates that the first correct object was later in the tool's ordering for the linked pick. The conditional `tool_later` analysis uses `right_taken` and is exploratory for FORM.
* FORM reverses list order while preserving the default pose. Its primary set requires a pick and a first doubt without flags or order wording (`plain`) in all four arms. The all-doubts result is a sensitivity analysis. Label swaps, text descriptions, names and repeated sampling use states 10–12 only. PRO uses 40 base tasks and reports the 160 perturbed-task clustering separately.
* FRESH and VIEW reuse the same 120 states. The paired sign test uses discordant episodes and the task bootstrap uses 5,000 draws. SCREEN required the separate question to beat both show and placebo by at least five successes out of 80.

## Earlier Qwen runs on six LIBERO-PRO settings

This is a descriptive, post hoc intersection with [Grant et al., Table 1, v6](https://arxiv.org/html/2606.30613v6#S5.T1). Each of Object, Goal and Spatial appears with position (`swap`) and task (`task`) perturbations. The historical Qwen agent used BF16, ten tasks in each setting, starts 0–4 and 280, 300 and 220 control steps in that suite order. Each arm therefore has 300 of the original 800 starts. No new rollouts were added. The other perturbations and LIBERO-10 remain in the full analysis.

```sh
python3 -IB six_cells.py > rebuilt.json
cmp rebuilt.json six_cells.json
python3 -IB six_cells.py --tex
```

The script checks all 800 pairs, duplicate and missing keys, binary endpoints and their ordering before computing counts, per-setting percentages and pooled means. Its LaTeX output prints the table rows in the paper's order. Each VegaRUA cell has 50 episodes. The finish and terminal-state indicators agree on the six settings, but can differ outside this subset. The budget endpoint scores the very same rollouts. On 12 marked-image and 11 text runs, all in Goal, a goal held during the rollout but no longer held at termination.

The main history audit now computes the two additional endpoints across all 800 pairs. It checks the budget endpoint against the earlier aggregate numbers at the stored precision, including paired wins, losses, confidence limits and p-value. The `PRO_secondary` entry of `audit.json` gives the detailed calculations.

`spark_v6.json` records the six published strict percentages in Table 1 and the evaluation sizes. The code recomputes their equal-weight mean to one decimal place. Individual SPARK trials are not in this archive. SPARK used 4-bit Qwen3.8-27B, 50 starts per task and 500 trials per setting, primitive budgets and its own recovery policy. For the strict row the agent decides retries from internal checks and the evaluator tests the goal at the end. See Appendices A.2, A.6 and J of that paper. These published values provide context only. There is no cross-system paired test or estimate of an interface effect.

## Single decisions

`step.json.gz` contains 430 items and 54,525 parsed sample records. Each record stores item ID, condition, repetition, valid zero-based displayed index and the numerical index read from a well-formed reply. Null marks missing or invalid indices. Each item has five repetitions per available condition. The script verifies all keys, retains invalid answers in denominators and reverses the index swap for moved conditions. The input starts after response parsing.

The primary source is LIBERO-PRO. LIBERO is supplementary. The items come from Qwen's show trajectories. They measure one forced decision with no recovery. The primary statistic is the increase in choosing the original second object after the exchange under text, minus the increase under show. It requires two distinct known objects. Right-choice tests use a separate set with one distinct correct object and a known incorrect alternative, excluding five query mismatches and one task defect. Samples are aggregated within items before task clustering.

The script repeats Holm adjustment per outcome over five models and separately over the four contrasts to Qwen3.8. A gain requires a positive gap with Holm-adjusted p below 0.05, a positive gap among parsed answers, no decrease in open-item accuracy and at most 5% invalid replies in each main condition. The reference gate also requires fewer choices of the wrong first object for Qwen3.8 at unadjusted p below 0.05. Neither the supplements nor the single decisions replace the closed-loop tests.

`reference.json.gz` and `single_choice.json.gz` hold the archived comparison statistics. The script checks counts, effect estimates, intervals, p-values and decisions. Secondary single-decision comparisons and their unadjusted tests are included in the latter file.

## Qwen on four Object perturbations

Run `python3 -IB free_rua.py --tex` for the additional descriptive comparison. The code selects the two supplied start indices (0 and 1) used by Lin et al. for each of the ten tasks and four LIBERO-PRO Object perturbations. The order is position, wording, target and changed objects. [Source counts](free_rua_v1.json) are from [Free-RUA, Table 2 and Appendix F.2](https://arxiv.org/pdf/2612.32974v1). The VegaRUA rows reuse the PRO panel. They have a limit of 280 simulator steps. Free-RUA uses at most 20 decisions and 300 seconds. Its original states and trajectories are unavailable here, so we draw no paired inference between agents.

## Post hoc pick-request audit

Run `python3 -IB paired_failures.py` to join the minimized request records to the Object panel and reproduce the historical failure counts. Each request has a nearest-body target indicator, a distance in meters and the number of earlier decision reports. Each picture flag records whether the tool attached candidate views at that report. The nearest body is measured in 3D from a requested center to the current body origins. This proxy does not identify a held object. Requests refused before execution are excluded. An empty list of requests never qualifies as a set of off-target requests. The first two start indices overlap the descriptive comparison. The remaining indices are from the same tasks. The two source hashes identify each archived episode and its tool log. No raw model output, simulator-private identities or new robot data enter the calculation.

The retrospective script `request_groups.py` partitions the released LIBERO-PRO Object image and text episodes using the locations of non-refused grasp requests. The nearest body origin is a proxy for the intended target and does not establish physical contact. A report marked as attached may have become available to the model only after another action. Use `python3 -IB request_groups.py` to reconstruct the full counts, including all failed runs in either display regardless of the result of their paired run. The original `paired_failures.py` focuses on pairs that failed under both displays.

### What a placement check can establish

Run `python3 -IB placements.py` for a descriptive cross-tabulation of the same 400 historical Object episodes. The key of `placement_events.json.gz` is the episode digest used in `object_requests.json.gz`. The files contain no policy code or images. A positive placement check is a local observation after a release. It uses the description of the selected item, its old position and the destination. It does not query the simulator's task verdict. A close request need not pick up the object closest to it. A grip report indicates that the gripper sensed an item, without identifying the item. A positive value of `backoff` counts views the check excluded because dropping words changed the detector query. It says nothing about the accuracy of the views retained.

Rows split all trial IDs by arm and episode index. The counts are numbers of episodes. `only_other_and_failed` requires at least one non-refused request and every such request nearest a non-target. Reports can precede a request within a single code call. An attached image need not have informed a choice. `includes_target` uses the nearest object to each reported point. A serialization guard was present in the event recorder for 160 episodes, protecting the optional link from a request to a previous candidate against a recursive data structure. The code that infers a point's nearest object and the placement checks were the same. These counts cannot predict the effect of changing a check or its feedback on later actions.
