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
* `finish` requires a successful finish call and a true simulator goal at that point. Only the alternative PRO endpoint, goal reached at any step, is available in aggregate. Its interval and p-value are transcribed in `PRO_alternate_report_only`. The script checks its paired count arithmetic.
* `picked` indicates a non-refused pick after a doubt. `object` identifies its target within that state across conditions. Unknown objects have blank IDs and never count as a match. `right` indicates a still-unplaced goal object. The paired right-object analyses require `pictured` in both arms, meaning the first doubt was eligible for pictures. `right_clear` further uses the original geometry filter. `default_status=later` indicates that the first correct object was later in the tool's ordering for the linked pick. The conditional `tool_later` analysis uses `right_taken` and is exploratory for FORM.
* FORM reverses list order while preserving the default pose. Its primary set requires a pick and a first doubt without flags or order wording (`plain`) in all four arms. The all-doubts result is a sensitivity analysis. Label swaps, text descriptions, names and repeated sampling use states 10–12 only. PRO uses 40 base tasks and reports the 160 perturbed-task clustering separately.
* FRESH and VIEW reuse the same 120 states. The paired sign test uses discordant episodes and the task bootstrap uses 5,000 draws. SCREEN required the separate question to beat both show and placebo by at least five successes out of 80.

## Single decisions

`step.json.gz` contains 430 items and 54,525 parsed sample records. Each record stores item ID, condition, repetition, valid zero-based displayed index and the numerical index read from a well-formed reply. Null marks missing or invalid indices. Each item has five repetitions per available condition. The script verifies all keys, retains invalid answers in denominators and reverses the index swap for moved conditions. The input starts after response parsing.

The primary source is LIBERO-PRO. LIBERO is supplementary. The items come from Qwen's show trajectories. They measure one forced decision with no recovery. The primary statistic is the increase in choosing the original second object after the exchange under text, minus the increase under show. It requires two distinct known objects. Right-choice tests use a separate set with one distinct correct object and a known incorrect alternative, excluding five query mismatches and one task defect. Samples are aggregated within items before task clustering.

The script repeats Holm adjustment per outcome over five models and separately over the four contrasts to Qwen3.8. A gain requires a positive gap with Holm-adjusted p below 0.05, a positive gap among parsed answers, no decrease in open-item accuracy and at most 5% invalid replies in each main condition. The reference gate also requires fewer choices of the wrong first object for Qwen3.8 at unadjusted p below 0.05. Neither the supplements nor the single decisions replace the closed-loop tests.

`reference.json.gz` and `single_choice.json.gz` hold the archived comparison statistics. The script checks counts, effect estimates, intervals, p-values and decisions. Secondary single-decision comparisons and their unadjusted tests are included in the latter file.
