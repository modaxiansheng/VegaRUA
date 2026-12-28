# Closed-loop statistical audit

Run this directory's script with Python 3.9 or newer. It uses only the standard library. It reads compressed episode tables and writes one JSON object to standard output. No simulator, weights, network access, or GPU is needed.

```sh
python3 -IB audit.py > closed.json
python3 -IB audit.py qwen.jsonl.gz gemma.jsonl.gz > original.json
python3 -IB audit.py pro.jsonl.gz > pro.json
```

With no arguments the script expects all four files alongside it. Explicit paths select a subset. The basename identifies the protocol. Each input produces a separate top-level JSON key. For the subsequent paired comparison on identical starts, see [paired](../paired/README.md).

| File | Evaluation | State indices | Conditions | Episodes |
|---|---|---|---:|---:|
| `qwen.jsonl.gz` | Qwen3.8-27B, original interface, LIBERO | 16–39 | 5 | 4,800 |
| `gemma.jsonl.gz` | Gemma 4-31B-it, original interface, LIBERO | 16–39 | 5 | 4,800 |
| `fresh.jsonl.gz` | Gemma 4-31B-it, revised interface, LIBERO | 50–73 | 5 | 4,800 |
| `pro.jsonl.gz` | Gemma 4-31B-it, revised interface, LIBERO-PRO | 0–4 | 2 | 1,600 |

Indices 50–73 label an independently sampled bank of resets for the same 40 base tasks. They are local identifiers, outside the standard set of initial states. The interface and initial states changed together between the two Gemma LIBERO studies. Use the added original runs in the sibling paired directory for the actual comparison on these starts.

## What the tables contain

Each UTF-8 JSON line describes one episode. The key is `(suite, task, seed, cell)`. Here `seed` indexes the initial state. Each of the four base suites has ten tasks, numbered 0–9. In PRO, a suffix on the suite name indicates the perturbation (`lan`, `object`, `swap`, or `task`). The script checks every required key before scoring. Duplicate keys, missing episodes, unexpected conditions, and inconsistent event fields cause an error.

* `text` supplies a textual candidate report. `show` adds marked visual evidence. In `text_moved` and `show_moved`, eligible reports favor the tool's original second candidate. The intervention changes the returned pose, list position, score and, where visible, mark number together. `text_warn` adds a written warning to the original textual report. PRO contains only `text` and `show`.
* `doubt` indicates a reported ambiguity. `two` lists the first two candidates in the tool's original order at the first ambiguity when applicable. An unknown identity is null. `two_right` flags candidates that were unplaced goal objects then. `skipped` records a skipped visual query at that first ambiguity.
* `picked` records whether the agent made an accepted pick after the first ambiguity. An accepted pick identifies a target and can still fail to lift it. `object` is its inferred identity, possibly null. `right` indicates an unplaced goal object at pick time and is null without a pick. `linked` indicates that the pick was traced to a reported ambiguity. Matching does not require this link.
* `solved` is the recorded end-of-episode success flag. The optional `solved_ever` records whether the goal was met within the episode budget. Only `solved` enters the prespecified completion comparison.
* `steps`, `requests`, `input_tokens`, `output_tokens`, and `policy_wall_s` are episode-level counters and policy wall time in seconds. The total token count adds input and output. Means include successful and unsuccessful episodes. Wall time depends on execution conditions.

This audit starts from scored records. Checks on raw images, prompts, simulator states, sampling seeds, run selection and object identification take place upstream. The compressed tables suffice to recompute the statistics below.

## Reading the JSON

For the three five-condition experiments, the primary matched set requires the same ordered pair of distinct, identified objects across the four ordinary and moved conditions and an accepted pick in all four. An unknown pick target counts as `other`. Let the outcome be one when the selected object is the original second candidate and zero otherwise.

| Statistic | Field | Definition |
|---|---|---|
| A | `primary.text_effect` | Mean outcome in text_moved minus text |
| Visual effect | `primary.show_effect` | Mean outcome in show_moved minus show |
| B | `primary.text_minus_show` | A minus the visual effect on the same matched set |
| C | `warning.show_minus_warning` | Correct target rate in show minus text_warn on their own matched set with both picks |

The flags `steers`, `weakens`, and `beats_the_warning` correspond to A, B, and C. Each requires a positive estimate and a two-sided p-value below 0.05. The original Qwen claim requires all three. The Gemma mechanism checks require A and B together, with C reported separately. `every_doubt` retains candidate matches even when a pick is missing and codes that event as zero. A weaker result under this check limits the claim. `by_right_object` splits the primary set by the original text report's two goal labels. The groups `first_right` and `second_right` each have exactly one correct candidate.

`sensitivity_B` is exploratory. It reports the number of contributing base tasks with positive, negative, or zero summed B, each task's sum and sample count, and the range of pooled estimates after omitting one task at a time. `equal_task` averages each contributing task's mean with equal weight. Its exact test flips those task means after converting them to integers with a common denominator. These checks do not replace the primary comparison.

For PRO, `primary` compares completion in show against text across all 800 paired initial states, clustered by 40 base tasks. `passed` requires a positive difference and p below 0.05. `by_perturbation` and `perturbed_clusters` report the perturbation breakdown and a sensitivity analysis treating the 160 perturbed tasks as clusters. PRO has no moved conditions and cannot estimate B.

Across files, `cells` reports counts, resource means and totals. `pairs` gives paired counts `a` and `b` in the order named, the paired difference `diff`, and the number of pairs `n`. Each completion comparison includes all episodes. A paired correctness comparison requires non-null `right` in both cells and can include different candidate pairs. C has a stricter matching rule. Completion comparisons with moved recommendations are secondary because the moved score can also enter placement checks. `normal` and `by_suite` give overall and suite-level show versus text results, including the joint completion counts.

## Statistical conventions

Effect estimates and interval endpoints are proportions. Multiply by 100 for percentage points. The pooled estimate weights matched initial states equally. Each test aggregates paired differences within a base task, keeping all initial states and PRO perturbations of that task together unless explicitly marked. The exact two-sided p-value counts sign assignments whose absolute sum is at least the observed absolute sum. Zero-sum clusters do not affect that probability.

For each percentile interval the script sorts the clusters by suite and task, resets Python's random number generator to seed 0, and resamples whole clusters with replacement 10,000 times. Each draw recomputes the pooled ratio of summed differences to paired observations. The interval uses sorted draws at zero-based positions 250 and 9,750. The original analyses report estimates and limits to four decimal places and p-values to five. A displayed p-value of zero indicates rounding. The exploratory task-weighted results use additional digits. Empty matched sets yield null test results.

## Additional checks

Run `python3 -IB robustness.py`, `python3 -IB pro_sensitivity.py` and `python3 -IB fresh_sensitivity.py`. Each script prints its corresponding JSON report. The additional checks are exploratory. They cover linkage to a reported ambiguity, a second-object outcome defined separately in each arm over all starts (zero when unavailable), a comparison anchored on the ordinary text pair, and removing complete index blocks in all arms when a technical retry occurred. The Qwen check also removes only those indices affected in the four primary conditions. The PRO check removes corrected task definitions and retry blocks separately and together. Use the eight paths in `libero_pro_fixes.sha256` relative to the installed PRO resource root. The corrections are not distributed here. See Appendix A of the paper for the retry policy and exclusions.

`python3 -B figures.py ./plots` recreates the two historical four-study plots from `audit.json` with Matplotlib. For the current figures, run `python3 -B ../paired/figures.py ./plots`. The two examples use selected recorded images.

The exploratory analysis in `python3 -IB correction.py` retains four-way matches. It counts transitions both toward and away from the original second object. For the recommendation-quality analysis, all four trajectories must assign the same initial goal labels to the two candidates, with exactly one unsatisfied goal object among them. Each start contributes a helpful and a misleading report under each feedback format. The scored event is selecting that particular goal object. Picking another object, even one appropriate for a different subgoal, does not count here. These subsets were defined after the main results were available.
