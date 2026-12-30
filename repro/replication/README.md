# Revised Qwen on the Fresh LIBERO resets

This is the second closed-loop model tested with the revised interface. Qwen3.8-27B used BF16 weights and the same 960 saved starts, seeds and step caps as revised Gemma. Labels 50–73 are 24 resets for each of 40 familiar tasks. Each reset has five episodes. The original Qwen study used distributed labels 16–39. The two Qwen studies cannot estimate a change due to the revision on identical starts. No analysis pools them.

Run the statistical check locally from this folder with Python 3.12. It needs the sibling `closed` folder and only the standard library.

~~~sh
python3 -IB replication.py > rebuilt.json
cmp rebuilt.json replication.json
~~~

## Recorded inputs

- `qwen_revised.jsonl.gz` contains all 4,800 scored records, one per suite, task, reset label and condition. It uses [the closed-loop schema](../closed/README.md). The extra boolean `solved_at_end` tests the terminal goal irrespective of the declaration. The primary completion flag `solved` requires a successful finish call with the goal satisfied. The `solved_ever` flag counts a goal reached within budget. The two goal-only definitions do not determine the outcome of this study.
- `groups.json` records 120 accepted groups and the reasons for superseded attempts. A group has all 40 tasks for one reset label and condition. The rule permits at most three attempts per group and keeps the earliest technically valid one. All attempts retained the 131,072-token cap. Context overflow invalidated one attempt each on text at 59 and show at 69 and two on text at 70. Whole groups were repeated with unchanged settings. The accepted data contain 117 groups from attempt one, two from attempt two and one from attempt three. No incomplete group contributed a row.
- Every accepted episode was checked against its own recorded condition. The two original camera images, sampling seeds and step caps were checked against the saved bank. The five initial prompts matched within each reset. The compact table begins at the object labels and outcome flags. It cannot recover full camera sequences, requests or timing logs. Simulator nearest-body thresholds were 12 cm for movable objects and 17 cm for fixtures. Numbered positions and scores moved with the recommended pose. A refusal does not count as an accepted pick.
- `protocol.json` records the pre-run rule digest, deployment and verification identifiers. The dated record is internal. It was frozen before the initial scored episode. The digest establishes identity with the retained record but supplies no external timestamp. The two Fresh releases have identical source and driver files. Only the launcher changed in the release manifest. Model weights, quantization, templates, and batching can differ. The model servers, simulator installation and perception checkpoint are not included.

## How to read the result

On four trajectories with a common ordered pair of distinct identifiable candidates and an accepted pick in each, A is the net change in selecting the original second object under text. The corresponding change with images is D_V. B is A minus D_V. We use the same two-sided exact sign flip over base-task totals and 10,000 task-resampled intervals as the other closed-loop reports. See the [statistical conventions](../closed/README.md).

The frozen replication rule requires A and B both positive, each with p below .05. Neither C (correct picks on its own matched set with images versus a warning) nor U (strict completion with images versus text on all 960 starts) can replace these tests. The rule additionally qualifies a positive result if counting a missing pick as zero fails the same two tests. Fewer than six contributing tasks cannot meet the two-sided threshold. No valid reading would be issued after three failures in any group.

The decision is **not replicated on Qwen**. A is positive and passes. The estimated B of 16.53 percentage points has a 95% task interval from −0.43 to 35.09 and p = .12433. This leaves substantial uncertainty. Completion improves by 81/960 on the secondary outcome.

| Output field | Interpretation |
|---|---|
| `decision` | Frozen decision, with the missing-pick check and C shown separately |
| `main.primary`, `main.every_doubt` | A, D_V, B on 242 matched starts and the 247-start set retaining missing picks |
| `main.warning`, `main.normal.solved` | C on its 257 matched starts and U on all 960 |
| `main.cells`, `main.by_suite`, `completion_by_task` | Counts, costs and descriptive breakdowns. The task table lists text and show in that order |
| `excluding_retried_indices` | Sensitivity check omitting labels 59, 69 and 70 from every condition, leaving 840 starts. It does not replace the primary result |
| `exploratory_choices` | Transitions and helpful or misleading recommendations. This uses the same code as the other object-level analyses |

The JSON result in this folder was reconstructed from the compact records after the official reading. Estimates, intervals, p-values, warning counts, response changes, all published pair contrasts and decision flags were checked against the issued report and the separate sensitivity report. No new episodes were run. The independent check on all 960 completion pairs also reconstructed the sign distribution directly from the 40 task totals.
