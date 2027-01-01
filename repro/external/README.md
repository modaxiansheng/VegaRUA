# External transfer studies

**Scope update.** The original RoboTwin programming study used the RoboDojo kinematics and gripper interpretation for all three arms. Its recorded outcomes remain in this folder. The [separate corrected pilot](../benchmarks/robotwin/README.md) uses new starts. The fixed-action block experiment uses native motion. Read the [five-benchmark guide](../benchmarks/README.md) before comparing the protocols.

These studies test whether changing a ranked object report changes a planner's choice. Fixed questions, live control and selecting a precomputed drawer motion have different outcome definitions. All models and perception systems were frozen. The results are conditional on the installed tasks, sensors and controllers. They are unsuitable for a suite leaderboard.

## Reproduce the numbers

Use Python 3.12 with NumPy. The reference procedure uses the NumPy PCG64 generator. Run the following commands from this directory. These commands need no model, simulator, network connection or GPU.

```sh
python3 -IB test_statistics.py
python3 -IB replay.py
python3 -IB independent.py
python3 -IB descriptive.py
```

The first command tests randomized synthetic fixtures and a deliberate mismatch. The second reconstructs the scored tables with the original estimators in [code](code) and verifies them against [reference](reference). The third independently computes the 27 pooled contrasts, their paired bootstrap intervals, two-sided sign-flip probabilities and Holm adjustments. It also checks the two policies individually. It uses subset counts grouped by absolute effect size for the randomization distribution. The fourth breaks paired gains and losses down by first choices. Run `python3 -IB figure.py figures` with Matplotlib installed for the summary plot and the mapping from plot marks to contrast names and denominators. The script checks the underlying estimates again.

## Read the records

All files under [records](records) are UTF-8. The CSV includes every planned camera reset. Each compressed JSON file is a single value. Indices are zero-based. A null choice records no valid selection. A null mapping means an unknown physical identity. These two kinds of missing information play different roles.

| File | Unit and fields |
| --- | --- |
| census.csv | All 1,848 scheduled source resets. The field stage records the rejection reason or the use of a specific or generic category. source_rgb identifies the captured frame by hash when available. |
| x3.json.gz | Each domain contains one record per retained scene. native contains five draws per model for each of eight conditions. ref holds one draw per ordinary condition on an auxiliary cutout identification task. Values are the indices in the **original** list. expert is available only for a matched subset of RoboTwin. |
| blocks_screen.json.gz | The 400 RoboTwin inputs with the decision of the native screen. |
| blocks.json.gz | One entry per retained RoboTwin start with the first choice, native completion and motion counters for each policy and condition. The same layout decision feeds all arms of a policy on that start. |
| dtower_layouts.json.gz | The 80 assigned layouts of the two RoboDojo tasks. A gap is an exhausted pre-action technical check. |
| dtower.json.gz | Live executions on the dual X5. Exclude any layout with gaps from every paired comparison. The ordered stack is the prespecified test. The free stack lacks a unique target. |
| rcg.json.gz | One entry per OpenDrawer start in RoboCasa365. table lists actual motion receipts by handle. decisions contains queries or automatic selections and the table lookup. side is the public left or right request. y_left contains the measured lateral position in metres. first enforces the initial observation duplicate rule. |

For all live and drawer records, selected is the original proposal index, mapping maps the proposal to the evaluator's actor identifier and native is the recorded success indicator. The desired first object has actor identifier zero for ordered tasks. A missing selection contributes zero to each primary first-choice indicator. The primary comparisons keep automatic actions, failed motions and unreachable targets in native utility. The drawer table has a single physical execution for each proposed handle. Counting every lookup as a new episode would overstate the sample. Coverage, signed sensitivities, the individual conditions and dropped choices can be checked without decoding a model response.

## What changes between arms

All arms see the ordinary camera observation and a tool report. T uses the textual report. V adds the marked scene and numbered crops. P fits the same unmarked image to both additional sizes. W adds the warning. X uses V's text and exchanges the first two image labels. For T, V and P, suffix 1 moves the second object to first place and favors it in the score assignment and returned pose. V1 updates the labels consistently. Suffix 0 leaves the recommendation unchanged. In X0 the text and image labels disagree deliberately.

A is the change in selection of the original second object under the T switch. B subtracts the V switch change from A. P-gap subtracts the V switch change from the P switch change. C compares correct requests with V0 and W0. U and U-P compare native success with V0 against T0 and P0. The three fixed-question environments share a family of nine tests. The three action studies each have six. The across-27 correction, conditional gains and losses are additional checks. See [protocol](protocol) for the original units, thresholds, and timing of this distinction. All significance claims require the specified family and endpoint criteria. Marginal bootstrap intervals have no multiplicity correction.

## Inspect the controls and motion modules

With Pillow installed, `python3 -IB transfer/smoke.py` renders 37 synthetic conversations and checks image sizes, label reversals and response parsing. Add `--out fresh-folder` to save complete message arrays with inlined PNGs. This example uses synthetic shapes and makes no inference call. [questions.py](transfer/questions.py) implements the fixed questions and sampling schedule. [block_prompt.py](transfer/block_prompt.py) and [drawer_prompt.py](transfer/drawer_prompt.py) specify the requests for action selection. The parser requires an in-range Python candidate expression and an ordinary stop. A fixed seed is used across arms, but two different prompts can yield different strings.

[transfer](transfer) includes calibrated point projection, geometric proposal selection, trial logic, motor routines and an isolated matching routine. The controllers accept a supplied simulator adapter. A fresh live run also requires the native task packages and assets, a renderer, a calibrated simulator bridge, the model service, the pinned policy and perception weights, and runtime dependencies including OpenCV and SciPy. The RoboTwin bridge supplies a native arm state and a 14-coordinate joint-position step. The dual X5 bridge supplies observations, a proprioceptive state for each arm, and a simulator step accepting arm, XYZ, gripper opening and yaw. The OpenDrawer driver uses the Gym observation and action dictionaries. See the policy and motion code for the measured quantities, thresholds and budgets.

The archive supports offline verification and inspection. It omits raw simulator assets, trajectories, photos of each scene, response strings, site-specific wrappers and model weights. It cannot independently remeasure a rendered identity or replay the full simulator stack from this package alone. The shared interface contains the picture routines and third-party notices. Underlying simulators and assets remain subject to their providers' terms.

Run `python3 -IB tables.py` to reconstruct the five transfer result tables, including the main comparisons, invalid-choice bounds, correspondence controls and action breakdown. Empty cells in some columns reflect design differences such as no candidate category prompt for the geometric controller. The drawer instruction is reduced to a side in the records. The three motion adapters target software simulators only.

## Additional checks declared after launch and before reading outcomes

The [supplementary plan](protocol/addendum.md), [outline comparison](protocol/neutral.md) and [program study](protocol/program.md) record when these choices were made. The original outcome families remain fixed. The [recorder notice](protocol/recorder.md) and [operational addendum](protocol/hold_scope.md) document a terminal-state recording fix and the additional sensitivity check. No queried case was repeated to obtain another answer.

Use `python3 -IB extra.py` to reproduce the complete-answer analyses, per-policy multiplicity checks, rank and instruction strata, and balanced agreement with the RoboTwin expert. `test_extra.py` includes a constructed case where missing choices can imitate reduced sensitivity.

### Neutral outlines

[ntwin](records/ntwin.json.gz) and [ndojo](records/ndojo.json.gz) contain only the two added display conditions. Their internal V0 and V1 keys refer to the ordinary and switched achromatic display. The verifier joins these as N0 and N1 to the original conditions using start ID, policy, target mapping and task. It checks missing labels and numbers of reports as well as paired contrasts. The twelve comparisons share a single Holm correction. Run `python3 -IB neutral_verify.py` for the numerical audit and `python3 -IB transfer/compare_outlines.py` for a synthetic comparison of the prompts. `transfer/test_neutral.py` checks object pixels across sparse and crowded masks.

[Renderer measurements](records/initial_pixels.json.gz) describe changes to the initial candidate pixels. `pixels.py` reconstructs the medians. [Blind role labels](records/paired_roles.json.gz) were assigned by one AI assistant with access to anonymized public images and the instruction. `role_counts.py` counts yes, no and uncertain cases without joining them to model answers. The screen cannot establish human agreement or object truth.

### Python agent

[program_starts](records/program_starts.json.gz) contains the 473 usable RoboTwin starts, including those without a two-candidate question. [program](records/program.json.gz) has six assigned keys per start, one for each combination of the two policies and three displays. Text, show and view correspond to T, V and P. Missing outcomes are null with a technical reason. The report contains receipt digests, counts, timing and the time and hash of each returned report. It omits generated programs and chain-of-thought. The verdict requires the native event within the simulator horizon and does not require a success declaration. These scenes overlap the fixed questions and are never counted as a second independent set of starts.

Run `python3 -IB program_verify.py` to regenerate start pairing, seed and order checks, estimates, missingness bounds, task resampling, exact tests and delivery counts. `joint.py` checks agreement with the census, reports the first ten rank pairs separately, and applies the extra 40-test Holm correction. `test_joint.py` covers ties and simulated losses. The extra correction has no effect on the original decision rules.

In [transfer](transfer), program_tools implements the dual-arm adapter and program_policy shows the stopping, reporting and sampling rules. These components need the corresponding full PyRUA-Lean harness and a separately configured segmentation and inference service to operate. The offline archive contains the interface components required for the statistical and rendering tests. It does not provision model servers or execute generated programs. The program_sim excerpt shows the simulator side of the bridge. `python3 -IB transfer/test_terminal.py` exercises its native command protocol against a simulated counter, including duplicate commands after either kind of termination. This test needs no simulator or network.

All of the above checks are included in the top-level `verify.sh`. The reference files are intended for byte-for-byte verification with the indicated Python and NumPy versions.


## Compute used by the six external studies

The durations in [runtime.json](records/runtime.json) are sorted, anonymous seconds per single-GPU job. Each starts when the compute script writes its first timestamp and ends when that same script finishes cleanup. Times include loading and idle periods inside the job. They exclude the queue, provisioning, the initial scene census, pilot runs, CPU-only jobs and analysis. Interrupted launches and their continuations both consumed time. Their durations are recorded in separate lists. Run `python3 -IB costs.py` to sum the durations and verify the counts against the collection certificate. These are elapsed GPU allocation hours within the measured interval. They cannot tell us the number of useful GPU cycles, cost in currency or energy consumption.

## Per-task counts for the full agent

Use `python3 -IB program_tasks.py` to reconstruct the counts for all 50 RoboTwin task names. Each row retains only starts with all six receipts and no technical invalidity. For any two displays in order, the four cells count completions under the first only, the second only, both, and neither. Pooled rows count two policy outcomes per complete start. All task totals and aggregate discordant counts are checked against the original analysis. These tables are descriptive.
