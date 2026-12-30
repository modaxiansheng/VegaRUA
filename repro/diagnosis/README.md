# Original-interface trajectory diagnosis

This exploratory analysis asks when the policy could first use a marked tool response and where a gain in object choice failed to translate into task completion. It describes the original interface. The revised-interface results have separate tables in [closed](../closed/README.md).

## Reproduction

From this directory, run the following commands with Python 3.9 or later. The code uses only the standard library and reads the two adjacent original-interface episode tables. No simulator, internet connection or model is needed.

```sh
python3 -IB audit.py > check.json
cmp report.json check.json
```

For a narrower check using just the scored episode tables, use `python3 -IB audit.py --closed-only`. This mode recomputes membership, object choices, task outcomes and strata. It omits event timing, source links to the first ambiguity, holding and success declarations.

## What is checked

1. Both models have all 4,800 keys from 40 tasks, 24 reset indices and five conditions. For each model, the four primary conditions must share two distinct, identified objects in the same order at the first ambiguity. Each must have an accepted pick following an ambiguity. This gives 201 Gemma scenes and 248 Qwen scenes. Intersecting on suite, task, reset index and both ordered IDs gives 111 shared scenes from 13 tasks. Queries may differ. All three sets are checked against the original membership digests.
2. `events.jsonl.gz` has 2,168 unique records. It covers both ordinary Gemma arms for every scene (960 × 2) and the ordinary Qwen visual arm on its 248 matched scenes. The model, cell, suite, task and seed identify a row. Each event row must agree with the scored table on task completion, the presence of ambiguity and of a subsequent accepted pick, and whether that pick has any source link. Feedback timing is included only for matched visual episodes with an attached first report.
3. The six task-outcome strata partition all 960 ordinary Gemma pairs. The two bits in `right_01`, for instance, mean an incorrect first target under text and a correct first target under marked feedback. These strata depend on observed behavior. They do not estimate the effect of changing a pick while holding the rest of a trajectory fixed.

## Event definitions

- `accepted` counts all non-refused picks during the episode. `claimed_success` records a success declaration. `solved` is the recorded final task outcome.
- `doubt_step` is the simulator step of the first reported ambiguity. `pick_step` refers to the first non-refused pick following any reported ambiguity. Either field can be absent (null). An accepted pick can target another object and need not lead to a successful lift. `held` records a positive holding indicator at this pick. `source` is its zero-based report index in the original scorer, with null for no link. Only zero links to the first report.
- In `visual`, the first report must be marked attached and the first picture reply must contain references to both the marked view and crops. `start` and `end` are cumulative simulator steps before and after the Python cell returning the pictures. An earlier pick satisfies `pick_step < end`. Equal steps cannot establish whether a model saw the feedback before acting. `doubt_step < end` indicates that simulation advanced in the same cell after the ambiguity. `empty_stdout` means exactly empty standard output. Return values and image attachments can still carry information.
- `next_cell` is populated only for an attached report with a pick at or after the feedback step. It describes syntax in the immediately following Python cell, aligned with its saved message and tool turn. `locate` detects an attribute call named locate. `same_query` requires its first argument to be a literal matching the original query. `candidates` detects literal access via a subscript or get. Syntax does not establish execution or which object a call targeted.

## Numerical checks

In Gemma's 201 ordinary visual episodes with four-arm matches, all 201 first picture pairs were attached. There were 44 strictly earlier picks, 53 cells with additional simulation steps after ambiguity and 62 empty standard outputs. These events overlap.

| Ordinary visual arm, 111 shared scenes | Gemma | Qwen |
|---|---:|---:|
| First picture pair attached | 111 | 111 |
| Pick strictly earlier than feedback | 24 | 0 |
| Empty standard output | 32 | 0 |
| Pick linked to the first report | 12 | 89 |
| Next cell contains a locate call, among non-earlier picks | 87/87 | 26/111 |
| Next cell accesses a candidates key, same subset | 32/87 | 83/111 |

On the 433 Gemma pairs with an accepted post-ambiguity pick in both ordinary conditions, correct targets rose from 282 to 317 and correct targets with a holding signal rose from 242 to 278. Final successes rose from 177 to 183 on these pairs. The other 527 pairs contributed a net loss of three, leaving a net gain of three on the full 960.

| First target in text / visual | Pairs | Text solved | Visual solved | Difference |
|---|---:|---:|---:|---:|
| Incorrect / correct | 55 | 8 | 45 | +37 |
| Correct / incorrect | 20 | 14 | 1 | −13 |
| Correct / correct | 262 | 148 | 133 | −15 |
| Incorrect / incorrect | 96 | 7 | 4 | −3 |
| No ambiguity in either arm | 387 | 202 | 203 | +1 |
| Remaining pairs | 140 | 26 | 22 | −4 |
| Total | 960 | 405 | 408 | +3 |

On the two-mug task (LIBERO-10 task 4), text solved 23/24 and visual solved 9/24. In nine visual episodes and zero text episodes the policy declared success with just one accepted pick and the final check failed. The nine visual reset indices are 20, 21, 23, 25, 26, 28, 30, 34 and 35. For index 20, the first ambiguity and accepted pick were recorded at step 0. The picture cell ended at step 113 with empty standard output. A declaration of success did not change the unsuccessful score.

## Scope and provenance

The released numeric event records support new counts and intersections. They cannot reconstruct model reasoning, rerun perception, verify image contents, or recover the original prompts, messages and generated code. The archive-to-table transformation is provided in `extract.py` for inspection. Extraction checks the selected-run inventory and row digests, model and sample seed, and picture references. It relies on the archived scorer's object identities and source links. The matched sets are conditional on behavior and cover only a subset of the tasks. These diagnostics cannot isolate a causal contribution from any particular revision to the interface.

An archive custodian can run the optional transformation in two steps. The first emits a self-contained Python program with matched keys from the two scored tables. The second takes a directory of archived runs and a directory with the original selection manifests. These inputs are unnecessary for recomputing the published statistics.

```sh
python3 -IB extract.py --prepare > convert.py
python3 -IB convert.py "$RUNS" "$SELECTION_MANIFESTS" > rebuilt.jsonl.gz
```

The event table SHA-256 is `11fb1fd5430a10e120140dfdbd547ee81d537c88eeebd7ad2848b3488f354794`. Compression libraries can produce different compressed bytes. Compare decompressed records when checking an independent conversion.

## Revised-interface timing

Run `python3 -IB fresh_trace.py` to reproduce `fresh_trace.json` from 904 records in `fresh_trace.jsonl.gz` and the closed-loop tables. These 226 four-way matches have distinct first candidates and an accepted pick in every main condition. The trace stores the first ambiguous report step, the end step of the Python cell that returns the first decision group and the first accepted pick step. The extractor checks that the group came from that query. Strictly earlier means a smaller step count. A step tie cannot by itself prove model comprehension. Flags identify an empty stdout, any skipped operation, the paired picture references and the original report index associated with the pick. The same one report in each visual arm had no attached pictures. We retain both records for the main comparison. Direct-link and picture-present subsets are exploratory.

The optional `--prepare` switch emits the read-only converter for an archive with the original run manifest and trajectory files. It contains only matched keys and extraction logic. Raw conversations and tool responses remain outside this release.

The geometry audit also stores the first two nearest-body distances for the pick, the identities and geometric measurements for the original candidates and the pick, and digests for initial inputs, generated cells and the first ambiguous query with its geometry. No input image, dialogue or program text is needed to test digest equality. These digests allow consistency checks across arms. They cannot establish the contents of the original program without the private trajectory archive. The matching and radius analyses are exploratory.

## Remaining failures under the revision

Run `python3 -IB remaining.py` to reproduce the post hoc accounting in `remaining.json` for revised Gemma (Fresh and PRO) and revised Qwen (Fresh). We count an episode once per display. Among unsuccessful finishes, first separate episodes that ever reached the task goal during the rollout. For those that did not, check whether an ambiguity was reported and whether the program then issued a non-refused pick. Classify its target as an outstanding goal, another object or unknown. These classes describe observed paths and do not identify the effect of changing a component.
