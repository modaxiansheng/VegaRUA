# Same-start comparison for Gemma 4

The question is whether adding a numbered scene and crops changes task success more with the revised interface. The follow-up uses exactly the 960 saved initial conditions of the earlier revised evaluation. It adds 3,840 original-interface episodes and reuses 3,840 revised episodes without rerunning them. The two batches were scheduled separately. The original interface was tested on these starts only after the revised results were known. The [dated protocol](protocol.md) records the order and the estimands. Its SHA-256 is checked by the accounting script. This record is internal and carries no external timestamp certification.

## Run the analysis

From the parent directory use Python 3.12 on CPU. The statistical programs use the standard library. Each emits JSON apart from the independent check. The parent verification script compares the outputs to the saved reports byte by byte. The figures require Matplotlib.

~~~sh
bash verify.sh
python3 -IB paired/paired.py
python3 -IB paired/independent.py
python3 -IB paired/exposure.py
python3 -IB paired/tasks.py
python3 -IB paired/diagnostics.py
python3 -IB paired/accounting.py
python3 -IB paired/timing_split.py
python3 -B paired/figures.py plots
~~~

## What is paired?

A start is one suite, task number and local reset label from 50 through 73. Each version has ordinary text, switched text, ordinary show and switched show. A switch promotes the original second candidate whenever eligible. Camera access under text is retained. The revision changes instructions, motion guards, repeated refusals, reporting of unprinted options, explicit candidate lookup and the finish reminder. The two actual guide blocks are in [guides.json](guides.json). Treat this as a comparison of two complete interfaces.

| Input | Contents |
| --- | --- |
| original.jsonl.gz | 3,840 newly run original episodes using the same schema as [closed](../closed/README.md) |
| ../closed/fresh.jsonl.gz | Revised episodes. The script verifies the existing archive hash and reads only the four relevant cells for the paired analysis. The warning remains a separate control. |
| ../interface/src/pyrualean/hosts/fresh_bank.zip | 960 reset records with task, state and camera digests |
| inputs.jsonl.gz | One row per version, condition and start. Sampling seed, step budget, attempt number, raw result digest, issued row digest, exact and normalized prompt fingerprints, camera and options digests |
| retries.json | The four excluded attempts affecting this comparison, with the accepted attempt number. One newly run group was replaced in full at the original context limit. |
| exposure.jsonl.gz | Clock order, attachment indicators, source and geometry digests and pick margins at first ambiguity. No row is expected when the episode has no such event. |
| finishes.jsonl.gz | Accepted pick count, claimed success, checked success and result digest for every episode |
| utilization.json | Wall durations and summaries of the approximately 10-second device samples for all 192 accepted groups. Invalid attempts and queue time are excluded. |

The group key is the version, condition and reset index. A group includes 40 tasks and contributes only its earliest complete, technically valid attempt. Rows from partial failures are never spliced together. The CPU audit checks keys, seeds, caps, membership of the saved bank, row hashes, the attempt ledger, and equality of the camera, normalized input and inference option digests. Initial prompt hashes must be identical across conditions of a version. Across versions they differ by the guide block. Normalization replaces that exact block with a constant before hashing and includes task, initial images, host and inference settings. Full messages and launch logs are private. Hash equality verifies consistency of the issued records. The archive alone cannot reconstruct the raw prompt or re-establish physical execution.

The optional [extractor](extract.py) checks separately held original log directories against the released rows. Use the group directory that contains rows.jsonl and the duplex subdirectory. Give the version (original or revised) and condition (text, text_moved, show, show_moved). It needs the original files locally, reads no network services, and never executes the logged programs. In the archived environment it checked all 192 groups, including raw result hashes, both initial PNG files, the exact change of guide, exposure events and termination records. The standard verification script does not need raw records.

## Reading the reports

- **paired.json** reports the two ordered tests under success.D_U and mechanism.D_B. The first uses every start. The second requires the same two ordered identifiable objects and a subsequent accepted pick across all eight trajectories. An accepted pick need not lift an object. Entries use proportions and raw counts, with two-sided exact task sign flips and whole-task percentile intervals. The 3 by 3 joint matrix has original rows and revised columns ordered by text win, tie and show win. The common support, own supports, all-start event, omitted retries and task breakdowns remain separate. The result for the secondary comparison is sensitive to these choices.
- **exposure.json** separates strict leads, equal simulator steps and later picks. A tie cannot prove within-step order or that the model inspected an image. The same-source flag compares the executed Python prefix through the first pictured reply across the four visual conditions. The 2 cm margin is the distance to the next closest body minus the distance to the assigned body at the pick. No observation has a direct first-report link in every arm.
- **tasks.json** gives per-task totals, the two-mug case, failed declarations and helpful versus misleading suggestions. Correct-at-pick uses remaining goals. The single-target analysis uses the unique goal candidate at the initial report. These are different criteria.
- **diagnostics.json** is exploratory. It partitions tasks by whether the old distributed evaluations contained any four-way match. Each partition includes all Fresh starts of each task. It also reports finite-bank worst cases for missing binary entries and the decomposition by membership in the 170. Membership depends on the trajectories. The analyses cannot establish mediation or predict performance on unseen tasks.
- **timing_split.json** partitions the 170 common starts by measured lead, simulated motion and geometry. These post hoc checks locate the counts, without ascribing the effect to a particular guard.
- **accounting.json** counts each scored episode once across five studies. Its two device time sums refer only to the eight arms compared here, without the warning. They are measured group durations, not counterfactual speedups.
- **independent.py** uses an independent row reader, integer contrast vectors, exact convolution over task totals and a second bootstrap implementation. It checks the two planned contrasts and two selection checks, both with and without the four affected reset labels.

The paper reports the full comparison and adverse cases. The analyses cannot separate individual components of the execution rule, random batching effects or the impact of a single first pick on later task success.
