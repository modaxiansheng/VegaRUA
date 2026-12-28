# VegaRUA

**When Do Candidate Images Help Robot Agents?**

[Preprint](docs/paper.pdf) · [Interactive study](https://modaxiansheng.github.io/VegaRUA/) · [ModelScope](https://www.modelscope.ai/datasets/songziying/VegaRUA) · [Replication guide](repro/README.md) · [Evaluate another policy](repro/decisions/README.md)

A perception tool can warn that two objects look alike and still hand the robot a pose it can execute. We change the recommended object, keep both candidates visible and track the first accepted pick by physical target. VegaRUA pauses unresolved motion, returns the alternatives and reports skipped actions. The weights stay fixed.

## What changes on the same 960 starts?

Gemma 4 uses the same states, initial camera frames, seeds and budgets in both versions. Results below count ordinary recommendations. Each row uses the same 40 LIBERO tasks with 24 starts each.

| Interface | Text | Numbered image and crops | Image gain |
|---|---:|---:|---:|
| Original | 405 / 960 | 415 / 960 | +1.04 points |
| Revised | 377 / 960 | 499 / 960 | +12.71 points |

The change in the image gain is **+11.67 percentage points** with a 95% task interval of 3.65 to 20.52 and a two-sided task sign-flip p of .00976. This includes 84 additional successes with pictures and 28 fewer successes with text. The original interface ran after the revised results were known. Changes to the guide, motion refusal, evidence and reminders were tested together.

On 170 starts with the same object pair and an accepted pick in all eight runs, sensitivity to the recommendation falls with images. The estimate rises with text, with an interval that spans zero. This contrast is sensitive to exclusions. Just 4 of the 54 net changes come from the 37 starts with a documented early pick in both original image conditions. The analysis does not establish mediation by the timing of a pick.

## Reproduce and extend

- Run the statistical audit on CPU with Linux and Python 3.12. It recomputes 16 reports and checks the paired results with a second implementation.
- [Trace a choice to the target of a pick](repro/interface/README.md) and check 960 simulator resets with no model calls.
- [Test the fixed-question runner](repro/decisions/README.md) on four archived examples. The same adapter reads a separate 368-question bank. The small package includes the reference scores and input inventory. The complete bank is held by the project. [Ask about access](https://github.com/modaxiansheng/VegaRUA/issues/new) and describe your intended use without including private credentials.
- [Inspect the paired analysis](repro/paired/README.md), including exclusions, retry records, attribution checks, timing splits and per-task counts.

~~~sh
cd repro
bash verify.sh
~~~

There are 19,840 main episodes across five experiments. The comparison reuses 3,840 revised rows and adds 3,840 original rows. The 4,320 earlier control episodes and 54,525 sampled single decisions are counted separately. The single-decision result for five models is limited to the primary Qwen-derived LIBERO-PRO questions. Only Gemma 4 runs the revised closed-loop interface.

All results are from simulation. Check [terms and provenance](repro/TERMS.md) before reuse. No weights, full program histories, live inference endpoints or complete simulation harness are distributed here.
