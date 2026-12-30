# VegaRUA

**When Do Candidate Images Help Robot Agents?**

[Reproduction guide](repro/README.md) · [ModelScope dataset](https://www.modelscope.ai/datasets/songziying/VegaRUA) · [Preprint](docs/paper.pdf) · [Project page](https://modaxiansheng.github.io/VegaRUA/)

A robot may follow a perception tool's recommendation even when the tool reports ambiguity. We switch which object it recommends, keep both candidates visible and trace the first accepted pick to a physical object. VegaRUA pauses unresolved motions and returns alternatives and action feedback. All model weights stay fixed.

### Reproduce the results

From a local checkout, run the checks on Linux with Python 3.12, Bash and GNU patch. No GPU, model download or simulator is needed.

```sh
sha256sum --check --quiet SHA256SUMS
cd repro
bash verify.sh
```

[Qwen replication](repro/replication/README.md) · [Interface ablations](repro/ablation/README.md) · [Inspect a pick](repro/interface/README.md) · [Evaluate another policy](repro/decisions/README.md)

## What changed on 31 December 2026?

The data and code now cover **34,240 accepted closed-loop episodes** on LIBERO and LIBERO-PRO. This update adds 4,800 Qwen episodes and 9,600 interface comparisons. It retains the original 19,840 episodes. The linked preprint and project page describe the earlier release.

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
