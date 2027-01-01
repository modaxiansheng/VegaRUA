# RoboTwin 2.0 route correction

The earlier [program comparison](../../external/README.md) remains available with its original limitation. The generic tool hook had selected the RoboDojo motion path and gripper interpretation for a RoboTwin toolkit. [stage_native.py](stage_native.py) changes just that branch in a new source copy. [vega_twin.py](vega_twin.py) attaches the RoboTwin-specific adapter. The archive retains the original hook for comparison.

## Engineering check

From `repro/` run the following command with [the offline dependencies](../../requirements.txt) installed.

```sh
python3 -IB benchmarks/robotwin/test_route.py --synthetic
```

The test uses artificial cameras, joint encoders and a command recorder. It compares the old, native and corrected routes for six probes and checks two budget limits. The corrected and native commands must agree. This checks the motion interface only. No task reward is involved. The test uses the [included runtime subset](../runtime/) and [program tools](../../external/transfer/program_tools.py). To test the complete archived source instead, set `BASESRC` to a local `pyrualean` directory matching all 80 Python hashes in [sources.json](sources.json).

## Pilot records

[The 300 compact records](episodes.json.gz) correspond to 50 new starts × two models × three conditions. Each start appears in six rows of [cases.csv](cases.csv). T gives text, P gives an unmarked view and V gives the marked report when available. The CSV retains the layout seed, model seed, one-based randomized order and number of image pairs attached. The compressed records use zero-based order. [receipt.json](receipt.json) holds the frozen input identifier and SHA-256 digests for the records and [summary](summary.json).

Run `python3 -IB benchmarks/check.py` to validate all keys, shared start fingerprints, non-overlap of the original and new seeds, arm order, candidate exposures and the nine pooled and model-specific contrasts. It uses the same [independent estimator](../../external/program_verify.py) for both sample sizes. The original route remains the historical result. The new pilot has just one start per task and the two sets should be analyzed separately. See the [result guide](../README.md) for the unsuccessful comparisons and the exposure diagnostic.

