# VegaRUA replication materials

The paper studies how recommendations from a perception tool affect the objects a robot selects. This package supports auditing the reported measurements and replaying the candidate interface. It includes no model weights. It does not run a full robot policy or regenerate an episode from pixels. Each directory has its own README describing units, dependencies, and limitations.

| Directory | Included evidence |
| --- | --- |
| [decisions](decisions/README.md) | Four exact decision examples, an adapter for a new policy, coverage and scoring checks, and subset reference results for 368 first-cell questions |
| [paired](paired/README.md) | 3,840 original Gemma 4 episodes on the exact revised starts, 3,840 reused rows, paired analyses, input and event checks and current figures |
| [closed](closed/README.md) | 16,000 episode rows in four separate evaluations, paired estimates, uncertainty, retry sensitivity and earlier plots |
| [diagnosis](diagnosis/README.md) | 2,168 original and 904 revised trajectory event records for timing and attribution |
| [history](history/README.md) | 54,525 sampled decisions, 4,320 earlier control episodes and separate audits |
| [interface](interface/README.md) | Versioned candidate feedback code, reference probes, external file digests, 960 simulator resets and an end-to-end offline choice example |

Start with [the model adapter](decisions/README.md) to test a new policy on fixed reports. Use [the action example](interface/README.md) to follow a synthetic pick from the returned options to its physical-object label. See [Data and software terms](TERMS.md) for the scope of the materials.

The five main evaluations contain 19,840 distinct episodes. The revised four-condition subset is reused once in the paired comparison and adds no new rows. The earlier controls remain separate.

On Linux with Python 3.12, the statistical checks use only the standard library. Run `bash verify.sh` in this folder. Interface tests additionally require GNU patch, NumPy and Pillow. Refer to the interface README and the included third-party license and notices before using the code. The independent resets index new configurations of the same 40 tasks. The fixed questions are derived from Qwen trajectories and provide no additional independent closed-loop episodes.


The verification script recomputes 16 JSON reports and runs a separate implementation of the paired contrasts. Generate the quantitative figures with `python3 -B paired/figures.py plots` after installing Matplotlib. The two decision examples in the manuscript use archived imagery.

These materials are for offline research on simulated behavior. The interface can delay actions or present an incomplete list of detections. It provides no deployment or safety guarantee. The released state bank comprises generated configurations of existing tasks. Access to the original simulator distributions, model files and external services is governed by their respective providers.
