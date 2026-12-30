# Candidate feedback and reset replay

This directory contains the tool code that determined how candidate objects were presented and selected in six closed-loop evaluations. It also contains 960 generated LIBERO resets. The offline tests exercise public reports, action refusals, the candidate images and host-side event attribution. They use scripted inputs, run entirely on CPU and make no network calls.

## Quick start

Use Linux, Python 3.12, GNU `patch`, NumPy and Pillow. The versions used for the offline checks are in `requirements.txt`. With these dependencies available, run the following from this directory.

```sh
sha256sum -c SHA256SUMS
python3 -B check.py
python3 -B probe.py fresh --save pictures > trace.json
python3 -B bank.py
```

The checks should report eight passing tests. The probe writes two images per illustrated example to a new directory and emits JSON. Compare `pictures/show/` with `pictures/show_moved/` to see how the marked scene and crop sheet change. The bank check should report 40 tasks and 960 distinct values in every other field. Neither a simulator nor model files are required for these commands.

## Connect a choice to the action evaluator

Run `python3 -B walkthrough.py` here. In each condition the real candidate interface generates a report and rejects a pending pick. The supplied callback receives the instruction, the visible grounding report and any pictures. It returns a zero-based displayed index. The host calls the one-based candidate API, requests an action and stops at acceptance. The scorer then links that action to an object in a three-object synthetic scene. A fixed first-entry policy gives A = 1, B = 0, C = 0. A toy policy that checks for a blue crop gives A = 1, B = 1, C = 1. The script checks these values and prints the decision fields used by the paired evaluator.

To exercise a different policy, call `evaluate(choose)` with your own `choose(instruction, report, png_bytes)` callback. The evaluator log and simulator IDs stay on the host side. This fixture uses synthetic measurements and mocked physical motion. It supplies no completion result. A new closed-loop trial needs real simulation, its own policy service, the hardware-independent action budget and an episode-level success check. For the fixed-question evaluation use [the decision runner](../decisions/README.md).

## Which version to use

| Profile | Evaluation | Reset IDs | Study conditions |
|---|---|---|---|
| `original` | Qwen3.8-27B and Gemma 4-31B-it on LIBERO | distributed 16–39 | five |
| `pro` | Gemma 4-31B-it on LIBERO-PRO | distributed 0–4 | text and show |
| `fresh` | Gemma 4-31B-it and Qwen3.8-27B on the same 40 base tasks with new resets | local 50–73 | five |
| `cross` | Original Gemma 4 interface with the Fresh replay host | local 50–73 | four, excluding the warning |

The `cross` profile combines all original feedback and scoring components with the same scene host, state loader, canonical digests and bank as `fresh`. The offline probe exercises all scripted cases, including the synthetic warning fixture. Its trace digest equals `original`. The study used four conditions and never launched a warning group on Cross. `snapshots.py cross --out cross-src` builds the version used for this comparison in the released subset. The complete Cross runtime manifest had SHA-256 `01096d2ee23395f71b7ef9dc36bc5e18f3764caf2249c6af487262ac52d34432`. This subset omits the full runtime and the separate dojo host.

The additional `strict` profile preserves the unscored preflight version of `fresh` before the signed-zero check described below. Both use the same candidate interface.

The original interface refuses the first unresolved pick, then permits a repeat at the same place. The PRO and Fresh interfaces queue a numbered report, block motion while feedback is pending and keep refusing an unresolved pose. After the response, the next cell can use `robo.candidate(group, number)`, pass a candidate directly or refine the query. The numbered lookup checks that the scene step has not changed. In `fresh`, an eligible warning is also delivered when the Python cell discards the locate result. If the picture query is skipped, `fresh` omits the extra skip explanation in the locate result. The original and PRO versions retain that explanation. Changes in reset selection accompany the interface changes.

Run `python3 -B probe.py original` or `python3 -B probe.py pro` to inspect another version. The probe exercises all switches on all versions for regression coverage. PRO study results cover only the two ordinary conditions.

| Condition | Environment switches | Effect |
|---|---|---|
| `text` | `P2_CHOICE=0` | Ordinary candidate report |
| `text_moved` | `P2_CHOICE=0 P2_DOUBT_TOOL=all` | Favor the original second candidate where eligible |
| `show` | `P2_CHOICE_MODE=show` | Add a numbered overview and crops when eligible |
| `show_moved` | `P2_CHOICE_MODE=show P2_DOUBT_TOOL=all` | Move the recommendation and number the pictures accordingly |
| `text_warn` | `P2_CHOICE=0 P2_DOUBT_WARN=1` | Warn against using order, scores and returned pose as evidence of intent |

`grounding._promoted` operates on ambiguous reports with two eligible leading candidates. It excludes qualifier-ranked results, internal paused lookups, flagged leading candidates and recognized order explanations. The intervention swaps the first two candidates and assigns the higher of their scores to the new first candidate. The returned pose, list order, score assignment and visual labels can change together. Ties remain ties. The original ordered pair goes to the scorer. Showing pictures has a separate eligibility check in `_settle` and `question_for`.

## Evidence and scope

* `src/pyrualean/` holds the fresh components. The three unified diffs under `patches/` reconstruct the strict preflight, PRO and original components in succession. The preflight profile uses the same reset archive and omits the signed-zero table. `snapshots.py` removes the independent reset archive from both older profiles. It verifies every resulting file against `SOURCES.json`. For example, `python3 -B snapshots.py original --out original-src` exports an importable subset in a new directory.
* `SOURCES.json` pairs the SHA-256 of each archived input with its released hash. The extraction rules in `snapshots.py` show which lines were retained. Grounding, primitives, grasp geometry, release positioning, decision handling, scoring, episode termination, the scene host and the fresh loader retain complete archived bodies with an added change notice. The other files extract the guide, picture path, response and finish methods, image encoders and small import shims. The chooser accepts only picture mode. The empty package initializers avoid loading other backends.
* `probe.py` supplies synthetic masks and measurements. It attempts the unresolved pick twice without printing either result, collects feedback, then chooses number 2. It stops each permitted pick before physical motion. Its separate `scoring` object is evaluator output. The policy receives no object identities, reset metadata or goal predicates from it. `events.py` contains the archived switch table and event decoder. It uses the first accepted pick after a reported ambiguity, even if lifting fails.
* The eight tests include a check of seven scripted traces per profile. Their text, geometry and scoring digests were obtained by running the probe against the full archived source trees. During packaging all four sets of traces also matched the archived code's PNG hashes in the same environment. The portable checks compare image delivery and changes under relabeling. PNG bytes can vary with fonts, Pillow and compression. `fixtures.json` contains public candidate measurements from two unscored simulation checks, labels 50 and 73, and ten expected digests. They cover the returned groups, skipped actions, next-step instructions and warning flags. They omit the task instruction and images.
* If the original sources are available, `python3 -B snapshots.py fresh --reference /path/to/src` verifies the archived hashes and repeats the extraction. Supply `--bank /path/to/fresh_bank.zip` if stored separately. `python3 -B probe.py fresh --reference /path/to/src` directly runs the same synthetic calls on that source tree. Compare its JSON to the shipped probe output. The other profiles support the same reference checks. Only `fresh` and `strict` use the ZIP.

This is a component release. It excludes the full policy harness, launch infrastructure, model servers, segmentation service, simulator assets, raw episodes and model weights. `weights.sha256` identifies external files only. The probe cannot measure policy performance, reproduce a full trajectory or estimate task success.

### Verifying a separately held runtime

The complete preflight manifest had SHA-256 `34e5d6b95feb08b9801a0b008b607ec19a50d55f7e484a1254ade981bf54ce8f`. Replacing `hosts/fresh_state.py` and `hosts/libero_scene.py` and adding `hosts/canonical.json` produced the run manifest `c3997ff2c8e56ecdb51986f1c9c1cbdb132000e75052fc532c9a45d78b789554`. The ZIP, candidate interface, rendering and scoring code did not change. These two hashes identify the archived runtime manifests. The public subset has its own `SHA256SUMS`.

With the original preflight archive, the following commands check the manifest transition and reconstruct the source tree in a new directory. The first needs only the original checksum file. The second also requires the complete preflight `src/` tree including the ZIP.

```sh
python3 -B rebuild.py /path/to/preflight/SHA256SUMS
python3 -B rebuild.py /path/to/preflight --out restored --source-only
python3 -B snapshots.py fresh --reference restored/src
```

`rebuild.py` removes the public change notices from the two host files to recover the exact archived bytes and checks their original hashes. All 82 reconstructed source-tree files were verified against the run manifest. The reconstructed full manifest also matched all 116 entries byte for byte. Omitting `--source-only` requests the full tree and requires every original driver file as well. Only the source-tree reconstruction and full manifest transition were tested here.

## Independent reset bank

For each suite in order `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, the bank has 10 tasks and 24 slots per task. The four step caps are 220, 280, 300 and 520. A label from 50 to 73 indexes a generated reset directly. There is no wrapping into the 50 distributed rows.

For zero-based suite index s, within-suite task t and label i, let u = 10s + t. The simulator seed was `202612280 + 100*u + (i-50) + 10000*k`, with retry index k equal to zero throughout this archive. The policy sampling seed was `1000000*i + 1234 + 2000*u`. Seeded Python and NumPy initialization, including deterministic substreams for seedless generators, precedes the native reset. Each ZIP member stores the flattened state, model body positions and quaternions, a BDDL digest, free-body position fingerprint, settled-state digest and two step-zero PNG hashes. It contains no pixels.

The offline audit checks complete membership, finite arrays, body rotations, seed schedules, task identity, the archive checksum and duplicates. It recomputes the millimetre-rounded XYZ fingerprints from the flattened states using the supplied layouts. It checks the stored settled and paired image digests for uniqueness. Recomputing those two types of digest requires a simulator.

### Settled-state validation

The checker first compares the original SHA-256 of `np.round(state, 7).astype("<f8").tobytes()` with the digest in the ZIP. If that test fails, `fresh` requires finite values, copies the same rounded vector and encodes every exact zero as positive zero. It compares the resulting bytes by SHA-256 to the stored canonical digest for this exact original digest. A match emits `AUDIT_SIGNED_ZERO` with the reset tag. The procedure never writes back to the simulator. Any nonzero change surviving the original seven-decimal rounding still fails. Both PNGs remain subject to exact byte-hash checks.

A second independent replay in the original environment checked all 960 original settled-state digests and all 1,920 PNG hashes before recording the alternate digests. `hosts/canonical.json` maps each original digest to a unique alternate digest. The offline audit verifies its published checksum, all 960 keys and all 960 distinct targets. It does not re-simulate these scenes.

### Optional simulation checks

Use a trusted local installation of RLinf LIBERO-PRO with the `liberopro.liberopro` import path, its base tasks, BDDL files, assets and initial states. Configure its paths before running the commands. Benchmark state loading uses the upstream PyTorch deserializer. The CPU checks also require robosuite, MuJoCo, their Python dependencies and Mesa software EGL with llvmpipe. For a stable local configuration set `PYTHONHASHSEED=0`, `LP_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Run a single simulator per process.

```sh
python3 -B bank.py --distributed
python3 -B bank.py --simulate libero_spatial 0 50 --regenerate
python3 -B bank.py --simulate libero_object 2 58 --regenerate
python3 -B bank.py --simulate-all
```

The first command checks all 40 task-file digests and compares each reset against the 50 distributed states of its task. It found zero collisions in 48,000 comparisons on the local installation. The simulator verifies the BDDL digest, restores the frozen model arrays and state, takes 15 settling steps with an open gripper, and checks the rounded state digest. It then checks the step counter, initial success flag, free joints and PNG hashes. `--regenerate` also checks all three captured arrays against a fresh seeded native reset before restoration. A failed state or image check stops the run. The `settled_check` field distinguishes the original and signed-zero paths.

### Cross-environment spot check

The local check used LIBERO-PRO revision `d1e11fb181b8544487d27742c0caa3a4d46452ad`, Python 3.12.3, robosuite 1.5.2, MuJoCo 3.3.0, PyTorch 2.5.1 CPU, NumPy 1.26.4, Pillow 13.0.0 and Mesa software EGL. Four scenes were checked on this second machine. The remaining 956 were audited offline here.

| Suite | Task | Label | Original digest | Head and wrist PNG checks |
|---|---:|---:|---|---|
| libero_spatial | 0 | 50 | Pass | Both pass |
| libero_object | 2 | 58 | Differs at seven signed zeros | Both pass after the signed-zero check |
| libero_goal | 5 | 67 | Pass | Both pass |
| libero_10 | 9 | 73 | Pass | Both pass |

The strict preflight run for object task 2, label 58 stopped before rendering even though the seeded native arrays matched the bank. After 15 steps the largest absolute difference between the local state and an independent replay in the original environment was `1.732053978984098e-14` across 110 components. The two arrays were numerically equal after rounding to seven decimal places. Seven zero values had opposite signs at zero-based indices 42, 43, 72, 75, 96, 104 and 109. SHA-256 over the rounded little-endian float64 bytes distinguishes these signs.

The original replay matched the archived digest `6c50fb64f3486e9d0f393876b6fb92d3819e94d2a1d28ba3548a31e7374f70bf`. The local digest was `a20e6a6a5add2f267abfb57695e1ec27b7e4c5cd1a5bdc8ed0e4bffa6f9d11a3`. Replacing both signs of rounded zero with positive zero gave `5f5953b2aaf1df34a82abc6959cad1e519797b17733f1d4863d1bd49bfd147a5` on both arrays. The independent diagnostic reproduced the earlier local state byte for byte, emitted `AUDIT_SIGNED_ZERO`, and matched both camera PNGs. The updated public replay also passed with `--regenerate`. The older `strict` profile still reproduces the original failure on this machine.

`serialization.json` retains the two 110-component arrays from this diagnostic. The regression test verifies both paths, checks that neither input changes, and rejects 110 separate perturbations of one component by `1e-7` as well as nonfinite inputs. This check uses only the two saved arrays.

## Attribution

See `LICENSE` and `NOTICE` for the Apache 2.0 terms, upstream PyRUA-Lean attribution, changes and third-party notices. The historical Python import path is preserved. External software, benchmark assets, checkpoints and any separately acquired models remain subject to their respective terms.
