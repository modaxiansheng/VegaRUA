# Fixed rule controllers

These controllers implement instruction-conditioned policies for a known set of simulated tasks. They use an initial head and wrist observation, calibrated depth, a robot mask, a frozen crop ranker for basket instructions, and feedback from PyRUA-Lean motion tools. The robot and control budgets are fixed. The controller never receives the suite identifier, a success label or an object identity from the evaluator.

## Reproduce the published counts

From `repro/`, run these offline checks with the [analysis packages](../../requirements.txt) installed.

```sh
python3 -IB benchmarks/controllers/test_policy.py
python3 -IB benchmarks/check.py
```

| Record | Unit | Scoring code |
| --- | --- | --- |
| [lib.json.gz](lib.json.gz) | 2,000 distributed LIBERO starts | [native_stats.table](native_stats.py) |
| [pro.json.gz](pro.json.gz) | 10,000 starts across five perturbations | [native_stats.arrange](native_stats.py) |
| [dev_lib.json.gz](dev_lib.json.gz) | 800 paired development layouts | [paired_stats.analysis](paired_stats.py) |
| [dev_pro.json.gz](dev_pro.json.gz) | 800 paired development layouts | [paired_stats.analysis](paired_stats.py) |

Each compressed file holds a single JSON value. The `items` field contains start-level records and `summary` holds the independently checked target. The audit rebuilds all four summaries and compares them, including every task and interval. For distributed runs `first` is the first successful step, `native` indicates success by the budget, `terminal` checks success at exit and `steps` counts native commands. Timing measurements describe the recorded run. In the development files, the two scores for each key are `before` and `after`, with `final` as the exit predicate. A true `shared` flag reuses the same result on a common branch.

The fixed-policy reports use 20,000 bootstrap replicates with 40 base tasks sampled with replacement. Each sampled task carries all its starts and perturbations. The PRNG seed is 20261231. Zero-based indices 500 and 19,500 give the two interval limits. The paired checks use the exact two-sided task sign-flip distribution. LIBERO's development result is the second of two planned comparisons. Its unadjusted p = .048828125 and the first round's p = .078125 give .09765625 for the second round after Holm correction. Only the 800-layout second round enters the five-benchmark table.

## Inspect or run a policy

[execute.py](execute.py) supplies the public entry points. [policy/adapter.py](policy/adapter.py) implements the calibrated camera and motion interface. [policy/recipe.py](policy/recipe.py) ranks visible candidates and binds the observation-specific basket table. [updated200](policy/updated200.py) dispatches the LIBERO policy and [p2_policy](policy/prodev/p2_policy.py) handles PRO. `act(..., original=True)` exposes the earlier policies for development inputs. Each execution uses a single arm adapter and one scene per process.

[Source digests](policy/sources.json) distinguish the frozen files from extracted functions and portable copies. The latter omit local cache builders and development entry points. The two food routines accept the current observation table in memory. The SigLIP loader reads the bundled checksum manifest. [The simulator subset](../runtime/) contains the shared PyRUA-Lean motion code and the distribution-state scene host. The policy remains single-process because the LIBERO adapter temporarily binds a basket handler for each request. During the release audit, recomputing the ranker from archived observations and frozen scores reproduced the selected candidates for all 650 LIBERO and 3,250 PRO basket inputs. The observation caches and raw logits are excluded.

### Optional fresh simulation

The standard checks above never launch a robot simulation. For a fresh run, supply a compatible local LIBERO-PRO installation with MuJoCo, its assets and CPU EGL rendering. Install the inference packages used by the [SigLIP loader](policy/retrieve.py) for basket requests, including PyTorch, Transformers and the tokenizer dependencies. Obtain the [pinned local SigLIP 2 files](policy/CHECKED.json) separately. The loader verifies each SHA-256 digest and uses local files only. No training, online model API or remote scheduler is involved.

1. Check the distributed assets and build the four environment suites using the [state reconstruction instructions](../../scale/README.md). Keep the generated `bddl_files` and `init_files` under a separate directory.
2. Use [overlay.py](overlay.py) with an installation root containing `env/liberopro/liberopro`, the generated directory and a fresh output path. The overlay checks the installed source hashes before creating local symlinks. The source tree stays unchanged.
3. Run a single assigned start. The three positional inputs denote the base suite, zero-based task and zero-based state. Omit `--variant` for standard LIBERO. PRO accepts `swap`, `object`, `lan`, `task` and `env`.

```sh
python3 -IB benchmarks/controllers/overlay.py "$SIM_ROOT" "$EXTRA_SUITES" "$NEW_OVERLAY"
python3 -IB benchmarks/controllers/execute.py libero_10 0 0 --overlay "$NEW_OVERLAY" --weights "$SIGLIP_DIR"
python3 -IB benchmarks/controllers/execute.py libero_10 0 0 --variant env --overlay "$NEW_OVERLAY" --weights "$SIGLIP_DIR"
```

The host settles for 15 native no-ops before counting steps. The caps are 220 for Spatial, 280 for Object, 300 for Goal and 520 for Long. A fresh simulator run depends on the installed physics engine, assets, renderer and model environment. The compact records and offline checks are sufficient to audit the reported numbers. They do not guarantee bitwise reproduction of fresh motion.

