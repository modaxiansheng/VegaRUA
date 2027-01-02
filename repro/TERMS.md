# Origins and terms of the materials

VegaRUA studies tool use in simulation. The release separates the software, scored records and example inputs so that their origins can be checked.

## Software

The candidate interface is a research modification of PyRUA-Lean. Its Apache License 2.0, upstream attributions, distribution scope and description of changes are in [LICENSE](interface/LICENSE) and [NOTICE](interface/NOTICE). The upstream project name in import paths is necessary for replay. The software and documentation terms in that notice apply to the implementation, tests and accompanying scripts. Preserve the license, notices and descriptions of changes. The MIT license accompanying the underlying LIBERO distribution is included in [LIBERO-LICENSE](interface/LIBERO-LICENSE). That file does not replace any separate asset terms.

The [paired comparison](lean/README.md) includes VegaRUA controller hooks, adapters and offline analysis scripts under the software terms above. The linked upstream controller, simulator distributions, checkpoints and services retain their own terms. The new pair and summary tables follow the study record terms below.

## Material produced for this study

* Episode and choice tables, event summaries and reference scores are derived from the authors' simulated experiments. The reset bank contains generated states for existing LIBERO tasks and identifiers for checking compatible distributions. It contains no third-party task definition files.
* The small decision example consists of rendered simulated observations and the question turns, with a separate index-to-object mapping for scoring. The separately stored first-cell bank uses the same format. Instructions come from the named tasks. The input includes a tool guide and a short query cell. Only the first ambiguity in the first cell is included. The images show simulated scenes using the original task assets. There are no human demonstrations or live camera recordings in these examples.
* No new blanket data license is assigned here to the experiment records, prompts, generated states or images. The software license alone does not give permission to redistribute those materials. Contact the authors for reuse not covered by existing permissions. Where results are used, cite the paper, identify the version and source, and distinguish the 368-item slice from the 430-item analysis.

## Separate dependencies

The [LIBERO](https://github.com/RLinf/LIBERO) and [LIBERO-PRO](https://github.com/RLinf/LIBERO-PRO) distributions, robot and object assets, model weights, perception checkpoints and external inference services have their own terms. Obtain them separately as needed. This package contains no weights, raw program histories, private launch logs, third-party simulator installation or live robot controller. The checks support offline research. A scripted choice or simulator score does not establish safety of physical execution.

The [transfer directory](external/transfer) includes three unmodified Apache-2.0 modules from PyRUA-Lean for camera geometry, joint kinematics and movement primitives under hosts. The original notices remain in those files. The license and attribution notice in [interface](interface/NOTICE) apply. Study-specific report generators, geometric detectors, control policies and offline checks appear alongside them. The archive omits simulator packages, proprietary services, model weights and third-party object meshes. A fresh run needs access to each simulator and its assets under the relevant provider's terms. The external evidence tables carry identifiers, counts, controller measurements and decoded decisions. They contain no photographs from a real workspace.

## Five-benchmark addition

The [runtime subset](benchmarks/runtime/) retains the PyRUA-Lean [Apache license](benchmarks/runtime/LICENSE) and [attribution and change notice](benchmarks/runtime/NOTICE). The complete source manifest for the earlier RoboTwin route is provided for version identification. The distribution-state host, ranker integration, rule policies and synthetic checks are research components. The release includes no task meshes or model weights. Separate simulator access is needed for fresh rollouts. The [SigLIP 2 file manifest](benchmarks/controllers/policy/CHECKED.json) lists hashes only. The fixed environment arrays and fingerprints in [scale](scale/README.md) document evaluation inputs. The records and images remain subject to the usage terms above.
