# Origins and terms of the materials

VegaRUA studies tool use in simulation. The release separates the software, scored records and example inputs so that their origins can be checked.

## Software

The candidate interface is a research modification of PyRUA-Lean. Its Apache License 2.0, upstream attributions, distribution scope and description of changes are in [LICENSE](interface/LICENSE) and [NOTICE](interface/NOTICE). The upstream project name in import paths is necessary for replay. The software and documentation terms in that notice apply to the implementation, tests and accompanying scripts. Preserve the license, notices and descriptions of changes. The MIT license accompanying the underlying LIBERO distribution is included in [LIBERO-LICENSE](interface/LIBERO-LICENSE). That file does not replace any separate asset terms.

## Material produced for this study

* Episode and choice tables, event summaries and reference scores are derived from the authors' simulated experiments. The reset bank contains generated states for existing LIBERO tasks and identifiers for checking compatible distributions. It contains no third-party task definition files.
* The small decision example consists of rendered simulated observations and the question turns, with a separate index-to-object mapping for scoring. The separately stored first-cell bank uses the same format. Instructions come from the named tasks. The input includes a tool guide and a short query cell. Only the first ambiguity in the first cell is included. The images show simulated scenes using the original task assets. There are no human demonstrations or live camera recordings in these examples.
* No new blanket data license is assigned here to the experiment records, prompts, generated states or images. The software license alone does not give permission to redistribute those materials. Contact the authors for reuse not covered by existing permissions. Where results are used, cite the paper, identify the version and source, and distinguish the 368-item slice from the 430-item analysis.

## Separate dependencies

The [LIBERO](https://github.com/RLinf/LIBERO) and [LIBERO-PRO](https://github.com/RLinf/LIBERO-PRO) distributions, robot and object assets, model weights, perception checkpoints and external inference services have their own terms. Obtain them separately as needed. This package contains no weights, raw program histories, private launch logs, third-party simulator installation or live robot controller. The checks support offline research. A scripted choice or simulator score does not establish safety of physical execution.
