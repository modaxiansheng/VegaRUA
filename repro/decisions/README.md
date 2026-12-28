# Evaluate a new model on the first-cell questions

This runner is for one forced choice, with no robot motion. It uses the same archived candidate reports, images and answer grammar as the five-model comparison. The small example is included. The larger input archive covers every question in which the first ambiguous report came from the first Python cell. It omits prior program conversations.

## Start offline

Use Linux, Python 3.12 and the NumPy and Pillow versions in [requirements.txt](../interface/requirements.txt). Run these commands in this directory. Use a new output directory for each model and template.

~~~sh
python3 -IB inputs.py --pixels
python3 -IB test_adapter.py
python3 -IB run.py --first --out demo
python3 -IB score.py --run demo > demo-score.json
python3 -IB run.py --first --out demo
~~~

The example uses four questions, one switchable and one non-switchable question from each source. Within each group it takes the lexicographically first eligible ID. It includes 18 variants, 20 unique image assets and 90 scripted responses. The fixture always selects index zero. Promoting candidate two changes its physical selection under both text and show. The expected effects are 1 and 1, with a gap of 0. The last command skips all 90 saved records. The fixture exercises the software only.

## Connect a model

The full archive has a top-level directory named bank. Point --data at the folder containing inventory.json, prompts.jsonl.gz and pictures. For a first integration test leave out --data to use the four examples. For the full comparison there are 9,240 model calls per model. No training is used.

The following example is for a locally served chat model that accepts image data URLs, sampling seeds, top_k and chat_template_kwargs. Substitute its actual model and revision identifiers. Record any template choice, quantization, resize policy, context limit, software version and inference flags alongside the result. For a model without a thinking switch use an appropriate template setting, such as an empty JSON object. The model server is external to this code.

~~~sh
python3 -IB inputs.py /path/to/bank --pixels
python3 -IB run.py --data /path/to/bank --out new-run \
  --url http://127.0.0.1:8000/v1 --model model-name \
  --revision checkpoint-and-template-id --template '{"enable_thinking":false}'
python3 -IB score.py --run new-run > new-score.json
~~~

For a model loaded in Python, import inputs and run from this directory. Implement respond(payload) so it passes the conversation and generation settings to the model and returns the raw response text and stop reason. The example below uses a fixed response to show the callable interface.

~~~python
from inputs import Bank
from run import evaluate

def respond(payload):
    assert len(payload["messages"]) == 3
    return "pose.grounding['candidates'][0]", "stop"

evaluate(Bank("example"), "local-test", "fixed-first", {}, respond, revision="demo")
~~~

Calling the same script again resumes by completed key. A process lock, the input digest, model identifier, revision, sampling settings and template prevent accidental mixtures. Every received answer is recorded, including wrong formats and out-of-range choices. A transport failure stops the process. The run file records only completed replies. A service failure after dispatch can leave an unconfirmed request. The runner makes no automatic retry. Investigate partial writes or unconfirmed requests before resuming.

## Inputs and scoring

- Inputs are separated from labels. The model request contains the initial task card with head and wrist views, a short query cell, the tool reply and question, and decoding parameters. Task keys, condition names, object IDs, goal labels and reference answers are never inserted by the runner. Code in the prompt is treated as text.
- A marked number starts at one. The answer is a zero-based index into the displayed list. The scorer reverses indices zero and one in switched conditions and then looks up the physical object. A number outside the list and a reply that fails the grammar score zero. The original grammar is in format_answer.py. There is no manual correction.
- Ordinary text, ordinary show and the unmarked camera control apply to every item. The two switched conditions and text warning apply to 248 eligible items. The unmarked control fits a whole unmarked frame to the sizes of the two added images. controls.json holds reference PNG and decoded RGB digests from the archived adapter. The runner checks the pixels because PNG compression can depend on software versions.
- A sample uses the low 31 bits of the first eight hex digits of the SHA-256 of the UTF-8 string formed by joining many-1226, item ID and zero-based sample number with vertical bars. A given item and repetition use the same seed in every condition. Temperature is 0.6, top-p 0.95, top-k 20, maximum generated tokens 64. Model templates and batch scheduling can change actual answers.
- score.py reads labels only after collecting the run. Its output separates PRO and LIBERO, includes denominators, test estimates on a proportion scale and invalid answer counts. The small example omits inferential tests. For a new model, tests are unadjusted. A new multi-model study should specify its own family before inspecting answers.
- The [historical audit](../history/README.md) defines eligibility and clustering. Use the current runner's reference.json to compare on these exact prompts. Do not compare a new score on 368 items against a published aggregate on 430 as if the inputs were the same.

## Verify the reference

~~~sh
python3 -IB score.py --reference > check.json
cmp check.json reference.json
~~~

The first-cell rule preserves 278 PRO and 90 LIBERO questions. The 1,848 variants share 1,943 unique original PNGs. Five samples per variant give 9,240 recorded replies per model, including any invalid replies. The references reuse 46,200 parsed samples, leaving the main 54,525-sample study unchanged. For the subset the two primary PRO item counts are 188 for recommendation response and 238 for accuracy. The LIBERO supplement contributes 59 and 69. Each headline outcome has its own five-model Holm adjustment within source.

Before selecting items we regenerated the original logical message sequence from the input archive and verified the archived SHA-256. Each delivered input contains the original first user turn and the condition-specific assistant and user turns. The runner reconstructs their canonical JSON in archived order and checks it against the inventory. Separately, the original parser was checked against all 54,525 stored replies. This distribution omits raw replies, later conversation histories and model weights. The subset is a portability check on known results. It does not provide an independent replication.

## Selection check

Run `python3 -IB strata.py` to reproduce strata.json directly from the scored responses. It restores the physical second object in all four conditions and partitions the eligible items by first versus later cell. On PRO, the 188 eligible first-cell questions yield a larger response contrast than the other 40 for all five models. Gemma's two estimates are 514/940 and 34/200. The complete 228-item comparison is 548/1140. The split was inspected after scoring and does not identify any effect of history length.

## Access to the larger bank

The small distribution contains the four worked examples. The full archive with 368 questions is held separately by the project. Ask the maintainers via a project issue about access and intended use. Redistribution terms have not been set for the full archive. No private credentials or raw trajectories are needed for the statistical checks. The expected SHA-256 digest of the canonical logical inputs is `ec03de3e2c5263199af779d360a3d51abd06cbf7fae26a528d033dce605ec6aa`.
