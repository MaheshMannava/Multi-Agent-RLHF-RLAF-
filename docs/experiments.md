# Experiment guide

For the [multi-seed execution-reward study](multiseed.md), start with the [new development controls](fresh.md) and [additional training set](expanded-training.md).

Start with [repository coder PPO](repository-ppo.md) for training, [the 17-issue study](repair-study.md) for patch generation and [blinded ranking](bench-ranking.md) for selection. The commands below describe the earlier local workflow and the reviewer pilot.

The [supplemental tests](edge-checks.md) check three historical passes against additional cases. The [human review workflow](patch-review.md) records direct judgments separately from test results and proxy rewards. The [calibration procedure](calibration.md) evaluates confidence on issues held out from fitting once actual ratings arrive.

For the next-stage [training signal experiment](signal.md), use the frozen coder sampler and isolated CPU checks. Its results describe candidate quality on the training split. The original PPO scripts and controls remain unchanged.

## Original local workflow

The experiment compares a single model request with four sequential roles: coordinator, investigator, coder, and reviewer. Both receive the same manually selected or automatically retrieved source files. `--discover` uses the issue text and traceback filenames to rank Python files under `src/`, without reading benchmark reference patches. The reviewer sees the actual evaluator output after the patch is generated. The reviewer records a review but does not revise the patch. Retrieval is deterministic and shared between workflows; the investigator does not control a search tool.

The evaluator defaults to `tests/test_marshalling.py` for `marshmallow-code__marshmallow-1343`. Supply `--test-target` to select a test file or pytest node under `test/` or `tests/` for another task. The patch must modify files under `src/`, so this remains a local Python prototype rather than a general SWE-bench harness. Modified Python files are compiled before tests to identify candidate syntax errors. It uses a local working copy on macOS and is not the official SWE-bench evaluation. Run only trusted code. Tests execute on the host; a temporary directory is not a security sandbox.

## Setup

Install the project dependencies in your environment and set `OPENROUTER_API_KEY` privately. The existing `.local/` directory contains the specific checkout, task JSON, reference test patch, and test environment used on this machine. Those directories and `runs/` are Git-ignored and must be recreated on another machine. Do not provide the model with reference patches or tests. The test patch is supplied only to the evaluator after patch generation.

For example, to prepare the second issue's task and source checkout:

```sh
PYTHONPATH=src python -m swe_pilot.export_task \
  --instance marshmallow-code__marshmallow-1359 \
  --output .local/tasks/marshmallow-1359.json \
  --test-patch .local/task-reference-1359/test.patch
git clone https://github.com/marshmallow-code/marshmallow.git .local/marshmallow-1359-checkout
git -C .local/marshmallow-1359-checkout checkout --detach b40a0f4e33823e6d0f341f7e8684e359a99060d1
```

Create a compatible task Python environment separately, then pass `--file src/marshmallow/fields.py` and `--test-target tests/test_fields.py` to the workflow. The reference patch used in setup validation is available from the dataset but must not be included in agent prompts.

The model IDs below are historical. Check current free-model availability before running. Use the same explicit model ID in both runs. Free models can have rate limits and availability changes.

## Run the workflows

From the repository root, after setting the API key in your shell, run each command with a fresh output path:

```sh
PYTHONPATH=src python -m swe_pilot.workflow \
  --task .local/tasks/marshmallow-1343.json --repository .local/marshmallow \
  --file src/marshmallow/schema.py --model nvidia/nemotron-3.5-lightning:free \
  --workflow single --test-patch .local/task-reference/test.patch \
  --python .local/task-venv/bin/python --output runs/single-01

PYTHONPATH=src python -m swe_pilot.workflow \
  --task .local/tasks/marshmallow-1343.json --repository .local/marshmallow \
  --file src/marshmallow/schema.py --model nvidia/nemotron-3.5-lightning:free \
  --workflow multi --test-patch .local/task-reference/test.patch \
  --python .local/task-venv/bin/python --output runs/multi-01

PYTHONPATH=src python -m swe_pilot.plot_results runs/single-01 runs/multi-01 \
  --output reports/comparison.png --role-output reports/role-breakdown.png
```

Each run saves a common task prompt, per-role prompts and responses, candidate patch, evaluator output, and `run.json` with UTC timestamps, duration, usage and status. A failed request is recorded as a failed run; provider requests are not automatically retried. Existing run directories are never overwritten. Keep failed attempts when reporting results.

Use `--patch-format edits-json` to request exact old/new text replacements. The program validates each replacement against the provided files and generates the unified diff. Ambiguous or unmatched edits are rejected and recorded. Use `--discover --discovery-max-files 2 --discovery-max-bytes 110000` instead of `--file` to retrieve a bounded set of source files from the issue text. `run.json` records the files, retrieval scores, and a hash of the pipeline code. Supply the same settings to both workflows.

`--completion-budget 16000` caps the provider's generated-token allowance per run. The limit is split evenly across the maximum number of calls, including a retry if enabled. Provider-reported completion usage is checked after each call. Input tokens are not included in this limit; report input and completion usage separately. This is a completion budget, not an equal total-token budget.

Pass `--repair-once` to either workflow to let the coder make one additional patch when the first patch is invalid, does not apply, or fails tests. The original patch and evaluation remain in `patch.initial.diff` and `evaluation/`, with the second evaluation in `evaluation-retry/`. The reviewer sees the final evaluation. Apply the same repair setting to both workflows when comparing them.

For the previously saved pilot, a local `run.json` was derived from the tracked proposal and evaluation. Its recorded duration is model time alone, unlike the end-to-end duration for new runs. Recreate it with `python -m swe_pilot.import_legacy --source experiments/marshmallow_1343/results/free-flint-05 --output runs/legacy-single` using `PYTHONPATH=src`. Do not compare its duration or outcome directly with a run using a different model.

The chart shows individual runs, not a reliable accuracy estimate. Compare only runs with matching tasks, model and input context; the single and multi workflows necessarily use different numbers of calls and input tokens. A larger task set and repeated runs are needed for a meaningful comparison. End-to-end time includes the model calls and evaluation, and for the multi workflow includes the reviewer call.

For a matched task summary, pass one single and one multi run for every task to `python -m swe_pilot.plot_summary` and specify `--output`. The summary validates the shared prompt, commit, model, pipeline hash, patch format, completion budget, and repair setting. Invalid patches and candidate syntax errors count as unsuccessful attempts. Provider or setup errors are excluded from the evaluated denominator and their count is shown. Input tokens remain uncapped.

## Feedback and PPO

After two distinct patches have been reviewed by a human or AI evaluator, record the actual choice, its source, and the reasoning:

```sh
PYTHONPATH=src python -m swe_pilot.preferences \
  --left runs/single-01 --right runs/multi-01 --winner left \
  --source human --rationale 'Replace with the evaluator’s actual rationale' \
  --output runs/preference-01.json
```

The winner shown above is an example. Inspect both candidates and record the actual choice. The command checks that the task, commit, files, and shared prompt match. For structured edits, it saves the model's JSON responses along with their generated diffs. Preferences are not inferred automatically from test outcomes. I recorded one task-level AI comparison in `experiments/marshmallow_1343/preferences/ai-review-01.json`, where Codex compared the patches and test results. It has no human label or independent blind review. I trained the later [reward model](extension.md) on existing HelpSteer3 preferences. The [repository PPO pilot](repository-ppo.md) uses a frozen reference, a trainable coder adapter and batch-centered rewards without a learned critic. Direct human labels on our repository patches remain future work.

The [HelpSteer3 preference dataset](https://huggingface.co/datasets/nvidia/HelpSteer3) includes human-labelled coding comparisons. Its negative scores favor response 1, positive scores favor response 2, and zero represents a tie. To prepare a downloaded split, run:

```sh
PYTHONPATH=src python -m swe_pilot.helpsteer \
  --input .local/helpsteer3/validation.jsonl.gz \
  --output .local/helpsteer3/python-validation-labelled.jsonl --split validation
PYTHONPATH=src python -m swe_pilot.helpsteer \
  --input .local/helpsteer3/train.jsonl.gz \
  --output .local/helpsteer3/python-train-labelled.jsonl --split train
PYTHONPATH=src python -m swe_pilot.helpsteer \
  --input .local/helpsteer3/python-train-labelled.jsonl \
  --exclude-validation .local/helpsteer3/python-validation-labelled.jsonl \
  --output .local/helpsteer3/python-train-heldout.jsonl --split train
```

The validation split yielded 173 Python preference pairs after removing four ties. The training split yielded 3,165 after removing 42 ties. The filtered splits shared 103 distinct exact prompts, with 96 validation rows sharing an exact prompt and response pair with training. The exclusion command removes all 204 training rows whose prompts appear in validation, leaving 2,961 pairs and no exact prompt overlap. Near duplicates are not checked. Use the held-out training file and keep validation separate. These are coding conversations, and their suitability for ranking SWE-bench patches requires a separate check. The downloaded files are ignored and must be obtained again on another machine.

## Verify

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

## PPO reviewer pilot

I use a one-step decision to isolate the feedback source. Given a Python conversation and two proposed answers, the reviewer chooses A or B. It gets a terminal reward for that choice. The reviewer doesn't generate patches in this experiment.

### Sampling and scoring

- I shuffle the filtered HelpSteer3 splits with seed 714, take one pair per distinct prompt and skip identical answers. I keep up to 512 training prompts and all eligible validation prompts. The local script randomizes answer order and keeps the human labels in a separate manifest. No label, score or split goes into the model prompt.
- On Modal, Qwen2.5-Coder-1.5B-Instruct supplies review features. Qwen2.5-7B-Instruct is the fixed AI judge. Both see each example twice with A and B swapped. I exclude a pair if either ordering exceeds 4,096 tokens for either model. The score for A is half the difference between the two A-minus-B logit margins. A positive score favors the original A. Order consistency requires opposite raw signs. The models are from the same family, so shared biases are possible.
- The frozen reviewer score is the starting policy logit. I add a trainable linear score using the unit-normalized difference between the reviewer's two last-token hidden states. Swapping the answers reverses the score. The language model stays frozen.
- Each rollout samples from the current binary policy. Matching the label earns +1 and missing it earns −1. Combined feedback averages the human and AI rewards, giving zero when they disagree. I drop AI ties from all three training conditions to keep the examples matched. Validation uses human preferences. A tied prediction receives half credit.
- I use clipped PPO with a batch of 32, four updates per batch, clip threshold 0.2, and Adam with learning rate 0.015. The value baseline is a moving average of terminal returns. The loss includes a 0.05 penalty on the exact Bernoulli KL divergence from the frozen reviewer. Each run uses 12 passes and the final decision layer. The same five random seeds are used across conditions.
- I report average validation agreement and the change from the frozen policy. Paired 95% intervals resample validation prompts 5,000 times after averaging over seeds. They describe variation across prompts, not across possible training sets. There is no separate final test set in this pilot.

### Reproduce

Start at the repository root with the two prepared local JSONL files. The expansion expects the pilot at `runs/reviewer-pilot-01`. On a fresh checkout intended for expansion, use that name throughout in place of `runs/reviewer-replication`. The Modal client is pinned in `training/requirements-modal.txt`. Use a separate client environment if needed. The remote image packages are defined in `training/modal_features.py`. The first command starts a billed GPU job and requires a fresh output directory. The remaining commands run locally and reuse the saved features.

```sh
PYTHONPATH=training python3 -B -m modal run training/modal_features.py::main --output runs/reviewer-replication
.venv/bin/python -B -m training.reviewer_ppo runs/reviewer-replication runs/reviewer-replication/ppo
.venv/bin/python -B -m training.check_reviewer runs/reviewer-replication runs/reviewer-replication/ppo
.venv/bin/python -B -m training.plot_reviewer runs/reviewer-replication/ppo/metrics.json runs/reviewer-replication/validation.png
.venv/bin/python -B -m training.plot_training runs/reviewer-replication/ppo/metrics.json runs/reviewer-replication/training.png
```

The ignored run directory holds the manifest, model revisions, cached features, decisions and policy weights. Only aggregate metrics and figures belong in reports. Human preferences come from the dataset. None of these labels are human reviews of our own agents. This pilot uses direct preference rewards. The [reward model and synthetic coder](extension.md) and [repository coder](repository-ppo.md) were trained in subsequent experiments.

## Repository coder PPO

The [repository PPO protocol](repository-ppo.md) covers localized edits, training-only feedback, the split, reproduction and verification. The [completed study](../reports/repository-ppo/README.md) compares test, human-proxy, AI and combined PPO with a frozen coder. Only the coder adapters were trained.
