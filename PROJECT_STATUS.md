# Project status

## Expanding execution-reward PPO

Three independent seeds are running with eight samples per training issue. I verified [12 additional training issues](docs/expanded-training.md) and [ten fresh evaluation issues](docs/fresh.md) outside Lite. The [training protocol](docs/multiseed.md) uses 24 training issues in total. Repeated methods and exception handlers now block rewards, and Marshmallow 1343 requires the additional field-binding check. The [retrospective replay](reports/gate-replay.json) confirms that the new rule would have rejected 11 of the earlier frozen attempts, including both passing examples. Training and fresh evaluation are in progress. One seed 19 training pass on pydicom 1413 failed a [supplemental check](reports/multivalue.json) for multi-valued strings that the base and reference both passed. This retrospective finding did not change the reward.

The [human calibration analysis](docs/calibration.md) matched all 109 blinded pairs across 11 issues. There are zero submitted ratings. Human review is deferred. No calibrated rewards enter this run.

## Training signal follow-up · 31 December 2026

I checked all 11 original Markdown files, verified the three checksum manifests, replayed both repository reports and checked 30 cached reviewer policies. All 44 original unit tests passed. The original repository PPO run had 72 format rejections, including 46 responses that reached the 128-token cap.

The [frozen coder follow-up](docs/signal.md) completed 96 attempts on the 12 training issues. The five reserved issues were excluded. Of 68 valid attempts, 53 were distinct and two passed targeted tests. Seven of 109 distinct pairs had different pass outcomes, concentrated on two issues. A post-hoc syntax tree check flagged repeated code in both passing patches. These are real model results with no new PPO updates. The first worker failed during startup. Private `runs/signal02` contains the completed run and blinded review packet.

The [supplemental checks](docs/edge-checks.md) ran in seven isolated Modal CPU jobs. The single distinct training pass and both distinct evaluation passes failed the new tests. Both reference fixes passed. These are retrospective diagnostics. The [human review form](docs/patch-review.md) passed simulated checks. No direct human preferences have been collected.

The [frozen judge audit](reports/signal-judges.json) covered 109 pairs in both orders. Balanced AI and human-proxy scores favored the passing option on 7/7 and 6/7 mixed pairs respectively. The raw AI choice was consistent across orders on 58/109 pairs overall and 4/7 mixed pairs. Calibrate position sensitivity before using these judgments for larger updates. Private reward weights stayed local. All 59 tests passed in the full environment. The three new guides cover [sampling](docs/signal.md), [regression checks](docs/edge-checks.md) and [human review](docs/patch-review.md).

## Repository coder PPO completed on 28 December 2026

I trained four Qwen2.5-Coder-1.5B-Instruct LoRA adapters on real, manually localized repository edits using clipped PPO on a Modal A100. The rewards were targeted tests, a HelpSteer3 human-preference proxy, a frozen AI judge and their equal-weight average. The coder alone received updates. All four trained policies and the frozen baseline passed 1/15 attempts on 1/5 reserved issues in each workflow. All passes were on pvlib 1154. None of the adapters added a passing diff. The 12 training and five evaluation issues were disjoint within this pilot but previously seen in the development study. The benchmark test split is untouched.

Across 144 training attempts, only 57 valid edits and 21 pair comparisons were available. No pair compared a passing solution with a failing one. I verified 48 optimizer steps, four distinct adapters, the 17 controls and 31 distinct training and evaluation test records. All 44 local tests passed using the Python environment with Modal and PyTorch. Both Modal launches have stopped. The first launch ended before training on duplicate JUnit IDs. Its outputs are separate. The completed private run is under ignored `runs/repo-ppo02`.

[Results and four figures](reports/repository-ppo/README.md) · [Protocol and reproduction](docs/repository-ppo.md) · [Optimizer data](reports/repository-ppo/training.csv) · [Validation](reports/repository-ppo/validation.csv)

The December 31 follow-up above investigated format validity, pass–fail contrasts and additional regression checks. Fresh multi-seed evaluation remains open.

## Repository study completed on 28 December 2026

Real Qwen2.5-Coder-7B-Instruct generations and targeted Modal CPU regression checks covered all 17 selected SWE-bench Lite development issues. Both workflows produced 20 nonempty valid edits from 51 attempts. The single request passed 3/51 attempts on 2/17 issues (pvlib 1154 and pydicom 1694). Four roles passed 1/51 on 1/17 (pvlib 1072). All four passing attempts passed their full selected test files. These are development results with manual localization and unequal input usage. They do not establish superiority or official SWE-bench performance.

I verified all 34 final controls, 40 nonempty candidate records and 62 invalid attempts, and replayed the 59 blinded patch comparisons from cached A100 features. Only three issues had passing and failing choices. Supervised and reward-model selection each averaged 40.0%, uniform random and combined PPO 33.3%, AI PPO 26.7%, human PPO 13.3% and frozen 0%. The sample is too small for conclusions. See [results](reports/repair01/summary.json), [repairs](reports/repair01/repairs.png), [selection](reports/repair01/selection.png) and [protocol and limitations](docs/repair-study.md). All 35 local unit tests passed.

The planned literal SEARCH/REPLACE rerun remains separate from the localized PPO pilot. The current numbered-line format accounted for 48 syntax rejections. Keep the frozen original run under ignored `runs/repair01` and the benchmark test split untouched. The follow-up batch has not run.

## Research goal

I’m studying how a team of coding agents can fix software issues and improve using human and AI feedback. The team has four roles: coordinator, investigator, coding agent, and reviewer. I compare it with a single-agent workflow on the same SWE-bench Lite issues.

## Compute and training

I use Modal for GPU jobs and have Hugging Face Jobs as a backup. Both accounts passed read-only access checks. I no longer have DGX access. I keep model features, weights, individual decisions and run manifests under ignored `runs/`. I have no human reviewers for the team’s own patches yet. HelpSteer3 provides human ratings for the reviewer study and the learned reward used in the repository pilot.

## Reviewer expansion and synthetic coder PPO

I expanded training to 733 Python answer pairs. On 164 validation prompts, supervised learning reached 75.6% agreement, combined PPO 74.4%, human PPO 73.5% and AI PPO 71.2%. The difference between supervised and combined PPO is inconclusive. SmolLM always selected the first position on 155 shared pairs. I won't use it for training labels without calibration.

I trained a separate pairwise reward model. It reached 76.0% agreement and favored the passing patch on the one Marshmallow comparison I checked. I also trained coder LoRA adapters with PPO on synthetic Python operators using test rewards. The initial task saturated. On the harder task the coder alone improved from 21/24 to 23/24. With four roles it stayed at 21/24. The later repository pilot used that reward model as a proxy for human feedback and found no additional passing patches.

The methods and limitations are in [the follow-up protocol](docs/extension.md). The [research record](reports/README.md) links to the machine-readable data and figures. Local caches live under `runs/expanded01`, `runs/coder01` and `runs/coder02`.

## First PPO experiment

I trained a small decision layer on top of a frozen Qwen2.5-Coder-1.5B-Instruct reviewer. The task was to choose the better of two Python answers. I used existing HelpSteer3 human preferences and a frozen Qwen2.5-7B-Instruct AI judge. Modal ran both models on one A100, and I trained the decision layers locally with clipped PPO using their cached outputs. This first pilot trained only the decision layer.

- I sampled 512 training prompts and 165 validation prompts. The length filter removed 23 training pairs and one validation pair. Three AI ties were excluded from all training conditions. I used 486 training pairs and 164 validation pairs, with five seeds per feedback source.
- Validation agreement with human preferences was 54.6% for the frozen reviewer, 73.2% with human feedback, 71.5% with AI feedback and 73.9% with both. The combined result was 0.7 percentage points higher than human alone, with a paired 95% interval of −3.9 to +5.5 points. The comparison is inconclusive.
- After averaging over both answer orders the AI judge agreed with human preferences on 78.0% of validation pairs. Only 57.3% had a strict, consistent preference in both orders. I need to investigate this sensitivity before relying on AI patch labels.
- I reproduced the weights and predictions of all 15 runs from cached features. See `reports/reviewer-ppo-metrics.json`, `reports/reviewer-ppo-validation.png`, `reports/reviewer-ppo-training.png` and the PPO reviewer section of `docs/experiments.md`. The local run is `runs/reviewer-pilot-01/`. These results measure answer selection. The later transfer check is separate.

## Early local repository repair results

- With structured edits and manually selected files, the four-agent workflow passed **1 out of 2** Marshmallow issues locally. It passed all 25 tests in the test file for issue 1343. The single-agent workflow passed **0 out of 2**. On issue 1359, its patch applied but failed a regression test, while the four-agent response was invalid JSON. These runs used the same Nemotron model but did not have equal token budgets. They are a small development experiment. The traces are in `experiments/marshmallow_1343/results/json-v1-*` and `experiments/marshmallow_1359/results/json-v1-*`. The plots are `reports/structured-edits-two-issue-summary.png`, `reports/structured-edits-1343-comparison.png`, and `reports/structured-edits-1343-role-breakdown.png`.
- I prepared a third issue, `sqlfluff__sqlfluff-1517`, from a different repository. An evaluation-only no-op patch resulted in 56 passing tests and three failures. The dataset's reference patch passed all 59 tests in `test/dialects/ansi_test.py`. This checks the local evaluation setup. The result is in `experiments/sqlfluff_1517/setup-validation.json`.
- I ran a second comparison on all three issues using the same source-retrieval settings, model, patch format, and 16,000-token completion allowance. The single-agent runs completed with no passing patches. All three four-agent runs stopped during the coding call because the free provider's daily quota was exhausted, so there is no four-agent success rate for this comparison. The attempts are in `experiments/*/results/discovery-v1-*`, and the plot is `reports/discovery-three-issue-summary.png`. The limit covers completion tokens; input tokens are recorded separately.
- A separate comparison using manually selected files and the same completion allowance is in `experiments/*/results/json-budget-*`. One single-agent patch was originally recorded as `test_error` after it introduced invalid Python. A separate re-evaluation with the compile check identified it as `candidate_syntax_error`. Both records are kept together.
- I recorded one AI-labelled preference in `experiments/marshmallow_1343/preferences/ai-review-01.json`. Codex compared the patches and local test output and preferred the four-agent patch for issue 1343. This is one development example; it has no human label or independent blind review.

## Earlier pilot results

- The original single-request pilot used `recursive/flint-v1.0:free` on `marshmallow-code__marshmallow-1343`, with `src/marshmallow/schema.py` selected manually. The applied patch passed 25 tests in the local test file. The prompt, result, applied patch, and usage are in `experiments/marshmallow_1343/results/free-flint-05/`. The plot is `reports/baseline-pilot.png`; its 52.2 seconds covers the model request only.
- With `nvidia/nemotron-3.5-lightning:free`, the first single-agent and four-agent runs on issue 1343 both produced invalid patches. The single-agent run used 11,276 tokens and took 19.3 seconds. The four-agent run used 58,814 tokens and took 160.9 seconds. The traces are in `experiments/marshmallow_1343/results/nemotron-single-01/` and `nemotron-multi-01/`; the plots are `reports/nemotron-comparison.png` and `reports/nemotron-role-breakdown.png`.
- I tried one repair attempt for each workflow on issue 1343. Both initial and repaired patches were invalid. The single-agent run used 31,531 tokens in 105.6 seconds; the four-agent run used 65,391 tokens in 154.3 seconds. The traces are in `experiments/marshmallow_1343/results/nemotron-single-repair-01/` and `nemotron-multi-repair-01/`. The plots are `reports/nemotron-repair-comparison.png` and `reports/nemotron-repair-role-breakdown.png`.
- For `marshmallow-code__marshmallow-1359`, an evaluation-only no-op patch produced 76 passes and one failure. The dataset's reference patch passed all 77 tests in `tests/test_fields.py`. The setup check is in `experiments/marshmallow_1359/setup-validation.json`.
- The first Nemotron runs on issue 1359 both produced invalid patches. The single-agent run took 17.4 seconds and 15,669 tokens; the four-agent run took 74.7 seconds and 69,305 tokens. The traces are in `experiments/marshmallow_1359/results/`. Together with the first issue, these runs are shown in `reports/two-issue-summary.png`.
- `runs/offline-smoke-01` checks the four-agent pipeline using fixed responses and the earlier saved patch. The local evaluation passed. This is a simulated wiring check.

The early pilots used local development tests. The later repository studies used isolated Modal CPU checks. The current setup differs from the official SWE-bench evaluation, and the samples are too small for a general performance comparison.

## Current implementation

- `training/repair_policy.py`, `training/repair_gpu.py` and `training/run_repair.py` implement the repository PPO experiment. `training/repair_report.py` audits private records and exports aggregates. `training/repair_plots.py` renders the four figures offline.
- `bench/` handles the 17-issue development study, including source snapshots, edit validation, isolated regression tests, blinded selection and reporting.
- `training/reviewer_ppo.py` trains the reviewer decision layers, `training/compare.py` fits the preference reward model, and `training/modal_coder.py` trains the synthetic operator policies.

### Original local workflow

- `src/swe_pilot/controller.py` runs the original single-request pilot and calls OpenRouter.
- `src/swe_pilot/workflow.py` runs the single-agent and four-agent workflows. It saves prompts, responses, patches, test results, timestamps, runtime, and token usage. With `--repair-once`, the coder can try one repair using evaluation feedback. The reviewer reads the final feedback and records a review.
- `--patch-format edits-json` asks for exact text replacements. `src/swe_pilot/edits.py` checks that each original span occurs once in a supplied source file, then builds the diff.
- `--discover` selects a bounded set of Python source files using the issue text and traceback filenames. Both workflows receive the same selected files. The investigator does not yet have an interactive search tool.
- `--completion-budget` divides a completion-token allowance across the possible model calls and checks the usage returned by the provider. Input tokens are recorded but are not capped. Each new run also records a hash of the pipeline code.
- `src/swe_pilot/plot_results.py` plots individual runs. `plot_summary.py` summarizes matched runs and shows excluded provider or setup failures. `import_legacy.py` prepares the original pilot result for plotting.
- `src/swe_pilot/preferences.py` records a human or AI evaluator's choice between two patches with matching task context.
- `src/swe_pilot/helpsteer.py` converts HelpSteer3 Python preferences into chosen and rejected responses, removes ties, and can exclude training prompts that appear in validation. The prepared data is in `.local/helpsteer3/`. The validation split has 173 Python preference pairs after removing four ties. The training split has 3,165 after removing 42 ties. I found 103 distinct exact prompts shared between the filtered splits, including 96 validation rows with an identical prompt and response pair in training. Excluding all matching prompts removed 204 training rows, leaving 2,961 pairs with no exact prompt overlap. Near duplicates have not been checked. Use `python-train-heldout.jsonl` for training and `python-validation-labelled.jsonl` for validation. The data contains coding conversations; the blinded selection study had only three eligible issues, leaving transfer uncertain. Dataset: https://huggingface.co/datasets/nvidia/HelpSteer3
- The evaluator defaults to the first Marshmallow issue's test file and accepts `--test-target` for other local Python tasks. Candidate patches must change files under `src/`. Tests run on the host in a temporary copy. The checkout, task environments, datasets, and working runs are under ignored `.local/` and `runs/` directories.

Commands and setup details are in `docs/experiments.md` and `docs/local-pipeline.md`.

## Next steps

1. Test prompts that discourage repeating surrounding code. Seek pass–fail comparisons on more independent training issues before scaling PPO.
2. Include the new binding and zero-input checks in future evaluation controls and investigate the repeated code flagged in this pilot. Keep human patch reviews separate from model predictions, dataset preferences and test outcomes.
3. Collect direct human ratings of repository patches and check judge reliability with a separately calibrated model.
4. Repeat matched PPO experiments with multiple seeds and fresh evaluation issues. Record token usage and compute cost. Keep the benchmark test split untouched during development.

## Project practices

Keep this file and the experiment guide up to date as the work changes. Keep `.env`, API keys, local environments, and private run data out of Git. My professor can see the remote, so get my approval before pushing. See the [public record](reports/README.md). Raw trace paths refer to my local checkout.
