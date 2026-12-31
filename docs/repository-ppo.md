# PPO for localized repository edits

The [follow-up sampling pilot](signal.md) and [retrospective regression checks](edge-checks.md) are separate studies. The protocol below describes the original four adapters.

## Question and design

Does updating the coder on real repository edits change the chance of passing a regression test on other issues? This pilot compares four feedback sources with a frozen Qwen2.5-Coder-1.5B-Instruct baseline. Only the coder receives gradient updates. This is separate from [reviewer PPO and the synthetic operator task](extension.md).

The 17 SWE-bench Lite development issues all appeared in [the earlier study](repair-study.md). Starting from sorted issue IDs, Python Random(19) samples five without replacement for evaluation and shuffles the remaining 12 into four fixed batches of three. The evaluation issues are Marshmallow 1359, pvlib 1154 and 1854, pydicom 1256 and Astroid 1866. They never supply gradients, training rewards or checkpoint selection. Their earlier results were known during study design. This is a development comparison, with no benchmark test split or independent final test set.

Each issue has one manually marked replacement window in its base snapshot. The coder receives the issue description (abbreviated when long), file name and surrounding source. It generates up to 128 tokens of Python sampled from its full distribution. The decoder removes an optional code fence, adjusts indentation, and rejects unchanged, malformed or syntactically invalid edits. The selected window limits the possible fixes. All conditions share the same windows. Include every attempt in reported rates. The previous 7B numbered-line study used different prompts, windows and model size, so its rates are not a baseline for this run.

## What learns

```mermaid
flowchart TD
    source["12 training issues and marked source"] --> coder["Qwen Coder 1.5B with trainable LoRA"]
    coder --> samples["3 sampled replacements per issue"]
    samples --> gate{"Changed and parseable?"}
    gate -->|No| penalty["Reward −1"]
    gate -->|Yes| tests["Isolated regression tests"]
    gate -->|Yes| pairs["Pair valid diffs within issue"]
    pairs --> human["Frozen reviewer + HelpSteer3 reward model"]
    pairs --> ai["Frozen Qwen 7B judge"]
    tests --> signal["Use one reward source or average all three"]
    human --> signal
    ai --> signal
    penalty --> ppo["Batch-centered advantage and clipped PPO"]
    signal --> ppo
    ref["Frozen coder reference"] -->|KL penalty| ppo
    ppo -->|Update query and value adapters| coder
    coder -->|After step 12| checkpoint["Freeze final adapter"]
    checkpoint --> eval["5 separate issues, coder alone and four roles"]
    eval --> results["Isolated regression outcomes, no updates"]
```

## Training and feedback

Each condition starts from identical rank-8 LoRA initialization on query and value projections with alpha 16, no dropout and a frozen backbone. For each batch the current policy samples three responses per issue, using seeds 700 through 703. The three updates on those nine responses use the same pre-update action probabilities, recomputed by teacher forcing before any optimizer step. A new batch comes from the updated policy. The final adapter is saved after 12 AdamW steps at learning rate 0.00003 with gradient norm capped at 1. A single run per condition measures neither training-seed variability nor convergence.

All conditions assign −1 to invalid edits. For valid edits the following signals are computed independently.

* **Tests.** Award +1 if all reproduced target failures pass and all previously passing tests in the selected files still pass. Award −0.5 for a lost test or collection error and 0 for an ordinary failure without lost tests. Use the [validated base and reference controls](repair-study.md) and the same isolated CPU runner. Cache identical issue–diff pairs. Abort on infrastructure exclusions.
* **Human preference proxy.** Compare each valid edit with the other nonidentical valid edits sampled for its issue. For each pair, evaluate both answer orders using the frozen 1.5B reviewer. Normalize the difference between final hidden states and multiply by the mean of the five HelpSteer3 human-trained logistic reward vectors. These are indirect human preferences on Python answers. No human rated these generated patches.
* **AI feedback.** A frozen Qwen2.5-7B-Instruct judge scores the same pairs using half the difference between the two A-minus-B logit margins. This judge shares a model family with the coder.
* **Combined.** Average the three rewards with equal weights.

For both preference signals, use tanh(margin / 2) for the first edit, its negative for the second and average per edit. Give zero if there is no valid alternative. Duplicates receive separate votes against other alternatives. The judges see only issue text and the two diffs. Neither preference-only condition uses test outcomes for its gradient, although the common format penalty and validity gate still apply.

For each completion, subtract the batch mean reward to obtain a terminal advantage shared by its generated tokens. There is no learned critic. Optimize the negative clipped PPO surrogate with ratio bounds 0.8 and 1.2 plus 0.05 times the exact categorical KL divergence from the frozen model at the sampled prefixes. Average across response tokens including sampled EOS, then across responses. Prompt and padding tokens do not contribute. Track pre-update values for each optimizer step. Batches contain different issues, so changes in reward over batches can reflect difficulty. Reward scales and preferences differ across conditions.

## Evaluation

Sample three responses per reserved issue using seed 901, with and without the four-role context. The frozen coordinator and investigator generate one shared plan and investigation per issue. In team mode a frozen reviewer also records a verdict after generation with no revision. Only the coder changes across policies. Token allowances for the two workflows differ. Score all evaluation edits after freezing the outputs for every policy. Count passing attempts out of 15 per workflow and issues with one or more passes out of five. The latter is observed coverage with three samples, not an estimate of performance on unseen repositories. Test outcomes cover only the targeted files, not full functional correctness.

## Interrupted preparation run

The first launch stopped on repeated JUnit IDs in the first training batch, before any gradient update or evaluation scoring. Its unscored baseline was discarded. The evaluator now treats repeated IDs as errors, excludes controls with errors and prevents passes on any error. I also widened the pvlib 1854 window from 223–224 to 223–228 to include a complete multiline string. The completed run restarted from scratch.

## Reproduce and audit

Use Python 3.14 with Modal 1.7.0, NumPy, safetensors and Matplotlib locally. PyTorch is needed locally for the objective unit test. The GPU image and model revisions are pinned in [modal_coder.py](../training/modal_coder.py) and [modal_features.py](../training/modal_features.py). The runner expects the ignored development tasks, archives, hashes and valid controls with raw base and reference records under `runs/repair01` and the five reward vectors from [the expanded reviewer experiment](extension.md) under `runs/expanded01/logistic.npz`. The data and weights are not distributed with Git. If reconstructing those files, use the same development cohort and model revisions. A new model run may differ.

From the repository root, the first command checks local inputs. The second starts paid Modal CPU and A100 work. The third checks raw controls, prompt matching, split membership, hashes, adapters, votes, recomputed rewards and optimizer diagnostics and exports aggregate files. The fourth renders figures offline. Use new paths for independent repeats.

```sh
python3 -B -m training.run_repair runs/repo-replication --prepare-only
python3 -B -m training.run_repair runs/repo-replication
python3 -B -m training.repair_report runs/repo-replication runs/repo-replication-aggregates
python3 -B -m training.repair_plots runs/repo-replication-aggregates
PYTHONPATH=src python3 -B -m unittest discover -s tests
```

The run folder contains the manifest, frozen notes, candidate text, per-token IDs, comparison margins, selected-file test records, optimizer diagnostics and final LoRA tensors. Keep these private. Reusing the same command after an interruption reuses saved conditions and test records when the manifest matches. An unfinished condition restarts at initialization. The code rejects a stale in-memory policy if Modal replaces its container. This PPO runner never executes generated Python on the host. Each new valid diff goes to a fresh network-isolated CPU container running pytest as an unprivileged user.

## Reading the outputs

* `summary.json` contains the cohort, model revisions and aggregate results. Valid counts include repeated nonempty diffs that parse. Distinct counts collapse byte-identical diffs only within an issue.
* `training.csv` contains one row for each optimizer step. Batch reward and pair counts repeat across the three updates, so count them only once per batch. Gradient norm is recorded before clipping. A small batch-mean policy loss near zero at the first step is expected from centered advantages.
* `validation.csv` contains counts per workflow, policy and issue. The same issue across policies is paired. Three draws for one issue are not three independent problems.

### Diagnostic checks

I verify each adapter against its saved hash and check all 28 layers for the expected 112 LoRA tensors. For each projection I compute the squared Frobenius norm of the effective weight update via the two small Gram matrices. With scale 16/8 the squared norm is 4 times the trace of (BᵀB)(AAᵀ). The square root of the sum across projections is `adapter_delta_norm`. This confirms that weights changed. The size alone does not measure code quality.

I added a descriptive reward diagnostic after observing sparse valid comparisons. For every training batch I sum squared deviations from its mean reward. Separately I take the valid edits only, center them at their own batch mean and sum their squared deviations. The ratio of the two totals (valid-only over all, pooled over batches) is `within_valid_share`. The remaining fraction measures the split between invalid and valid responses because every invalid reward is constant. This decomposes variation in advantages, not gradients or causal effects. Pairwise votes can cancel in a batch average even when they change the advantage for each response.
