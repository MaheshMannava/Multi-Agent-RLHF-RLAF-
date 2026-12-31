# Multi-seed PPO with execution rewards

## Research question

Do updates to the coder improve the chance of fixing a new development issue under the same generation and evaluation settings? This study compares a frozen backbone with independently initialized adapters. It isolates the coder. The previous [four-reward study](repository-ppo.md) also included a team workflow. Human ratings, AI votes and learned preference scores do not enter the optimization here.

## Eligibility and separation

I keep the original 12 training issues and exclude the original five evaluation issues. I add 12 training issues and reserve ten separate evaluation issues from full SWE-bench development outside Lite. All use manually marked contiguous replacement windows. The code checks for overlapping issue IDs before the added batches. Projects recur, so this tests different issues in familiar repositories. There is no benchmark test split usage.

The generation worker receives only the issue prompt, marked source, sampling settings and policy state. It never receives reference patches, benchmark test code or evaluator output. The optimized reward uses targeted regression results on the training issues. All final predictions, including the frozen baseline, are saved before the first fresh candidate check. No checkpoint is selected using those results.

## Reward and generation

The [sampler](../training/multiseed_gpu.py) starts the assistant response with a Python fence. The prompt explains that code following the marked block will remain in place. Generation uses the full categorical distribution up to 256 sampled tokens. It stops at a closing fence or end of sequence. The response includes the sampled terminator for training. Only text before the closing fence becomes the edit.

The [runner](../training/multiseed.py) reindents the block and rejects incomplete, malformed, unchanged and syntactically invalid edits. It compares syntax trees before and after the edit and rejects increases in repeated class method names or repeated exception handler types inside a single try block. This targeted rule can reject intentional redefinitions and miss other duplication. Rejected attempts stay in all denominators. The [earlier frozen pilot](signal.md) used a different sampler and cap. Its flag rates are descriptive context only.

| Outcome | Reward |
|---|---:|
| Invalid or rejected edit | −1 |
| Regression, lost test or collection failure | −0.5 |
| Unresolved issue with all required passing tests preserved | 0 |
| All target failures fixed and passing tests preserved | +1 |

The CPU worker checks each distinct issue and patch once per matching test configuration. The Marshmallow 1343 task includes the [field binding check](edge-checks.md) in the required set. The earlier pvlib 1154 case stays outside this experiment. Infrastructure exclusions abort the batch. An unrelated existing failure may remain when the required set passes.

### Replay of the duplication rule

I applied the same structural rule to the earlier 96 saved frozen generations without new model calls. It would reject 11 attempts representing eight distinct patches, including both of the targeted passes. That leaves 45 distinct valid patches, 93 pairs and no positive examples. This is a [retrospective diagnostic](../reports/gate-replay.json) of a rule developed after seeing those examples. It shows that filtering can remove useful signals as well as repeated code. The original study scores remain unchanged. Run `python3 -B -m training.replay_gate runs/signal02` to reproduce the counts.

## Optimization and evaluation

- Qwen2.5-Coder-1.5B-Instruct runs on Modal A100 workers using rank-8 query and value LoRA adapters with alpha 16 and no dropout. Seeds 19, 43 and 71 control adapter initialization and sampling. The generation seed is 100 times the training seed plus the zero-based batch index.
- Each policy samples eight edits per issue. Batches contain up to three issues. Each batch uses three AdamW updates at 0.00003 with gradient norm clipped to 1, PPO ratio bounds 0.8 to 1.2 and exact forward KL weight 0.05. The [original objective](../training/repair_policy.py) averages over response tokens. Each advantage is the terminal reward minus the batch mean. A new rollout follows each group of three updates.
- The frozen evaluation disables the first worker's adapter. Evaluation resets the generation seed to 901 per chunk of up to three issues for each policy. Each receives the same prompts and eight draws per issue. The primary measure is issues with at least one passing patch. Repeated samples and training seeds share evaluation issues, limiting independent evidence.

## Reproduction

Use the [local environment and original private controls](repository-ppo.md#reproduce-and-audit) plus the [fresh evaluation controls](fresh.md) and [expanded training controls](expanded-training.md). A fresh training run launches paid GPU and isolated CPU jobs. Use a new folder. The second command audits existing local records offline and writes an aggregate summary in that folder.

```sh
python3 -B -m training.multiseed runs/multiseed-replication
python3 -B -m training.multiseed_report runs/multiseed-replication
```

Keep prompts, generation logs, individual scores and adapters under ignored `runs/`. The audit verifies split membership, source fingerprints, decoded edits, cached test outcomes, rewards, diagnostics, adapter changes and paired evaluation prompts. It does not rerun model inference. Wall time and token counts cannot establish a billing amount.

## Paired comparison

The primary comparison averages issue coverage across the three final policies and subtracts frozen coverage on the same issues. I also report passing attempts per draw. For both metrics I average seed differences within each issue first, then resample ten issue indices with replacement 10,000 times using NumPy seed 582. The percentile interval describes variation across the observed development issues with fitted policies fixed. It omits uncertainty about other training data, seeds and test suites. When differences are constant, the interval collapses and cannot establish equivalence.

```sh
python3 -B -m training.paired_eval runs/multiseed-replication/summary.json
.venv/bin/python -B -m training.multiseed_plot runs/multiseed-replication/summary.json runs/multiseed-replication/results.png
```

## Retrospective check of a training pass

In batch four, seed 19 received a positive test reward on pydicom 1413. The patch inserted a local function where the setter previously split multi-valued strings. I added a separate check that a two-component Image Type code string retains both components. The original base and reference passed the added test. The generated edit passed the three original target checks and preserved the required base passes, but failed the new test. This is a confirmed regression that the original reward missed.

The [three supplemental results](../reports/multivalue.json) were collected after inspecting this pass. They did not change any gradients, model selection or evaluation outcomes. For the original private run, `python3 -B -m bench.check_multivalue runs/multi01` replays the saved results. The first execution with `--launch` runs three paid isolated jobs and requires this specific training pass.
