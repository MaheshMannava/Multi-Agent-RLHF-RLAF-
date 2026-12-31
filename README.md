# multi agent rlhf+rlaf

This research examines how human and AI feedback affect the ability of coding agents to fix bugs.

I compare reinforcement learning from human feedback (RLHF), AI feedback (RLAF), and a combination of both. I evaluate patch selection and code generation separately and use issues from [SWE-bench Lite](https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite) to test the four-agent workflow.

[Repository repair](#repository-repair) · [Reviewer training](#reviewer-training) · [Judge bias](#judge-bias) · [Coder training](#coder-training) · [Repository PPO](#did-ppo-help-the-coder-fix-repository-bugs) · [Reproduction](#reproduction)

![Reviewer agreement on HelpSteer3 and correct Python operator choices before and after PPO](reports/extension/comparison.png)

**What changed with training?** On 164 Python prompts, the reviewer trained with combined feedback agreed with people 74.4% of the time, compared with 54.6% for the frozen model and 75.6% for supervised learning. On a separate coding task, the coder corrected two of its three mistakes when working alone. With the other roles present, it made exactly the same choices before and after training.

I first trained the reviewer on preferences and the synthetic coder on test outcomes. In the [repository pilot](reports/repository-ppo/README.md), I also trained the coder with a human preference model, an AI judge and combined feedback. All four policies matched the frozen baseline at 1/15 passing edits per workflow.

## Repository repair

### Two patches for the same bug

I [reproduced the failure](experiments/marshmallow_1343/test_issue.py) in the Marshmallow #1343 task with an invalid nested input. That input could leave the validator with `data = None`. The single-agent patch moved the field lookup into two lines. It still tried to index `None`. The four-role workflow checked for `None` before reading the field and passed all 25 tests in the local regression file.

That example gave me a second experiment. **Could a trained reviewer pick the working fix without seeing the test output?** I saved both diffs and came back to them after training.

### How I ran the comparison

```mermaid
flowchart TD
    A[Issue and repository at the base commit] --> B[Shared source files]
    B --> C[Single request]
    B --> D[Coordinator]
    D --> E[Investigator]
    E --> F[Coder]
    C --> G[Validate edits and build a diff]
    F --> G
    G --> H[Apply patch, compile and run local tests]
    H --> I[Save patch and outcome]
    H -->|Four-role workflow| J[Reviewer records a verdict]
```

I use one model with different role instructions. Both workflows receive the same source files. I either select them manually or rank them using the issue text and traceback. The investigator works within that context. The reviewer sees the final evaluation and records a verdict. It cannot change the submitted patch.

My first runs exposed a problem with the experiment itself. The model often returned a malformed diff, so I couldn't test the proposed fix. Giving it another attempt didn't solve that on #1343. I changed the interface to request exact old and new text. The [edit validator](src/swe_pilot/edits.py) requires the original text to match exactly once before it builds the diff.

| Nemotron experiment | Issues | Single request | Four roles |
|---|---:|---:|---:|
| Direct diff, manual files | 2 | 0/2 | 0/2 |
| Direct diff with one retry on #1343 | 1 | 0/1 | 0/1 |
| Structured edits, manual files | 2 | 0/2 | **1/2** |
| Structured edits, manual files, 16,000 output tokens | 3 | 0/3 | 0/3 |
| Structured edits, automatic retrieval, 16,000 output tokens | 3 | 0/3 | 3 interrupted |

The fractions count issues that passed the selected local test file. The same issues recur across rows. The provider interrupted all three four-role retrieval runs before a patch could be evaluated. I excluded them from the success calculation.

The early win came with a cost. Across the two structured-edit issues, the four-role workflow averaged **93.6 seconds and 57,819 tokens** per issue. The single request averaged **12.1 seconds and 13,184 tokens**. That difference prompted the output cap in the next experiment. Input tokens were still uncapped, and the four-role workflow split its allowance across calls.

![Local outcomes, runtime and token usage for the two structured-edit issues](reports/structured-edits-two-issue-summary.png)

<details>
<summary>Local evaluation checks, models and run records</summary>

I checked each environment with a deliberately ineffective patch and the dataset's reference fix. These checks establish that the local test file catches the original failure. They are separate from the model runs.

| Development issue | Ineffective patch | Reference fix | Evidence |
|---|---:|---:|---|
| Marshmallow #1343 | 24 passed, 1 failed | 25 passed | [Local pipeline](docs/local-pipeline.md) |
| Marshmallow #1359 | 76 passed, 1 failed | 77 passed | [Setup record](experiments/marshmallow_1359/setup-validation.json) |
| SQLFluff #1517 | 56 passed, 3 failed | 59 passed | [Setup record](experiments/sqlfluff_1517/setup-validation.json) |

My [original single-request pilot](reports/baseline-pilot.png) also passed #1343 with `recursive/flint-v1.0:free`. I kept it separate because I used `nvidia/nemotron-3.5-lightning:free` for the comparisons above. On #1359 the first structured single-agent patch applied but failed a regression test. The four-role response contained invalid JSON.

The [22-run ledger](reports/repair.csv) records model, workflow, allowance, outcome, timing, token counts and source log hashes. It preserves an original test error that I later traced to invalid Python in the candidate. I also ran a simulated workflow with fixed responses to check the plumbing. It contributes no model result.

[Role costs](reports/structured-edits-1343-role-breakdown.png) · [Retry experiment](reports/nemotron-repair-comparison.png) · [Retrieval experiment](reports/discovery-three-issue-summary.png)

</details>

> **Evaluation scope** — I used a local Python evaluator on selected SWE-bench Lite development issues. These counts are too small to establish a team advantage, and they are not official SWE-bench scores.

## Reviewer training

I wanted to isolate the effect of the feedback source. I used existing human preferences from [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) and asked a fixed Qwen2.5-7B-Instruct judge to rank the same pairs. The human labels cover Python conversations. I haven't collected human ratings of our agents' repository patches yet.

For each pair, I showed both answer orders to a frozen Qwen2.5-Coder-1.5B-Instruct reviewer. I trained a small decision layer on the difference between its two hidden representations. Each rollout ends after one choice. This is a contextual bandit problem. The candidate answers stay fixed while the reviewer learns which one to select.

I used Proximal Policy Optimization (PPO). A match with the preferred answer earns +1 and a mismatch earns −1. The combined condition averages both rewards. **When the human and AI disagree, either choice earns zero.** That means the combined policy gets its clearest signal from cases where both agree.

### What the reviewer learned

| Decision rule | Pilot · 486 training pairs | Expanded · 733 training pairs |
|---|---:|---:|
| Frozen reviewer | 54.6% | 54.6% |
| PPO with human feedback | 73.2% | 73.5% |
| PPO with AI feedback | 71.5% | 71.2% |
| PPO with equal human and AI weights | **73.9%** | **74.4%** |
| Supervised human preferences | — | 75.6% |
| Separate pairwise reward model | — | 76.0% |

I measured agreement with human choices on the same 164 validation prompts and averaged each trained condition over five seeds. Tied predictions receive half credit. The expansion reuses the pilot data, so the two columns are successive development runs.

### Does combining feedback help?

I used supervised learning as my primary comparison because the dataset already identifies the preferred answer for each pair. I also compared combined PPO with each feedback source alone.

| Combined PPO compared with | Difference in agreement | Paired 95% bootstrap interval |
|---|---:|---:|
| Supervised learning | −1.2 pp | −6.6 to +4.4 pp |
| Human-only PPO | +0.9 pp | −2.3 to +4.0 pp |
| AI-only PPO | +3.2 pp | 0.0 to +6.5 pp |

I calculated the differences in percentage points (pp) before rounding. All three intervals include zero. The combined policy had the highest mean agreement among the PPO runs, but I can’t tell from this sample whether combining feedback reliably helps.

I averaged the five seeds for each prompt, then resampled prompts in pairs across methods. The intervals describe uncertainty across validation prompts with these trained models held fixed. They don’t capture how the results might change with a new training set. [Seed-level results and intervals](reports/extension/reviewer.json)

![Mean training rewards and KL divergence from the frozen policy across five seeds](reports/extension/learning.png)

<details>
<summary>Data filtering, model details and uncertainty estimates</summary>

I found 103 distinct prompts shared between the filtered training and validation splits. In 96 validation rows, the prompt and both answers also appeared in training. I removed every training row with a matching validation prompt before sampling.

| HelpSteer3 Python data | Training | Validation |
|---|---:|---:|
| Original filtered examples | 3,207 | 177 |
| After removing tied human preferences | 3,165 | 173 |
| After excluding shared training prompts | 2,961 | 173 |
| Expanded sample, one pair per prompt | 768 | 165 |
| After the 4,096-token limit in both orders | 736 | 164 |
| After excluding three AI ties from every training condition | 733 | 164 |

I randomized answer order with seed 714. Exact prompt overlap is zero after filtering. Near duplicates remain unchecked. I use this validation set for development and will reserve separate issues for final evaluation.

| Reviewer setting | Value |
|---|---|
| PPO training | 12 passes, batches of 32, four updates per batch |
| Optimizer | Adam, learning rate 0.015 |
| Policy constraints | Clip 0.2, exact Bernoulli KL penalty 0.05 |
| Seeds | 11, 23, 37, 51, 79 |
| Uncertainty | 5,000 paired bootstrap resamples of validation prompts after averaging seeds |

Both logistic models train on human labels. The supervised classifier adds a learned correction to the frozen reviewer's score. The pairwise reward model learns its score from zero. Both use binary cross-entropy without the PPO KL penalty, so the experiment changes the objective and regularization together.

[Pilot results](reports/reviewer-ppo-metrics.json) · [Pilot curves](reports/reviewer-ppo-training.png) · [Expanded results by seed](reports/extension/reviewer.json) · [PPO implementation](training/reviewer_ppo.py)

</details>

## Judge bias

I swapped the answers and asked each judge again. If it prefers the same answer, its choice should move from A to B or vice versa. On the 155 validation prompts that both judges could score in both orders, I saw a large difference.

| AI judge | Kept the same answer | Switched answers | Tied in either order | Agreement after balancing |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 88 | 65 | 2 | 77.4% |
| SmolLM2-1.7B-Instruct | 0 | 155 | 0 | 64.5% |

**SmolLM picked position A every time.** Its 64.5% comes entirely from how strongly it preferred A in one ordering versus the other. I excluded it from the training signal. On the full 164-prompt validation set, Qwen reached 78.0% agreement after balancing, with a consistent preference on 57.3% of pairs.

### Back to the Marshmallow patches

I gave the reviewer the original issue and the two diffs from #1343, keeping the test results hidden. The frozen reviewer chose the failing patch. The human-only PPO reviewer picked the passing patch in three of five runs. AI-only PPO, combined PPO, supervised learning and the pairwise reward model each picked it in all five.

That is **one bug evaluated across five seeds**. The later [blinded comparison](docs/bench-ranking.md) found only three issues with both passing and failing alternatives. Transfer remains uncertain.

[Judge audit and patch scores](reports/extension/reviewer.json) · [Comparison code](training/compare.py)

## Coder training

I tested whether I could update the coder itself with a reward I could verify exactly. I gave it a Python function with one comparison operator missing and restricted its next token to `<`, `<=`, `>`, `>=`, `==` or `!=`. I checked the answer on inputs below, equal to and above the boundary. Passing every check earned +1. Anything else earned −1.

The first task was too easy. The base model scored 24/24, leaving no room to improve. For the follow-up I reversed the operands in half the examples and negated the requirement in the rest.

```python
# Return True except when mass is distinct in value from load.
def check(mass, load):
    return mass == load
```

On this example the coder originally chose `!=`. After training it chose `==`, correctly accounting for “except when”. Both corrected examples involved the phrase “distinct in value from”.

| Synthetic task | Coder before | Coder after | Four roles before | Four roles after |
|---|---:|---:|---:|---:|
| Direct comparison | 24/24 | 24/24 | 24/24 | 24/24 |
| Reversed operands or negation | 21/24 | **23/24** | 21/24 | 21/24 |

I trained on coder-only prompts. For the four-role evaluation I reused the same frozen plans and investigations before and after training. They can contain a proposed answer. The final review records a verdict without changing the choice. Because the plans sometimes suggest an answer, this comparison alone cannot tell me which role influenced the coder’s choice.

<details>
<summary>LoRA configuration and training records</summary>

| Setting | Value |
|---|---|
| Base model and compute | Qwen2.5-Coder-1.5B-Instruct on a Modal A100 80 GB |
| Low-rank adaptation (LoRA) | Rank 8, alpha 16, query and value projections |
| Trainable parameters | 1,089,536 |
| Examples per experiment | 96 training, 24 evaluation, held-out names and wording |
| Optimization | AdamW at 0.00003, six passes, batch size 16, three updates per batch |
| PPO | 108 optimizer steps, clip 0.2, categorical KL weight 0.05 |
| Evaluation | Greedy operator choice, seed 19 |

The repeated templates, single seed and six permitted choices limit what I can infer about open-ended coding. I used test rewards here. The later repository experiment also tested the learned preference model.

[Training code](training/modal_coder.py) · [Initial task](reports/extension/ceiling.json) · [Harder task and confusion matrices](reports/extension/coder.json)

</details>

## From synthetic tasks to repository patches

I generated multiple candidate patches per issue, hid the test results and compared the frozen reviewer, supervised classifier and PPO reviewers on the same candidates. I tested all valid candidates to measure **how often each reviewer selects a passing patch when one is available**. I also measured how often the coder generated any passing patch at all. That separates failures in generation from failures in selection.

## Progress update · 28 December 2026

I completed the patch selection experiment on 17 development issues. I then used the learned reward model to train the coder on repository edits for the first time.

### Could the reviewer pick a passing patch?

I generated 102 proposals on 17 SWE-bench Lite development issues using Qwen2.5-Coder-7B-Instruct. Of the 40 valid edits, 39 were distinct. The single request produced three passing edits across two issues. The four-role workflow produced one passing edit on a third issue.

I compared 59 pairs of patches in both orders with the test results hidden. Only three issues had both passing and failing options. The supervised reviewer and the reward model each selected a passing patch 40.0% of the time, averaged across seeds and issues. Combined PPO averaged 33.3%, matching the expected rate for a random choice. Three issues are too few to draw a reliable conclusion.

[Results by issue](reports/repair01/repairs.png) · [Reviewer comparison](reports/repair01/selection.png) · [Study protocol](docs/repair-study.md) · [Blinded ranking](docs/bench-ranking.md)

### Did PPO help the coder fix repository bugs?

I trained four LoRA adapters on Qwen2.5-Coder-1.5B-Instruct. Each received 12 PPO updates from 36 sampled edits on 12 issues. I kept the coordinator, investigator and reviewer frozen. For the human feedback condition I used the reward model trained on HelpSteer3. No human rated these patches directly.

I reserved five other development issues for evaluation and sampled three edits per issue in each workflow. A valid edit changed the source and passed format and syntax checks. A passing edit also fixed the target failures and preserved previously passing tests.

| Coder policy | Valid edits, coder alone | Valid edits, four roles | Passing edits per workflow |
|---|---:|---:|---:|
| Frozen | 7/15 | 4/15 | 1/15 |
| PPO with test rewards | 7/15 | 5/15 | 1/15 |
| PPO with the human preference model | 7/15 | 6/15 | 1/15 |
| PPO with AI feedback | 7/15 | 5/15 | 1/15 |
| PPO with all three rewards | 6/15 | 6/15 | 1/15 |

**Training changed the coder’s responses, but no adapter produced a new passing fix.** Every policy repeated the frozen coder’s success on pvlib #1154. The five evaluation issues had appeared in the earlier study. I used manually selected code blocks, one training seed and targeted tests. The benchmark test split remains untouched.

![Repository PPO training rewards, policy loss, KL divergence and clipping](reports/repository-ppo/training.png)

Only 57 of 144 training attempts yielded valid edits. None of the 21 preference comparisons included both a passing and a failing patch. My next step is to improve edit validity and collect more distinct alternatives on the training issues before repeating PPO with multiple seeds and fresh evaluation issues.

[Full results and four figures](reports/repository-ppo/README.md) · [Training diagram and protocol](docs/repository-ppo.md) · [PPO implementation](training/repair_gpu.py) · [Reward functions](training/repair_policy.py) · [Training data](reports/repository-ppo/training.csv) · [Evaluation counts](reports/repository-ppo/validation.csv)

<details>
<summary>Verify the new reports and redraw the six figures</summary>

With the local environment described below, check the new aggregate files from the repository root.

```bash
shasum -a 256 -c reports/repository-checksums.sha256
```

The base environment skips two optional tests. With PyTorch and the [Modal client](training/requirements-modal.txt) installed, the full suite runs offline. To redraw the six repository figures from the included tables without overwriting the originals, use a fresh ignored directory.

```bash
mkdir -p runs/figures/repair runs/figures/ppo
cp reports/repair01/{issues.csv,summary.json} runs/figures/repair/
cp reports/repository-ppo/{training.csv,validation.csv,summary.json} runs/figures/ppo/
.venv/bin/python -B -m bench.plot runs/figures/repair
.venv/bin/python -B -m training.repair_plots runs/figures/ppo
```

</details>

## Progress update · 31 December 2026

I [retested the three distinct passing PPO edits](docs/edge-checks.md) with one additional check per issue. All three still met the original requirements. The Marshmallow patch broke validation of ordinary inputs. Both pvlib patches raised floating-point errors at zero irradiance under strict NumPy settings. Both reference fixes passed the extra checks. These retrospective tests show why the original scores alone cannot establish correctness.

I then sampled eight edits per issue from the frozen 1.5B coder on the 12 training issues. With a prefilled Python fence and a 512-token limit, **68/96 attempts were valid (70.8%)**. The earlier PPO run had 57/144 (39.6%). The model state, decoding and sampling design also changed.

Two of the 53 distinct patches passed the targeted tests. Among 109 pairs, seven compared a passing patch with a failing one, all on just two issues. Both passing patches contained repeated code. I need broader coverage and human review before scaling PPO.

After balancing both patch orders, the AI judge preferred the passing edit in 7/7 mixed pairs and the HelpSteer3 proxy in 6/7. The AI judge chose the same patch in both orders for only 4/7. These seven comparisons reuse just two passing patches.

![Distinct patches and pass–fail pair counts for each of the 12 training issues](reports/signal.png)

[Training signal results](docs/signal.md) · [Per-issue counts](reports/signal.json) · [Human review protocol](docs/patch-review.md)

## Reproduction

The figures, aggregate metrics and [repair ledger](reports/repair.csv) are in this repository. To check the project tooling and verify the expanded result files from the repository root, I use Python 3.12 and the following commands. They require no GPU or model credentials.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
shasum -a 256 -c reports/extension/checksums.sha256 reports/repository-checksums.sha256 reports/followup.sha256
```

| To explore | Start here |
|---|---|
| How an issue becomes a tested patch | [Workflow](src/swe_pilot/workflow.py) · [Retrieval](src/swe_pilot/discovery.py) · [Evaluator](src/swe_pilot/evaluate.py) |
| Data preparation and baseline commands | [Experiment guide](docs/experiments.md) · [HelpSteer3 conversion](src/swe_pilot/helpsteer.py) |
| Training and evaluation settings | [Follow-up protocol](docs/extension.md) · [Modal feature extraction](training/modal_features.py) |
| Figures, metrics and outstanding work | [Research record](reports/README.md) · [Project status](PROJECT_STATUS.md) |

The [original pilot](experiments/marshmallow_1343/results/free-flint-05/) includes a compact public example. I keep subsequent raw traces, per-example decisions, model caches and weights outside Git. Repeating the GPU experiments requires the public datasets, fresh model runs and paid compute. The expansion also uses locally archived patches. The local repair evaluator executes tests on the host in a temporary checkout. Use an isolated environment for untrusted patches.
