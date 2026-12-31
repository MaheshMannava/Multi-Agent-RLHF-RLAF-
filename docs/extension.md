# Follow-up protocol

I keep the original validation split for development. I expand the sample to 768 training prompts with the original seed and reuse the first 512 prompts. I compare the same frozen features under supervised logistic training and PPO. All conditions use five seeds and the same training rows. My primary comparison is combined PPO versus supervised human feedback, measured by paired changes in validation agreement.

I compare Qwen and SmolLM on the intersection of validation pairs each can score in both orders. I count ties separately and report how often reversing order changes the preferred answer. SmolLM provides an independent model family for evaluation only.

I also fit a separate pairwise logistic reward model on human labels. Its scalar score is the preference margin relative to a fixed alternative. As an exploratory transfer check I use the only structured-edit pair from the two-issue pilot with one passing and one failing patch. I supply the issue and diffs without test outcomes. One development case cannot validate repository transfer.

I tested the coder update on bounded Python expressions with an objective checker. This experiment used only test rewards. I reserved the learned preference reward for the later repository pilot. No final test data was used to select a model.

## Controlled coder experiment

To check generative PPO without exposing repository tests, I use a synthetic Python repair task. The coder fills one missing comparison operator. I hold out variable names and wording, keep six operators balanced, and check each choice on less-than, equal and greater-than inputs. Training uses correctness alone. No generated code executes on the host. I train LoRA adapters on the coder only. For a separate integration check, the frozen model plans, investigates and reviews the held-out problems and the coder fills the same blank with and without the adapter. The reviewer records a verdict without revising the answer. I reuse all plans and investigations. This is a constrained version of the four roles, outside the SWE-bench harness. The small template set and repeated semantics limit generalization.

The first coder run reached 24/24 before training. For a follow-up I reverse operand order on even-indexed variable pairs and negate the requirement on odd-indexed pairs. I use both transformations in training and evaluation with the same split and optimization settings. This is exploratory because I added it after observing the ceiling.

## Reproduction and outputs

I use the environments in [the experiment guide](experiments.md). The expansion expects the original GPU cache at `runs/reviewer-pilot-01`, the issue JSON at `.local/tasks/marshmallow-1343.json` and the two `patch.diff` files under `experiments/marshmallow_1343/results/json-v1-single-02` and `json-v1-multi-01`. These are local. I can repeat the protocol with regenerated data, but a new model call may produce a different edit. The committed aggregate files support checking the summary without launching GPUs. The original pilot command uses `training/modal_features.py::main` now that the module has two entry points.

```sh
PYTHONPATH=training python3 -B -m modal run training/modal_features.py::expand --output runs/expanded01
.venv/bin/python -m training.reviewer_ppo runs/expanded01 runs/expanded01/ppo
.venv/bin/python -m training.check_reviewer runs/expanded01 runs/expanded01/ppo
.venv/bin/python -m training.compare runs/expanded01
python3 -B -m modal run training/modal_coder.py --output runs/coder01
python3 -B -m modal run training/modal_coder.py --output runs/coder02 --hard
.venv/bin/python -m training.extension_report runs/expanded01/comparison.json runs/coder02/result.json runs/extension-replay
```

The Modal commands use paid compute. Choose fresh directories for repeats. I save raw choices, agent text and adapters locally. The published coder confusion matrices use expected operators as rows and selected operators as columns in the stored action order.

I train both logistic heads on the human labels with the PPO batch size, Adam learning rate, update count and seeds. The supervised comparator includes the frozen logit offset. The reward model starts at zero and scores a pair jointly. It needs a comparator to score an answer. Both use binary cross-entropy without a KL penalty. This comparison changes both the loss and regularization. The bootstrap resamples prompts and holds the training seeds fixed.

For coding I use Qwen2.5-Coder-1.5B-Instruct with rank 8 LoRA on the query and value projections, alpha 16, AdamW at 0.00003, gradient norm limit 1, PPO clipping 0.2 and exact categorical KL weight 0.05. Six passes with batches of 16 and three updates per batch yield 108 optimizer steps. I subtract the batch mean reward for the advantage. I sample one token from six possible operators during training and choose the highest score during evaluation. The reward is +1 for passing every check and −1 otherwise. Training uses coder-only prompts. Team evaluation adds the frozen plan and investigation, which can contain a proposed answer. The final reviewer does not affect the measured choice. All three frozen roles share the base model.

## Results and limitations

I retained 733 of 768 training pairs after 32 length exclusions and three AI ties. One of 165 validation prompts exceeded the length limit. Mean agreement on the remaining 164 prompts was 54.6% frozen, 75.6% supervised, 73.5% human PPO, 71.2% AI PPO and 74.4% combined PPO. Combined PPO minus supervised was −1.2 percentage points (paired 95% interval −6.6 to +4.4). I cannot conclude that PPO outperforms supervised learning. The supervised result is especially relevant since each logged comparison reveals the preferred action directly.

On the 155 common validation pairs Qwen kept the same answer in both orders on 88, switched answers on 65 and had a raw tie on two. SmolLM chose position A in both orders on all 155. After subtracting the reversed margin the scores were 77.4% and 64.5% respectively. The latter depends entirely on differences in preference strength. I would exclude this judge from the training reward pending prompt calibration.

The separate pairwise reward model reached 76.0%. All five seeds preferred the passing patch on Marshmallow 1343. The frozen reviewer picked the failing patch. The same example was reused across seeds, so this is one transfer observation. In reviewer.json the patch fields count selections of the passing patch across five seeds, except frozen_margin which is a single 0/1 indicator. I later used the mean of these five reward vectors for [repository coder PPO](repository-ppo.md).

The first coder task saturated at 24/24 in every configuration. In the harder follow-up, the coder alone changed two wrong choices to correct choices (21/24 to 23/24). Both involved the phrase “distinct in value from”. With the other roles present the choices stayed identical (21/24). Each set used 96 training and 24 evaluation items. Repeated templates and a single seed preclude broad conclusions. The [blinded patch study](repair-study.md) and [repository training report](../reports/repository-ppo/README.md) document the subsequent transfer experiments.

To export the initial ceiling check alongside the harder task, run the following from the repository root after generating the comparison.

```sh
.venv/bin/python -c 'from training.extension_report import check; import json; from pathlib import Path; Path("runs/extension-replay/ceiling.json").write_text(json.dumps(check(json.loads(Path("runs/coder01/result.json").read_text())), indent=2)+"\n")'
.venv/bin/python -m training.plot_training runs/extension-replay/reviewer.json runs/extension-replay/learning.png
```
