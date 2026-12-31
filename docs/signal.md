# Training signal pilot

This experiment asks how many usable choices a frozen coder can generate before another PPO run. It reuses the 12 [training issues and edit windows](repository-ppo.md). The five reserved issues are excluded from sampling. All inputs come from the development split.

## Design

The [worker](../training/signal_gpu.py) uses Qwen2.5-Coder-1.5B-Instruct on one Modal A100 with vLLM. The prompt ends with an opening Python fence. Sampling stops at a closing fence or model stop token. Eight seeds per issue use temperature 0.75, top-p 0.95 and a 512-token ceiling. The [runner](../training/signal.py) rejects length-limited answers, reindents the snippet, and checks that the marked replacement changes the file and parses as Python. All 96 attempts count. The model sees no test data or reference fixes.

Each byte-distinct diff per issue gets one isolated CPU evaluation using the original [target and preservation rules](repair-study.md). The [additional checks](edge-checks.md) are separate. A passing diff can still have bugs. Collection failures count as failed edits. Infrastructure exclusions stop the run.

The [summary](../training/signal_report.py) counts all unordered pairs of distinct valid diffs within each issue. For an issue with P passing and F failing diffs, P × F pairs contrast test outcomes. Pairs sharing a patch are correlated. Equivalent code can have different bytes. No optimizer steps or judge votes are implied by these counts.

The earlier PPO batches contained three samples per issue per policy and reused seeds across policies. Those 21 comparisons counted repeated votes and used a different prompt, sampler and output cap. Changes in this pilot cannot be attributed to any single factor.

## Reproduce

Use the [repository pilot environment](repository-ppo.md#reproduce-and-audit) with the private archives, tasks and controls in `runs/repair01`. No adapters or preference weights are required. The first command uses paid compute on a fresh run. It can resume after interruption using a matching manifest and saved records. The next commands run offline.

```sh
python3 -B -m training.signal runs/signal-replay
python3 -B -m training.signal_report runs/signal-replay
python3 -B -m training.patch_review export runs/signal-replay
```

Keep completions, tests, the [human review packet](patch-review.md) and responses private. Token counts include repeated prompts. Generation time includes model loading inside the worker. Summed check time adds individual job durations even when concurrent. Neither measures billed cost.

## Frozen preferences

The [diagnostic](../training/signal_judge.py) submits each distinct pair in both orders to the [same frozen judges](repository-ppo.md#training-and-feedback) used for repository training. The [worker](../training/modal_features.py) receives the abbreviated issue, two diffs and a comparison digest. It returns hidden features and both order-specific logit margins. The five HelpSteer3 reward vectors and all test outcomes stay local. I multiply the normalized hidden-state difference by the mean reward vector locally. The AI score is half the difference of the two A-minus-B margins. Only after the scores are recorded does the summary count which option each judge preferred on mixed pairs. A positive margin favors the first edit. Zero counts as a tie. A test preference is an evaluation criterion, and a proxy score is a model prediction. Neither is a direct human rating.

With the saved `runs/expanded01/logistic.npz`, the first command enables billed GPU scoring. The second reads the resulting cache offline.

```sh
python3 -B -m training.signal_judge runs/signal-replay --launch
python3 -B -m training.signal_judge runs/signal-replay
```

## Observations on 31 December 2026

The first worker failed at startup because its image lacked the bench package. The corrected worker completed all 96 samples in private `runs/signal02`. All answers stopped before the limit. Of 96 attempts, 68 were valid (70.8%), 16 failed syntax checks, nine left the source unchanged and three failed format checks. I evaluated all 53 distinct valid patches. Two passed the targeted checks, one each on pydicom 1694 and Astroid 1268. Astroid still had an unrelated failure outside the preservation set. These results describe frozen model sampling on training issues. They provide no new PPO or held-out evaluation result.

| Training issues | Valid attempts | Distinct patches | Passing patches | All pairs | Pass–fail pairs |
|---|---:|---:|---:|---:|---:|
| pydicom 1694 | 5 | 4 | 1 | 6 | 3 |
| Astroid 1268 | 7 | 5 | 1 | 10 | 4 |
| Other ten | 56 | 44 | 0 | 93 | 0 |
| Total | 68 | 53 | 2 | 109 | 7 |

After inspecting the passes, I checked all 53 diffs for increases in repeated class method names or identical exception types within a try block. The [static screen](../training/signal_screen.py) applied diffs to temporary source files and inspected syntax trees without executing the code. It flagged four diffs for each pattern, including both passes. The pydicom patch repeated an exception handler. The Astroid patch added the requested method but also redefined two existing methods. These flags warrant review. A repeated name can be intentional, and the screen changes no test labels.

Run `python3 -B -m training.signal_screen runs/signal-replay` for the diagnostic. See [aggregate measurements](../reports/signal.json) and [screen counts](../reports/signal-screen.json). The pilot used 77,792 prompt tokens and 9,530 output tokens. Generation took 60.7 seconds inside the GPU worker and candidate checks totaled 166.4 seconds inside the CPU workers. No billing figure was recorded.

## Did the judges prefer the passing edits?

I scored all 109 distinct pairs in both orders. Among the seven mixed pairs, the order-balanced Qwen AI judge favored the passing edit seven times. The HelpSteer3 proxy favored it six times, missing one of three pydicom comparisons. Each signal preferred the Astroid pass over all four alternatives. These comparisons reuse just two passing edits.

The raw AI decision kept the same patch in both orders on **58/109 pairs** and **4/7 mixed pairs**. It switched on 48 pairs and tied in at least one order on three. Consistency requires opposite signs for the raw A-minus-B margins. The balanced score uses the difference in margin strength even when both raw choices favor the same position. Its perfect score on seven comparisons therefore warrants caution. These [judge measurements](../reports/signal-judges.json) are model predictions. No direct human decisions or new training updates are included.

## Recreate the figure offline

Run `.venv/bin/python -B -m training.signal_plot reports/signal.json runs/figure.png` after creating the ignored `runs/` folder. Only the public counts are needed.

![Distinct edits and mixed pairs by training issue](../reports/signal.png)
