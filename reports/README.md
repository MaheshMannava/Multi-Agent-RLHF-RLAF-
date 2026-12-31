# Research record

Agreement measures whether a reviewer matches human preferences on Python answers. Selection measures whether it chooses a passing diff from a fixed pool. Repair measures whether a generated edit passes targeted regression checks.

## Repository studies

| Experiment | Evidence | Finding |
|---|---|---|
| New development controls | [Training pool](expanded-training.json) · [Evaluation set](fresh-controls.json) · [Protocol](../docs/multiseed.md) | 12 additional training issues and ten separate evaluation issues. These are setup checks. |
| Frozen training rollouts | [Figure](signal.png) · [Metrics](signal.json) · [Judges](signal-judges.json) · [Static screen](signal-screen.json) · [Procedure](../docs/signal.md) | 68 valid attempts out of 96. Seven mixed pairs across two issues. |
| Supplemental regression checks | [Seven evaluations](edge-checks.json) · [Method](../docs/edge-checks.md) | All three distinct PPO passes failed an additional check. Both reference fixes passed. |
| Repository coder PPO | [Results and four plots](repository-ppo/README.md) · [Protocol](../docs/repository-ppo.md) · [Training](repository-ppo/training.csv) · [Validation](repository-ppo/validation.csv) | Each adapter matched the frozen coder on five reserved issues. No new passing diff. |
| Generation on 17 issues | [Generation counts](repair-generation.json) · [Outcomes](repair01/repairs.png) · [Issue table](repair01/issues.csv) · [Protocol](../docs/repair-study.md) | 40 valid edits from 102 proposals. Four passes on three issues. |
| Blinded selection | [Selection rates](repair01/selection.png) · [Aggregate metrics](repair01/summary.json) · [Procedure](../docs/bench-ranking.md) | 59 pair comparisons in both orders. Only three eligible issues. |

The [follow-up checksums](followup.sha256) cover the new diagnostics and figure. The [repository checksums](repository-checksums.sha256) cover the aggregate tables, JSON and six figures. See [offline verification](../README.md#reproduction).

## Earlier pilots

| Experiment | Evidence | Interpretation |
|---|---|---|
| Local single request | [Pilot](baseline-pilot.png) | A different model and request-only timing |
| Four roles and a single request | [Measurements](repair.csv) · [Structured edits](structured-edits-two-issue-summary.png) · [Role costs](structured-edits-1343-role-breakdown.png) | One run per configuration and issue. Manual inputs and unequal token usage |
| Fixed output allowance | [Discovery](discovery-three-issue-summary.png) | Interrupted four-role runs have no evaluated outcome |
| PPO reviewer | [Seed metrics](reviewer-ppo-metrics.json) · [Validation](reviewer-ppo-validation.png) · [Training](reviewer-ppo-training.png) | Binary choice on HelpSteer3, with model weights frozen |

I export the repair ledger with `python -m training.archive` on the original checkout. Each row records one archived model run, including failures. Failed requests have partial usage. Seconds cover the workflow and evaluation. The last column identifies the original log. The syntax recheck supersedes one generic test error. Reference checks and simulations are separate from model results.

[Methods and reproduction](../docs/experiments.md) · [Findings and limitations](../PROJECT_STATUS.md). Local paths in these notes describe the original run archive. Individual records, credentials and trained weights stay outside Git. Reproduction from scratch requires the public data and fresh model calls. The validation split has already informed development and cannot serve as a final blind test.

## Expanded experiments

[Methods and results](../docs/extension.md) · [Reviewer metrics](extension/reviewer.json) · [PPO curves](extension/learning.png) · [Initial ceiling](extension/ceiling.json) · [Harder task](extension/coder.json)

![Feedback comparison and synthetic operator accuracy](extension/comparison.png)

I keep seed-level reviewer summaries, coder optimization histories and confusion matrices here. Verify these artifacts from the repository root with `shasum -a 256 -c reports/extension/checksums.sha256`. The [pilot manifest](pilot.sha256) includes two private HelpSteer3 inputs. In a clean checkout verify just the public artifacts with `grep "  reports/" reports/pilot.sha256 | shasum -a 256 -c -`.
