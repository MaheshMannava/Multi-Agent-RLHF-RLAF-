# Research record

I keep two outcomes separate. Agreement measures which answer a reviewer chooses. Repair measures whether a proposed change passes a local regression suite.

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

I keep seed-level reviewer summaries, coder optimization histories and confusion matrices here. Verify these artifacts from the repository root with `shasum -a 256 -c reports/extension/checksums.sha256`. The earlier pilot manifest additionally fingerprints the two local HelpSteer3 inputs.
