# SWE-bench Lite local pilot

This project contains a local pilot for loading a SWE-bench Lite development issue, recording a candidate patch, and evaluating it against a regression test.

The single-request controller has generated a free-model patch that passed one local regression test file. Local results are not official SWE-bench scores.

For current progress and next steps, see [PROJECT_STATUS.md](PROJECT_STATUS.md). The four-agent workflow, logging, and plotting commands are in [the experiment guide](docs/experiments.md).

For the code flow, verified results, limitations, and commands to demonstrate the work, see [the local pipeline guide](docs/local-pipeline.md).

## Reviewer training

I ran a [PPO reviewer pilot](docs/experiments.md#ppo-reviewer-pilot) with human, AI and combined feedback on Python answer pairs. See the [validation comparison](reports/reviewer-ppo-validation.png), [training curves](reports/reviewer-ppo-training.png) and [aggregate results](reports/reviewer-ppo-metrics.json). Repository repair is evaluated separately.

[Research record and results](reports/README.md)
