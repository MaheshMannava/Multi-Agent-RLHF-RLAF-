# Did PPO help the coder repair repository issues?

**28 December 2026 · SWE-bench Lite development pilot · Real model training and isolated CPU evaluation**

All four PPO policies matched the frozen coder. Each produced one passing edit out of 15 attempts (6.7%) and covered one of five issues (20%) in each workflow. The only success was pvlib 1154. Each workflow reproduced its baseline passing diff under every reward condition. **No trained policy produced a new passing fix.**

I trained Qwen2.5-Coder-1.5B-Instruct on a Modal A100 using rank-8 LoRA, with 1,089,536 trainable parameters per policy. Each policy received 36 multi-token rollouts across 12 training issues. The coordinator, investigator, reviewer and AI judge stayed frozen. The human signal comes from a reward model fitted to HelpSteer3 preferences on Python answers. No human rated these patches.

[Study protocol, training diagram and reproduction](../../docs/repository-ppo.md) · [Aggregate JSON](summary.json) · [Optimizer steps](training.csv) · [Evaluation by issue](validation.csv)

## Evaluation on five reserved development issues

The first value in each paired column is for the coder alone and the second is for the four-role workflow. Each has 15 attempts. Changed responses count sampled token sequences that differ from the corresponding frozen response under the same prompt and seed.

| Policy | Changed responses | Valid edits | Passing edits | Issues with a pass |
|---|---:|---:|---:|---:|
| Frozen | — | 7 / 4 | 1 / 1 | 1 / 1 |
| Test PPO | 5 / 6 | 7 / 5 | 1 / 1 | 1 / 1 |
| Human proxy PPO | 4 / 5 | 7 / 6 | 1 / 1 | 1 / 1 |
| AI PPO | 4 / 8 | 7 / 5 | 1 / 1 | 1 / 1 |
| Combined PPO | 5 / 6 | 6 / 6 | 1 / 1 | 1 / 1 |

![Valid edits, passing edits and issue coverage by policy](outcomes.png)

Across all ten policy–workflow combinations, 60 of 150 attempts produced parseable changed edits. Of the others, 67 failed the format check and 23 failed syntax checks. The 60 valid attempts collapsed to 13 distinct issue–diff pairs. The ten passes represent only two distinct patches, one per workflow. Treating them as independent successes would overstate the evidence.

![Passing attempts for each reserved issue](issues.png)

Both passing pvlib edits still evaluate a division by zero before selecting a fallback. One also duplicates the end of the function and introduces an early return. Passing the selected test file does not show that all numerical edge cases are handled. The training pass on Marshmallow 1343 removed a value assignment still used later, another reason to assess regressions outside the targeted file. These concerns come from reading the diffs. I did not run additional suites.

**Follow-up on 31 December.** All three distinct passes failed [supplemental tests](../../docs/edge-checks.md) for ordinary field validation or strict zero-input arithmetic. The original scores below remain unchanged.

## What the training signals contained

| PPO reward | Valid / 36 | Attempts compared | Preference pairs | Test passes | Advantage variation within valid edits |
|---|---:|---:|---:|---:|---:|
| Test | 14 | 7 | 5 | 1 | 32.7% |
| Human proxy | 14 | 7 | 5 | 1 | 16.5% |
| AI | 15 | 9 | 6 | 1 | 39.1% |
| Combined | 14 | 7 | 5 | 1 | 17.3% |

I computed all signals on every batch for diagnostics. Only the assigned reward drove each condition. Of 144 training attempts, 57 were valid, with 18 distinct diffs. The remaining 87 included 72 format rejections and 15 syntax errors. The four training passes repeated a single Marshmallow 1343 diff. **None of the 21 pair comparisons had a passing and a failing option.** The judges could still rank failed edits, but had no direct contrast between a passing and a failing solution. In the first pydicom 901 batch both preference signals favored a patch that failed during test collection.

![Number of training edits with valid alternatives and test outcomes](feedback.png)

The common invalid-output penalty accounted for most of the variation in the centered rewards. For example, only 16.5% of the squared advantage in the human-proxy condition came from differences among valid edits. This is a descriptive decomposition, not a measure of how much each signal changed the weights.

## PPO diagnostics

![Reward, clipped policy loss, KL divergence and ratio clipping](training.png)

The 48 AdamW updates yielded four different saved adapters. I verified a nonzero effective update at all 56 targeted projections in each adapter. The highest recorded pre-step mean KL was 0.000419 nats per token, and at most 0.654% of tokens fell outside the PPO ratio bounds on an update, averaging per response. The policies stayed close to the reference on sampled prefixes. Each batch used different issues, so reward trends cannot establish convergence. The frozen comparison and test results carry more weight than the training curves.

## Interpretation and next experiment

The run demonstrates that the coder can receive PPO updates from all four signals on real repository edits. It provides no evidence of improved repair rates in this configuration. One seed, five previously studied development issues, manual localization, few valid alternatives and limited tests prevent broad conclusions about RLHF, AI feedback or multi-agent benefits. This is not an official SWE-bench score.

The next experiment should first improve the edit format on training data and increase independent rollouts per training issue. Record the number of pass–fail comparisons before scaling optimization. Add regression checks for variable binding and zero-input behavior. Then repeat the matched conditions with multiple seeds and fresh evaluation issues, keeping evaluation outcomes outside training. These are plans.
