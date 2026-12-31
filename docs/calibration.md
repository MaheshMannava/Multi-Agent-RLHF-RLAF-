# Calibrating the frozen AI judge against human patch reviews

This offline analysis uses the [blinded patch form](patch-review.md) and the [frozen judge cache](signal.md). A preflight matched all 109 pairs across 11 issues. No direct human ratings were available at that check, so no calibrated model or human agreement score exists yet. The remaining training issue supplied only one distinct edit.

## Collect and check ratings

1. Open `runs/signal02/review.html` locally. Ask each human reviewer to give their own answers and reasons, using a distinct anonymous alias. A partial review spanning several issues is useful because the form interleaves issues.
2. Verify the provenance of each download, then import it once using the [validation command](patch-review.md#record-and-verify-decisions). Keep the original packet and responses private. The software checks consistency but cannot verify who supplied the decisions.
3. Run the command below from the project root. It needs the original development inputs, verified controls and archives under `runs/repair01`. It makes no model calls and writes no files.

```sh
python3 -B -m training.calibrate runs/signal02
```

The command rebuilds the packet, revalidates each `human-<alias>.json` and matches each comparison to the cached judge by abbreviated issue text and both diffs. It corrects the sign if the form reversed the order. Only explicit A/B choices contribute targets. Ties, abstentions, and pairs with no responses are counted separately. No test scores, proxy predictions or AI decisions supply labels.

## Method and interpretation

The raw probability for the displayed patch A is the sigmoid of the order-balanced judge margin. For probability p, the adjusted probability is 0.5 + c × (p − 0.5). A single factor c between zero and one can reduce overconfidence while preserving symmetry when the patches swap. It cannot amplify confidence or correct an inverted ranking. At zero the judge is indifferent.

For each issue with strict ratings, fit c on all other rated issues by minimizing the mean squared probability error (Brier score). For each pair, y is the fraction of strict reviewers choosing A. Divide the weighted mean of (p − 0.5)(y − 0.5) by the weighted mean of (p − 0.5)² and clip to [0, 1]. A zero denominator gives zero. Reviewers contribute equally within each pair, pairs equally within each issue and issues equally overall.

The output compares raw and adjusted Brier scores on held-out issues. Lower is better. It scores against individual binary decisions, including disagreements. Raw agreement gives half credit to judge ties. The separate full-data factor uses every rated issue for a possible future deployment and never enters held-out scoring. The command does not change PPO rewards. With fewer than two issues containing strict decisions, it reports coverage only.

These folds share reviewers and repositories and use previously studied development issues. A small or self-selected sample may misrepresent broader preferences. Treat the analysis as exploratory. The [unit tests](../tests/test_calibrate.py) use synthetic fixtures only.
