# Regression checks on the original PPO passes

On 31 December 2026 I reran the three distinct passing edits from the [repository PPO pilot](../reports/repository-ppo/README.md) alongside both base snapshots and both reference fixes. Seven isolated Modal CPU jobs ran the original test files and one extra test per issue. All three generated edits still passed their original required tests. **None passed the additional check.** Both reference fixes passed.

| Issue and patch | Original required tests passed | Additional check |
|---|---:|---|
| Marshmallow 1343 base | 24/25 | Passed |
| Marshmallow reference | 25/25 | Passed |
| Marshmallow training edit | 25/25 | UnboundLocalError |
| pvlib 1154 base | 86/87 | FloatingPointError |
| pvlib reference | 87/87 | Passed |
| pvlib coder alone | 87/87 | FloatingPointError |
| pvlib four roles | 87/87 | FloatingPointError |

The Marshmallow check verifies that the field validator receives the converted integers 37 and 0, then ignores a missing optional field. The edit removed the assignment of `value` and still attempted to pass it to the validator. The base handled valid inputs correctly, so this is a regression.

The pvlib check calls `reindl` with zero and positive irradiance in the same array. It requires the expected outputs under NumPy's strict divide and invalid-operation settings. Both edits evaluated 0/0 before applying a fallback. The reference handled the numerical exception internally. This extra robustness requirement is stricter than checking the returned value under default NumPy settings.

Original required counts include the original target failures and tests that passed on the original base. Ten optional pvlib tests were skipped in each rerun. One unrelated angle-projection case failed on the coder-alone rerun. That case had also failed on the historical base and passed on the new base. It falls outside the original required set. The [aggregate record](../reports/edge-checks.json) keeps those counts separate.

These are retrospective checks designed after inspecting the passing diffs. They do not revise the pilot rewards or establish an independent success rate. The four training passes repeated one Marshmallow diff. Each of the two pvlib diffs appeared across five policies, including the frozen baseline. No new model generation or training occurred here.

## Reproduction

The [runner](../bench/edge_checks.py) uses the [pilot environment](repository-ppo.md), original private records at `runs/repo-ppo02` and original development tasks, controls and snapshot hashes at `runs/repair01`. The first command starts seven paid jobs in a fresh directory. The second verifies the input fingerprints and summarizes saved test records offline. Keep raw records under ignored `runs/`.

```sh
python3 -B -m bench.edge_checks runs/edge-replay --launch
python3 -B -m bench.edge_checks runs/edge-replay
```

The aggregate file is `runs/edge-replay/summary.json`. The runner rejects missing or skipped required tests, test errors, incomplete controls and changes to the original required outcomes.
