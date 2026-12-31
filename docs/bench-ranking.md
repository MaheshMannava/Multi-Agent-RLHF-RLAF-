# Blinded patch selection

I pool the single-request and four-role candidates for each issue. The generation step has already rejected malformed edits. I keep nonempty diffs without looking at test results. I count byte-identical diffs once per issue and keep the smallest candidate ID as their representative. Candidate IDs carry workflow information, so I use a hash of the patch text for ordering and tie-breaking. A selection credits the patch, regardless of which workflow produced it.

Only the issue description and the two diffs enter each model prompt. The GPU receives those fields and an opaque comparison digest. I keep generator records, reference fixes, tests and all outcome information out of the prompts. The ranker loads the local task file and extracts only the instance ID and problem statement from each benchmark row. It does not load the evaluator results.

## How I rank a set

1. I compare every distinct pair in both orders using the frozen Qwen2.5-Coder-1.5B-Instruct model from the [reviewer experiment](extension.md). I keep the same prompt template and model revision. I allow up to 8,192 tokens for patch comparisons. If either ordering exceeds this limit, I exclude the issue from ranking to avoid an incomplete tournament.
2. The frozen score is half the difference between the two A-minus-B logit margins. I subtract the reversed final hidden state from the original and normalize that difference to unit length. This gives me the same representation used to train the five sets of decision weights.
3. I replay the supervised head and the human, AI and combined PPO heads by adding each learned linear score to the frozen margin. For the pairwise reward model I use its learned score alone. Positive means the first patch wins. Each win earns one point and a zero margin gives both patches half a point.
4. I choose the highest total per method and seed. Cycles and ties resolve to the smallest SHA-256 digest of the patch. The frozen model has one result, the other five methods have one per training seed (11, 23, 37, 51, 79). I select a sole candidate automatically and leave selections empty for issues with no candidates. Neither case measures ranking ability.

## Run

From the repository root I use a Python environment containing Modal and NumPy. The command requires the local expansion weights and the prepared issue and candidate files. The first call uses a paid Modal A100. The command creates both ranking files exclusively. For offline replay, copy `tasks.json`, `candidates.json` and `rank-features.json.gz` from the saved run into a fresh directory under `runs/`, then use that directory in place of `runs/repair01`. An absent cache triggers paid compute.

```sh
python3 -B -m bench.rank runs/repair01 --trained runs/expanded01
.venv/bin/python -B -m unittest discover -s tests -p test_bench_rank.py
```

Within the ignored run directory, `rankings.json` maps issue and method to top candidate IDs. `rank-details.json` records the representative IDs, duplicate groups, pair indices, vote tables, seeds, model revision and weight file checksums. The cached raw GPU features are in `rank-features.json.gz`. The [study protocol](repair-study.md) defines the issue-level evaluation after rankings are frozen.
