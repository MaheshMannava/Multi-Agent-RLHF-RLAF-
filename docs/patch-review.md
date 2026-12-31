# Direct human review of training patches

This offline tool prepares comparisons for a human reviewer. Exporting a packet produces zero labels. Direct reviews are separate from HelpSteer3 preferences, automated test outcomes, the frozen AI judge and the [repository PPO pilot](repository-ppo.md). The tool does not train or update a model.

## Prepare the form

Run from the repository root after the training pilot writes `rows.json`. The commands use the original 17 development tasks in `runs/repair01/tasks.json` and the 12 training IDs from [the PPO split](../training/repair_policy.py). All inputs and outputs stay private.

```sh
python3 -B -m training.patch_review export runs/signal02
```

Open `runs/signal02/review.html` locally. Only this HTML file is intended for a reviewer. It includes the public issue description, issue ID and two candidate diffs for each comparison. It excludes model identifiers, rewards, test outcomes, benchmark tests and reference patches. Issue descriptions may quote the original bug report or its traceback. The HTML escapes issue and patch text and has no network dependencies.

The exporter rejects reserved and unknown IDs, skips invalid attempts and requires the remaining records to have a passed or failed status. It deduplicates byte-identical patches within each issue and includes every unordered pair, irrespective of test outcome. It randomizes A/B order and shuffles comparisons within issues with seed 109. It interleaves issues so partial reviews can cover several bugs. Two different diffs may still implement the same fix. Every reviewer sees the same order, so position bias remains possible.

## Record and verify decisions

Choose the more correct fix that preserves existing behavior. Select **Tie** for equally good or equally poor alternatives and **Cannot assess** if evidence is insufficient. Explain each answer. Leave untouched pairs unreviewed. Avoid running the patches, looking up test results or using AI to supply judgments. Use an anonymous reviewer alias and download one response file before closing the page. Partial submissions are supported. The browser does not save a draft.

To import a genuine review, replace the example filename with the downloaded file.

```sh
python3 -B -m training.patch_review validate runs/signal02 ~/Downloads/patch-review-r01.json
```

Validation rebuilds the packet and checks its digest, comparison IDs, unique responses, alias, choices and nonempty reasons. It writes `human-<alias>.json` under the same run directory and refuses to overwrite an existing submission. The digest identifies the exact ordered comparisons. It cannot authenticate reviewer identity or prove that a human made the choices. Verify provenance before import and keep reviewer aliases unique.

Report strict A/B preferences, ties, abstentions and unreviewed pairs separately. A tie or abstention supplies no winning patch. Repeated comparisons sharing the same issue or patch are correlated. Report issue coverage alongside counts.

After verifying the responses, follow the [issue-held-out calibration guide](calibration.md).

## Offline checks

```sh
python3 -B -m unittest discover -s tests -p test_patch_review.py -v
```

These tests use synthetic fixtures. They supply no research labels.
