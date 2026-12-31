# Held-out development issues

I selected ten localized issues from the [full SWE-bench development split](https://huggingface.co/datasets/SWE-bench/SWE-bench/tree/c6fe717fd7a4c3ac1daa4055a4fd082c6a1d28a2/data). The full split contains 225 issues, of which 202 are outside the 23-issue Lite development split. The [exporter](../bench/fresh.py) checks the development file hash and rejects Lite overlap. The ten reserved issues are also disjoint from the additional training pool. The benchmark test split was not used.

These issues were new to the project's model evaluation. They come from repositories seen during training. Selection favored Python fixes with manually identifiable local source regions. The marked windows use the issue descriptions and original source files. Benchmark tests and reference fixes stay outside generation prompts. The [multi-seed study](multiseed.md) evaluates frozen predictions against these controls.

## Control results

All ten base snapshots reproduced a target failure. All ten reference patches fixed the reproduced failures and preserved every initially passing test in the required set. These checks validate the evaluation environment. They do not measure model performance.

| Repository | Reserved issues | Target failures | Passing tests to preserve |
|---|---|---:|---:|
| pvlib | 1191, 1349 | 2 | 92 |
| pydicom | 1050, 1192, 1194, 1539, 1562, 1633 | 7 | 804 |
| Astroid | 1903, 2240 | 2 | 198 |
| Total | 10 | 11 | 1,094 |

Counts sum issue-specific tests. The same test can appear at multiple commits. pydicom 1194 and 1539 each retained five unrelated failures on the base and reference, so a targeted pass does not imply that the entire file passed. The [public control record](../reports/fresh-controls.json) lists source hashes, file windows and counts per issue.

In the initial five-issue setup, two pvlib snapshots had their commit hash misinterpreted as a version, and pydicom 1050 could not create temporary files beside test fixtures. I normalized pvlib's extracted folder name and permitted the unprivileged test runner to create temporary files in pydicom's fixture directory. I added five other development issues before any model scoring, then reran all 20 base and reference checks in fresh network-isolated containers. The same setup applies to candidate patches.

## Reproduction

Use the [repository environment](repository-ppo.md#reproduce-and-audit), original development input manifests in `runs/repair01` and the [cached Lite development split](repair-study.md#replication). Run from the repository root in a clean workspace. The first two preparation steps fetch the pinned public development file and source archives. The launch command starts paid Modal CPU checks. The final command verifies saved inputs and replays control classification offline.

```sh
mkdir -p runs/fresh01
curl -fLsS https://huggingface.co/datasets/SWE-bench/SWE-bench/resolve/c6fe717fd7a4c3ac1daa4055a4fd082c6a1d28a2/data/dev-00000-of-00001.parquet -o runs/fresh01/dev.parquet
.venv/bin/python -B -m bench.fresh --export
python3 -B -m bench.fresh --launch
python3 -B -m bench.fresh
```

The full cohort is stored under ignored `runs/fresh02`. The summary is `runs/fresh02/summary.json`. Keep reference code, tests, raw outcomes and model responses private.
