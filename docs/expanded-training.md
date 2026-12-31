# Additional repository training issues

The [training pool](../bench/expand_data.py) starts with 19 issues on the full SWE-bench development split, covering Marshmallow, pvlib and pydicom. The exporter verifies the full development data checksum, rejects overlap with the entire 23-issue Lite development split, and saves public snapshots by commit. The original 12 training and five reserved Lite issues therefore remain separate. The [selection code](../bench/expand.py) also rejects overlap with the independent full development evaluation cohort.

I selected contiguous edit windows from issue text and base source for 16 candidates. Three other candidate issues (Marshmallow 1524, 1702 and 2123) appeared to involve changes across several regions, so I retained them for control checks only. The fixed priority list favors localized edits. The final training cohort takes the first 12 entries whose controls reproduce a target failure and whose reference fixes pass those targets and preserve previously passing tests. This design favors localized issues and cannot estimate performance across all development issues.

## Observed controls

The 38 isolated CPU evaluations yielded 17 valid base/reference pairs out of 19. I excluded pydicom 1048 after a base collection error and pydicom 1458 because the reference left one of two reproduced target failures unresolved. Among the 14 localized candidates with valid controls, pydicom 1375 and pvlib 1213 fell outside the 12-issue cap. The [aggregate record](../reports/expanded-training.json) includes all 19 candidates.

| Repository | Additional training issues | Target failures | Passing tests to preserve |
|---|---|---:|---:|
| Marshmallow | 1164, 1229, 1252, 1810 | 11 | 310 |
| pydicom | 800, 944, 1069, 1365, 1608 | 43 | 822 |
| pvlib | 1216, 1224, 1239 | 4 | 555 |
| Total | 12 | 58 | 1,687 |

These counts sum issue-specific test nodes across source snapshots. Two pydicom 1069 failures and one pvlib 1239 failure persisted on the reference and were outside the targeted requirements. The [multi-seed study](multiseed.md) combines these 12 issues with the original 12 training cases and reserves a [separate evaluation cohort](fresh.md).

## Controls and reproduction

Prerequisites include the [pinned full development Parquet file](fresh.md#reproduction) at `runs/fresh01/dev.parquet`, the cached Lite development Arrow file, and the [original evaluation setup](repair-study.md). Use the following commands from the project root.

```sh
.venv/bin/python -B -m bench.expand_data
python3 -B -m bench.expand --launch
python3 -B -m bench.expand
```

The exporter downloads public GitHub snapshots. The launch command runs up to 38 paid, isolated CPU checks with the shared [development runner](../bench/fresh.py). The last command rechecks the raw control records offline. The aggregate is written to `runs/expand03/summary.json`. The runner verifies public source hashes, gives each check a separate network-isolated container, and invokes pytest as an unprivileged user. It normalizes pvlib's extracted folder name for Versioneer and permits temporary fixture copies in pydicom's sample data directory.

Base and reference checks measure whether the evaluation setup can distinguish an unchanged snapshot from the dataset fix. Their outcomes are separate from model performance. The generator receives the abbreviated issue, source path and marked base source only. Keep the original archives, benchmark rows and test output under ignored `runs/`.
