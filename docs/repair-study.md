# Repository study protocol

I selected all 17 development issues from Marshmallow, pvlib, pydicom and Astroid in SWE-bench Lite. This is development work. It includes the two Marshmallow issues I used previously. I keep the benchmark test split untouched. My aim is to separate generating a passing patch from selecting one.

I manually localize one source region from each issue and the source at its base commit. Both arms see the same numbered excerpt. This removes file search from the comparison. The generator receives no reference fixes, benchmark test patches or test results. Each sample proposes one contiguous replacement. I require valid line bounds within the excerpt, a change to the source and parseable Python. No repairs or retries based on test feedback.

For each issue I sample Qwen2.5-Coder-7B-Instruct with seeds 11, 23 and 37, temperature 0.65 and top-p 0.95. The single request has 1,024 output tokens. The team splits 1,024 between planning (128), investigation (128), coding (640) and review (128). The final review records comments before testing and cannot change the candidate. Input usage differs. I record total tokens per workflow and batch durations separately. Unlike the earlier pilot the coder edits numbered lines and evaluation happens after generation.

Primary selection outcome is the fraction of issues where the reviewer selects a passing patch among issues with at least two distinct candidates and at least one passing patch. I also report the harder subset with both passing and failing candidates and the uniform random expectation per issue. Each issue counts once after averaging across reviewer seeds. Generation outcomes include pass per attempted sample and issues with any passing sample per workflow. Failed generation remains in the denominator. I exclude broken evaluation setups and report coverage. Reference and no-op checks do not count as generated solutions. All outcomes are for the selected regression tests only.

## Generation checkpoint

The numbered-line run produced 40 parseable patches from 102 proposals, including one duplicate. Syntax errors accounted for 48 rejections. I prepared a separate literal-edit prompt but did not run it. The current validator supports numbered edits only. See [generation counts](../reports/repair-generation.json). Validity measures format and syntax only. The [completed evaluation](#observed-results-on-28-december-2026) used the numbered edits.

## Evaluation environment

Modal's image builder rejected the originally planned Python 3.9 environment before execution. The CPU evaluator uses Python 3.11 and pandas 1.5.3. For Marshmallow 1343 the runner restores the legacy `collections.Mapping` name from `collections.abc.Mapping`. For pvlib 1072 and 1154 the runner renames the extracted directory to `source` so Versioneer does not treat the commit hash as a package version. These adjustments apply equally to base, reference and generated patches. Each job checks out the same archived source by SHA-256 and runs the test files named by FAIL_TO_PASS in a fresh network-isolated container.

The base must reproduce a target failure. The reference must fix the target failures and preserve the tests passing on the base. The candidate must do the same. Unrelated existing failures can remain. The original control run sent archives as function arguments. For the three repeated controls and all candidate runs, the image build fetched public GitHub archives by commit. Their SHA-256 hashes matched the saved snapshots both at build time and at evaluation. No generated code runs during the build. The 40 nonempty attempts include one repeated diff and are scored separately, with agreement checked when reporting.

## Replication

Use a fresh checkout and an empty `runs/repair01`. Install the [local requirements](../requirements.txt) in the virtual environment and the [Modal client](../training/requirements-modal.txt) and NumPy in the client environment. The task exporter expects a single cached development Arrow file from the Hugging Face datasets library. The download step fetches public GitHub source archives. The generation command uses paid Modal GPU compute.

```sh
mkdir -p runs/repair01
.venv/bin/python -c 'from datasets import load_dataset; load_dataset("SWE-bench/SWE-bench_Lite", split="dev")'
.venv/bin/python -B -m bench.tasks
.venv/bin/python -B -m bench.download
.venv/bin/python -B -m bench.context
python3 -B -m modal run bench/generate.py
.venv/bin/python -B -m bench.patches
```

For blinded ranking, prepare the [expanded reviewer weights](extension.md#reproduction-and-outputs) and follow [the ranking procedure](bench-ranking.md). Controls and candidate checks use billed Modal CPUs. Ranking uses a billed GPU unless the feature cache exists. Keep evaluation details and decisions under ignored `runs/`.

```sh
python3 -B -m modal run bench/evaluate.py --version clean
python3 -B -m bench.rank runs/repair01 --trained runs/expanded01
python3 -B -m modal run bench/evaluate.py --version clean --candidates
.venv/bin/python -B -m bench.report runs/repair01 runs/repair-replay
.venv/bin/python -B -m bench.plot runs/repair-replay
```

## Observed results on 28 December 2026

The [issue table](../reports/repair01/issues.csv) and [summary](../reports/repair01/summary.json) cover all 17 development issues. Controls used v1 for 14 issues and v2 for Marshmallow 1343 and pvlib 1072 and 1154. All candidate records used v2. After the initial Modal client logged shutdown warnings, I checked the complete set of saved records, replayed the control and candidate decisions and verified the patch and snapshot hashes. A replay from the cached 59 pair comparisons matched all six sets of reviewer decisions.

| Workflow | Passing attempts | Issues with a pass | Input tokens | Output tokens |
|---|---:|---:|---:|---:|
| Single request | 3/51 | 2/17 | 110,667 | 2,343 |
| Four roles | 1/51 | 1/17 | 459,737 | 18,093 |

Single requests passed pvlib 1154 twice and pydicom 1694 once. Four roles passed pvlib 1072 once. All four passed the complete selected files. The two passing pvlib 1154 diffs differ only in blank-line handling. They count separately under the prespecified byte comparison. Reviewers therefore had two equivalent passing options out of six on that issue.

The [blinded selection results](../reports/repair01/selection.png) use only those three issues. Supervised and reward-model heads each selected a passing diff 40.0% of the time after averaging over seeds and issues. Uniform random expectation and combined PPO were 33.3%, AI PPO 26.7%, human PPO 13.3% and frozen 0%. Every method missed pydicom 1694. Three issues provide too little evidence to identify a better reviewer.

Astroid 1268 and 1333 each had an unrelated failure on both base and reference. Astroid 1866 had two failing cases of the same target function and the evaluator required both to pass. Pydicom 901 had no passing base tests to preserve. Its three nonempty attempts introduced undefined names during collection and counted as failures. These results apply only to the selected files and environments. Full repository suites and the benchmark test split were not run.
