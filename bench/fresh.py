"""Separate full SWE-bench development cohort. No benchmark test split."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("runs/fresh02")
PARQUET = Path("runs/fresh01/dev.parquet")
SHA = "7812438935be9cbe36049b93c73412d523fb07251bd255813168c38c5fc92454"
WINDOWS = {
    "pvlib__pvlib-python-1191": ("pvlib/irradiance.py", 180, 183),
    "pvlib__pvlib-python-1349": ("pvlib/spectrum/spectrl2.py", 360, 363),
    "pydicom__pydicom-1050": ("pydicom/dataelem.py", 744, 746),
    "pydicom__pydicom-1192": ("pydicom/charset.py", 638, 643),
    "pydicom__pydicom-1194": ("pydicom/filewriter.py", 91, 95),
    "pydicom__pydicom-1539": ("pydicom/filewriter.py", 275, 275),
    "pydicom__pydicom-1562": ("pydicom/datadict.py", 422, 422),
    "pydicom__pydicom-1633": ("pydicom/valuerep.py", 877, 892),
    "pylint-dev__astroid-1903": ("astroid/brain/brain_builtin_inference.py", 953, 959),
    "pylint-dev__astroid-2240": ("astroid/nodes/node_classes.py", 784, 784),
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Changed inputs or outputs at {path}")
        return
    with path.open("x") as f:
        json.dump(value,f,allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(root=ROOT, ids=WINDOWS):
    import pyarrow.parquet as pq
    from datasets import Dataset
    if Path("runs").resolve() not in root.resolve().parents or sha(PARQUET) != SHA:
        raise ValueError("Use the pinned full dev data and an ignored folder")
    cache = Path.home()/".cache/huggingface/datasets/SWE-bench___swe-bench_lite"
    arrow, = cache.glob("*/*/*/*dev*.arrow")
    lite = set(Dataset.from_file(str(arrow))["instance_id"])
    keys = ["instance_id","repo","base_commit","problem_statement","patch","test_patch","FAIL_TO_PASS"]
    rows = [r for r in pq.read_table(PARQUET, columns=keys).to_pylist() if r["instance_id"] in ids]
    if len(lite) != 23 or lite.intersection(ids) or len(rows) != len(ids):
        raise ValueError("Must be distinct full dev issues outside Lite")
    folder = root/"snapshots"
    folder.mkdir(parents=True,exist_ok=True)
    write(root/"tasks.json",rows)

    def fetch(t):
        uid = t["instance_id"]
        path = folder/(uid+".tar.gz")
        if not path.exists():
            url = f"https://codeload.github.com/{t['repo']}/tar.gz/{t['base_commit']}"
            tmp = path.with_suffix(".part")
            subprocess.run(["curl","-fsSL","--retry","3",url,"-o",str(tmp)],check=True)
            tmp.rename(path)
        return uid, sha(path)

    with ThreadPoolExecutor(max_workers=5) as pool:
        write(root/"snapshots.json",dict(pool.map(fetch,rows)))


def worker(name, archive, task, patch, kind):
    """Apply compatibility fixes immediately after the original safe extraction."""
    import os
    import pwd
    from unittest.mock import patch as override
    from bench.evaluate import isolated

    extract = tarfile.TarFile.extractall

    def unpack(tar, path, **kwargs):
        extract(tar, path, **kwargs)
        repo, = Path(path).iterdir()
        if task["repo"] == "pvlib/pvlib-python":
            # Versioneer otherwise mistakes the SHA suffix for a package version.
            repo.rename(Path(path)/"source")
        if task["repo"] == "pydicom/pydicom":
            # Deferred-read fixtures create temporary copies beside sample DICOMs.
            samples = repo/"pydicom/data/test_files"
            if samples.is_dir() and samples.resolve().is_relative_to(repo.resolve()):
                os.chown(samples, pwd.getpwnam("runner").pw_uid, -1)

    with override.object(tarfile.TarFile, "extractall", unpack):
        return isolated.local(name, archive, task, patch, kind)


def score(jobs, root=ROOT):
    """Run one fresh network-isolated container per check with public sources only."""
    import modal
    from bench.evaluate import image, cache_public_sources
    jobs = list(jobs)
    if not jobs:
        return []
    hashes = read(root/"snapshots.json")
    for uid, archive, *_ in jobs:
        if hashes[uid] != archive:
            raise ValueError("Snapshot hash mismatch")
    sources = []
    for t in read(root/"tasks.json"):
        uid = t["instance_id"]
        path = root/"snapshots"/(uid+".tar.gz")
        if sha(path) != hashes[uid]:
            raise ValueError("Corrupt archive")
        sources.append((uid,t["repo"],t["base_commit"],hashes[uid]))
    image = image.run_function(cache_public_sources,args=(sources,),timeout=300).add_local_python_source("bench")
    app = modal.App("expanded-dev-evaluation")
    check = app.function(image=image, cpu=1, memory=3072, timeout=240, max_containers=8,
                         scaledown_window=3, single_use_containers=True, block_network=True,
                         restrict_modal_access=True, retries=0)(worker)
    with app.run():
        return list(check.starmap(jobs))


def spec(t):
    return {k:t[k] for k in ("repo","test_patch","FAIL_TO_PASS")}


def controls(root=ROOT):
    from bench.evaluate import validate
    tasks = read(root/"tasks.json")
    hashes = read(root/"snapshots.json")
    jobs = [(t["instance_id"],hashes[t["instance_id"]],spec(t),patch,label)
            for t in tasks for label,patch in [("base",""),("reference",t["patch"])]]
    folder = root/"eval-full"
    folder.mkdir(exist_ok=True)

    def output(job):
        return folder/(job[0]+"-"+job[-1]+".json")

    missing = [job for job in jobs if not output(job).exists()]
    if missing:
        for job, result in zip(missing,score(missing,root),strict=True):
            result.update(archive_sha256=job[1],patch_sha256=hashlib.sha256(job[3].encode()).hexdigest())
            write(output(job),result)
    result = {}
    for i,t in enumerate(tasks):
        uid = t["instance_id"]
        pair = []
        for job in jobs[2*i:2*i+2]:
            raw = read(output(job))
            if raw["archive_sha256"] != job[1] or raw["patch_sha256"] != hashlib.sha256(job[3].encode()).hexdigest():
                raise ValueError("Control input changed")
            pair.append(raw)
        c = validate(t,*pair)
        c.update(archive_sha256=hashes[uid],version="full")
        print(uid,c["status"],len(c["target"]),len(c["preserved"]),flush=True)
        result[uid] = c
    write(root/"controls.json",result)
    return result


def prepare(root=ROOT, windows=WINDOWS):
    """Return valid localized cases, isolated check inputs and base source snapshots."""
    controls_by_id = read(root/"controls.json")
    hashes = read(root/"snapshots.json")
    tasks = {t["instance_id"]: t for t in read(root/"tasks.json")}
    cases, tests, sources = {}, {}, {}
    for uid,(name,a,b) in windows.items():
        t, c = tasks[uid], controls_by_id[uid]
        if c["status"] != "valid":
            continue
        path = root/"snapshots"/(uid+".tar.gz")
        if not sha(path) == hashes[uid] == c["archive_sha256"]:
            raise ValueError("Snapshot mismatch")
        with tarfile.open(path) as tar:
            entry, = [x for x in tar if x.isfile() and x.name.partition("/")[2] == name]
            lines = tar.extractfile(entry).read().decode().splitlines(keepends=True)
        if not 1 <= a <= b <= len(lines):
            raise ValueError("Window outside file")
        issue = t["problem_statement"]
        if len(issue)>2700:
            issue = issue[:1800]+"\n...\n"+issue[-900:]
        context = ("".join(lines[max(a-23,0):a-1])+"<EDIT>\n"+"".join(lines[a-1:b])+
                   "</EDIT>\n"+"".join(lines[b:b+14]))
        cases[uid] = dict(issue=issue,prompt=f"Issue:\n{issue}\nFile {name}:\n{context}")
        tests[uid] = (hashes[uid],spec(t),c)
        sources[uid] = (name,a,b,lines)
    return cases, tests, sources


def summary(verified):
    tasks = {r["instance_id"]: r for r in read(ROOT/"tasks.json")}
    if set(tasks) != set(WINDOWS) or set(verified) != set(WINDOWS):
        raise ValueError("Incorrect fresh cohort")
    rows = {}
    for uid, c in verified.items():
        rows[uid] = dict(commit=tasks[uid]["base_commit"], archive_sha256=c["archive_sha256"],
                         window=list(WINDOWS[uid]), status=c["status"], target=len(c["target"]),
                         preserved=len(c["preserved"]), base_failures=c["base_failures"],
                         reference_failures=c["reference_failures"])
    return dict(dataset="SWE-bench/SWE-bench",split="dev",parquet_sha256=SHA,
                screened=len(verified),valid=sum(c["status"]=="valid" for c in verified.values()),
                issues=rows)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export",action="store_true",help="Fetch pinned public snapshots")
    cli.add_argument("--launch",action="store_true",help="Run missing controls on paid Modal CPUs")
    args = cli.parse_args()
    if args.export:
        export()
    else:
        if not args.launch:
            for uid in WINDOWS:
                for label in ("base","reference"):
                    if not (ROOT/"eval-full"/f"{uid}-{label}.json").is_file():
                        raise ValueError("Incomplete controls. Use --launch to run missing jobs.")
        report = summary(controls())
        write(ROOT/"summary.json",report)
        print(report["valid"],"verified controls")
