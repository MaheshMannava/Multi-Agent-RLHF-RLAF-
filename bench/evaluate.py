"""Network-isolated regression checks on SWE-bench Lite development snapshots."""
import hashlib
import json
from pathlib import Path

import modal

app = modal.App("repair-dev-checks")
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
         .pip_install("pytest==7.4.4", "numpy==1.23.5", "pandas==1.5.3",
                      "scipy==1.9.3", "requests==2.32.3", "pytz==2024.2",
                      "h5py==3.11.0", "lazy-object-proxy==1.10.0", "wrapt==1.16.0",
                      "typing-extensions==4.12.2", "setuptools==69.5.1", "packaging==24.2",
                      "python-dateutil==2.9.0.post0", "simplejson==3.19.3",
                      "pytest-mock==3.14.0", "hypothesis==6.112.2", "tomli==2.2.1",
                      "exceptiongroup==1.2.2", "dill==0.3.8")
         .run_commands("useradd -m runner"))


def cache_public_sources(sources):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    import hashlib
    folder = Path("/root/snapshots")
    folder.mkdir(exist_ok=True)

    def fetch(item):
        name, repo, commit, checksum = item
        response = requests.get(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=100)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != checksum:
            raise ValueError(f"Snapshot mismatch: {name}")
        (folder / (name + ".tar.gz")).write_bytes(response.content)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, sources))


if modal.is_local():
    folder = Path("runs/repair01")
    checksums = json.loads((folder / "snapshots.json").read_text())
    sources = [(t["instance_id"], t["repo"], t["base_commit"], checksums[t["instance_id"]])
               for t in json.loads((folder / "tasks.json").read_text())]
    image = image.run_function(cache_public_sources, args=(sources,), timeout=300)


def summarize(report):
    import xml.etree.ElementTree as ET
    root = ET.parse(report)
    result = {}
    for test in root.iter("testcase"):
        name = test.attrib.get("classname", "") + "::" + test.attrib["name"]
        state = next((tag for tag in ("failure", "error", "skipped")
                      if test.find(tag) is not None), "pass")
        if name in result:
            # JUnit may emit separate call and teardown records for one node.
            # Never let a second record mask failure or validate a broken control.
            state = "error"
        result[name] = state
    return result


def source_path(task, filename):
    import re
    root = {"marshmallow-code/marshmallow": "src/marshmallow",
            "pvlib/pvlib-python": "pvlib", "pydicom/pydicom": "pydicom",
            "pylint-dev/astroid": "astroid"}[task["repo"]]
    return (filename.startswith(root + "/") and re.fullmatch(r"[\w/]+\.py", filename)
            and "tests" not in filename.split("/") and not Path(filename).name.startswith("test_"))


@app.function(image=image, cpu=1, memory=3072, timeout=240, max_containers=8,
              scaledown_window=3, single_use_containers=True, block_network=True,
              restrict_modal_access=True, retries=0)
def isolated(name: str, archive_sha: str, task: dict, patch: str, kind: str):
    import os
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time
    import io
    start = time.monotonic()
    archive = (Path("/root/snapshots") / (name + ".tar.gz")).read_bytes()
    if hashlib.sha256(archive).hexdigest() != archive_sha:
        raise ValueError("Mounted snapshot mismatch")
    root = Path(tempfile.mkdtemp(dir="/tmp"))
    root.chmod(0o755)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(root, filter="data")
    repo, = root.iterdir()
    # Versioneer mistakes GitHub archive directory suffixes for release versions.
    if name.endswith(("-1072", "-1154")) and task["repo"] == "pvlib/pvlib-python":
        repo = repo.rename(root / "source")
    def run(args, data=None, runner=False):
        return subprocess.run(args, input=data, text=True, cwd=repo, capture_output=True,
                              env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/home/runner",
                                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": f"{repo}/src:{repo}",
                                   "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0"},
                              timeout=140, user="runner" if runner else None, errors="replace")
    def apply(diff):
        return run(["git","apply","--whitespace=nowarn","-"], diff)
    if kind == "candidate":
        checked = run(["git","apply","--numstat","-"], patch)
        changed = [line.split("\t")[-1] for line in checked.stdout.splitlines()]
        if checked.returncode or not changed or not all(source_path(task,p) for p in changed):
            return {"status":"invalid", "reason":"scope_or_format"}
    if patch:
        result = apply(patch)
        if result.returncode:
            return {"status":"invalid", "reason":"apply", "detail":result.stderr[-400:]}
    result = apply(task["test_patch"])
    if result.returncode:
        return {"status":"excluded","reason":"test_patch","detail":result.stderr[-400:]}
    files = sorted({node.split("::")[0] for node in task["FAIL_TO_PASS"]})
    report = "/home/runner/results.xml"
    args = [sys.executable, "-m", "pytest", "-o", "addopts=", "-o", "filterwarnings=",
            "--disable-warnings", "-p", "no:cacheprovider", "-q", "--junitxml="+report, *files]
    if task["repo"] == "marshmallow-code/marshmallow" and "tests/test_marshalling.py" in files:
        # Legacy Marshmallow uses the pre-3.10 spelling of collections.abc.Mapping.
        args[:3] = [sys.executable, "-c",
                    "import collections.abc, pytest, sys; "
                    "collections.Mapping = collections.abc.Mapping; "
                    "sys.exit(pytest.main(sys.argv[1:]))"]
    try:
        result = run(args, runner=True)
    except subprocess.TimeoutExpired:
        return {"status":"excluded","reason":"timeout"}
    tests = summarize(report) if Path(report).exists() else {}
    return {"status":"evaluated","code":result.returncode,"tests":tests,
            "seconds":round(time.monotonic()-start,3),
            "tail":(result.stdout+result.stderr)[-2400:]}


def targets(task, report):
    import re
    names = [node.split("::")[-1].split("[")[0] for node in task["FAIL_TO_PASS"]]
    return [key for key, state in report.items() if state == "failure" and
            key.split("::")[-1].split("[")[0] in names]


def validate(task, base, gold):
    b, g = base.get("tests",{}), gold.get("tests",{})
    required = targets(task, b)
    preserved = [k for k,v in b.items() if v=="pass"]
    valid = (base.get("code")==1 and gold.get("code") in (0,1) and required and
             all(g.get(k)=="pass" for k in required + preserved) and
             not any(state=="error" for state in list(b.values())+list(g.values())))
    return dict(status="valid" if valid else "excluded", target=required, preserved=preserved,
                base_code=base.get("code"), reference_code=gold.get("code"),
                base_failures=sum(v=="failure" for v in b.values()),
                reference_failures=sum(v=="failure" for v in g.values()))


def classify(control, result):
    if control["status"] != "valid":
        return dict(status="excluded",reason="invalid_control")
    if result.get("status")!="evaluated":
        return result
    tests = result["tests"]
    missed = sum(tests.get(k)!="pass" for k in control["target"])
    lost = sum(tests.get(k)!="pass" for k in control["preserved"])
    return dict(status="passed" if not (missed or lost) and result["code"] in (0,1) and "error" not in tests.values()
                else "failed", missed=missed, regressions=lost, code=result["code"])


@app.local_entrypoint()
def main(root: str="runs/repair01", candidates: bool=False, version: str="v1", only: str=""):
    folder = Path(root)
    if not folder.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Use runs/")
    tasks = {t["instance_id"]:t for t in json.loads((folder/"tasks.json").read_text())}
    controls = folder/"controls.json"
    outcomes = folder/"outcomes.json"
    detail = folder/("eval-"+version)
    detail.mkdir(exist_ok=True)
    def read(p):
        return json.loads(p.read_text()) if p.is_file() else {}
    def write(p, data):
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,indent=2)+"\n")
        tmp.replace(p)
    checks, scores = read(controls), read(outcomes)
    snapshots = json.loads((folder/"snapshots.json").read_text())
    jobs, keys = [], []
    def add(name, tag, patch, kind):
        archive_sha = snapshots[name]
        if kind == "candidate" and checks[name]["archive_sha256"] != archive_sha:
            raise ValueError("Control snapshot mismatch")
        task = tasks[name]
        keys.append((name,tag,kind,archive_sha,hashlib.sha256(patch.encode()).hexdigest()))
        jobs.append((name,archive_sha,{k:task[k] for k in ("repo","FAIL_TO_PASS","test_patch")},patch,kind))
    if candidates:
        items = json.loads((folder/"candidates.json").read_text())
        for c in items:
            name, tag = c["instance_id"], c["id"]
            if only and not any(part in name for part in only.split(",")):
                continue
            if checks[name]["status"]!="valid":
                scores[tag]=dict(status="excluded",reason="invalid_control")
            elif not c["patch"].strip():
                scores[tag]=dict(status="invalid",reason="empty")
            else:
                add(name,tag,c["patch"],"candidate")
        write(outcomes,scores)
    else:
        for name,task in tasks.items():
            if only and not any(part in name for part in only.split(",")):
                continue
            for kind in ("base","reference"):
                add(name,name+"-"+kind,task["patch"] if kind=="reference" else "",kind)
    print(len(jobs),"isolated jobs",flush=True)
    for key,result in zip(keys,isolated.starmap(jobs,return_exceptions=True), strict=True):
        name,tag,kind,archive_sha,patch_sha = key
        if isinstance(result,Exception):
            result = {"status":"excluded","reason":"runtime","detail":str(result)[-600:]}
        result.update(archive_sha256=archive_sha, patch_sha256=patch_sha)
        write(detail/(tag+".json"),result)
        if kind=="reference":
            base = read(detail/(name+"-base.json"))
            checks[name]=validate(tasks[name],base,result)
            checks[name].update(version=version,archive_sha256=archive_sha)
            write(controls,checks)
            print(name, checks[name]["status"], len(checks[name]["target"]), len(checks[name]["preserved"]),flush=True)
        if kind=="candidate":
            scores[tag]=classify(checks[name],result)
            write(outcomes,scores)
            print(tag,scores[tag]["status"],flush=True)
