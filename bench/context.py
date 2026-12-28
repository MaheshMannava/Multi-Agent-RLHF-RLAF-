"""Manual localization for the development comparison. No tests or answers."""
import json
from pathlib import Path
import tarfile

ROOT = Path("runs/repair01")
REGIONS = {
    1343: ("src/marshmallow/schema.py",830,933),
    1359: ("src/marshmallow/fields.py",1040,1160),
    1072: ("pvlib/temperature.py",525,661),
    1154: ("pvlib/irradiance.py",793,902),
    1606: ("pvlib/tools.py",302,405),
    1707: ("pvlib/iam.py",94,237),
    1854: ("pvlib/pvsystem.py",160,261),
    1139: ("pydicom/valuerep.py",609,802),
    1256: ("pydicom/jsonrep.py",82,254),
    1413: ("pydicom/dataelem.py",417,566),
    1694: ("pydicom/dataset.py",2460,2549),
    901: ("pydicom/config.py",1,160),
    1196: ("astroid/nodes/node_classes.py",2235,2395),
    1268: ("astroid/nodes/as_string.py",445,551),
    1333: ("astroid/modutils.py",253,400),
    1866: ("astroid/brain/brain_builtin_inference.py",865,985),
    1978: ("astroid/raw_building.py",412,505),
}


def source(uid):
    name, start, end = REGIONS[int(uid.split('-')[-1])]
    with tarfile.open(ROOT/'snapshots'/f'{uid}.tar.gz') as tar:
        entry, = [x for x in tar if x.isfile() and x.name.partition('/')[2] == name]
        lines = tar.extractfile(entry).read().decode().splitlines(keepends=True)
    return name, start, min(end, len(lines)), lines


def public(row):
    uid = row["instance_id"]
    path, start, end, lines = source(uid)
    issue = row["problem_statement"]
    if len(issue)>3500:
        issue = issue[:1800]+"\n...\n"+issue[-1700:]
    snippet = "".join(f"{i}|{lines[i-1]}" for i in range(start, end+1))
    return dict(instance_id=uid,context=f"Issue:\n{issue}\nSource {path} (line|text):\n{snippet}")


if __name__ == "__main__":
    inputs = [public(r) for r in json.loads((ROOT/"tasks.json").read_text())]
    print([(x["instance_id"],len(x["context"])) for x in inputs])
    with (ROOT/"inputs.json").open("x") as stream:
        json.dump(inputs,stream)
