"""Additional training issues localized from issue descriptions and base source."""
from bench import fresh
from bench.expand_data import ROOT

# One contiguous replacement per issue. Order prioritizes localized edits.
# No test counts or generated patch outcomes determine ordering.
CANDIDATES = {
    "pvlib__pvlib-python-1216": ("pvlib/pvsystem.py", 1993, 1998),
    "pvlib__pvlib-python-1224": ("pvlib/pvsystem.py", 214, 214),
    "pvlib__pvlib-python-1239": ("pvlib/irradiance.py", 1128, 1129),
    "pydicom__pydicom-1048": ("pydicom/filereader.py", 831, 839),
    "pydicom__pydicom-1069": ("pydicom/pixel_data_handlers/util.py", 116, 116),
    "marshmallow-code__marshmallow-1164": ("src/marshmallow/fields.py", 444, 448),
    "marshmallow-code__marshmallow-1252": ("src/marshmallow/utils.py", 286, 289),
    "marshmallow-code__marshmallow-1810": ("src/marshmallow/fields.py", 417, 420),
    "pydicom__pydicom-800": ("pydicom/uid.py", 286, 287),
    "pydicom__pydicom-944": ("pydicom/values.py", 410, 411),
    "pydicom__pydicom-1458": ("pydicom/pixel_data_handlers/numpy_handler.py", 287, 290),
    "pydicom__pydicom-1608": ("pydicom/dataelem.py", 516, 517),
    "pydicom__pydicom-1365": ("pydicom/valuerep.py", 134, 137),
    "marshmallow-code__marshmallow-1229": ("src/marshmallow/fields.py", 581, 584),
    "pydicom__pydicom-1375": ("pydicom/valuerep.py", 69, 70),
    "pvlib__pvlib-python-1213": ("pvlib/scaling.py", 217, 226),
}


# Freeze the actual cohort so a later control change cannot silently substitute issues.
TRAIN = tuple(uid for uid in CANDIDATES
              if uid.rsplit("-", 1)[1] not in {"1048", "1458", "1375", "1213"})


def choose(controls):
    selected = [u for u in CANDIDATES if controls[u]["status"] == "valid"][:12]
    if len(selected) != 12 or set(selected).intersection(fresh.WINDOWS):
        raise ValueError("Need twelve validated, disjoint training issues")
    return tuple(selected)


def prepare():
    train = choose(fresh.read(ROOT/"controls.json"))
    if train != TRAIN:
        raise ValueError("Expansion cohort changed")
    return fresh.prepare(ROOT, {u:CANDIDATES[u] for u in train})


def summary(controls):
    """Public control counts without test IDs, issue text, or reference code."""
    selected = choose(controls)
    rows = {}
    for uid, control in controls.items():
        rows[uid] = dict(status=control["status"], selected=uid in selected,
                         localized=uid in CANDIDATES, targets=len(control["target"]),
                         preserved=len(control["preserved"]),
                         base_failures=control["base_failures"],
                         reference_failures=control["reference_failures"])
    return dict(screened=len(rows), valid=sum(r["status"] == "valid" for r in rows.values()),
                training=len(selected), issues=rows)


if __name__ == "__main__":
    import argparse
    import json
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--launch", action="store_true", help="Launch any missing controls on Modal")
    args = cli.parse_args()
    if not args.launch:
        for uid in fresh.read(ROOT/"snapshots.json"):
            for label in ("base", "reference"):
                if not (ROOT/"eval-full"/f"{uid}-{label}.json").is_file():
                    raise ValueError("Incomplete controls. Use --launch to run missing jobs.")
    result = summary(fresh.controls(ROOT))
    fresh.write(ROOT/"summary.json", result)
    print(json.dumps(result, indent=2))
