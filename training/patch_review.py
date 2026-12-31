"""Prepare blinded training patch comparisons and verify explicit human responses."""
import argparse
import hashlib
import html
import itertools
import json
import random
import re
from pathlib import Path

from training.repair_policy import ROOT, split


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pairs(tasks, rows):
    batches, _ = split(t["instance_id"] for t in tasks)
    pools = {uid: set() for batch in batches for uid in batch}
    issues = {t["instance_id"]: t["problem_statement"] for t in tasks}
    for row in rows:
        uid, patch = row["uid"], row["patch"]
        if uid not in pools:
            raise ValueError("Only training issues may enter review")
        status = row["result"]["status"]
        if status == "invalid":
            continue
        if status not in ("passed", "failed") or not isinstance(patch, str) or not patch.strip():
            raise ValueError("Expected a scored patch")
        pools[uid].add(patch)

    rng = random.Random(109)
    groups = []
    for uid, patches in pools.items():
        group = []
        for a, b in itertools.combinations(sorted(patches), 2):
            if rng.getrandbits(1):
                a, b = b, a
            item = dict(uid=uid, issue=issues[uid], A=a, B=b)
            group.append(dict(id=digest(item), **item))
        rng.shuffle(group)
        groups.append(group)
    # Round-robin so that a partial first pass covers multiple issues.
    return [p for round_ in itertools.zip_longest(*groups) for p in round_ if p]


def render(items):
    if not items:
        raise ValueError("No training issues have two distinct scored patches")
    cards = []
    for n, p in enumerate(items, 1):
        cards.append(f"""
<details data-id="{p['id']}">
<summary>{n}. {html.escape(p['uid'])}</summary>
<pre>{html.escape(p['issue'])}</pre>
<div class="grid"><div><b>Patch A</b><pre>{html.escape(p['A'])}</pre></div>
<div><b>Patch B</b><pre>{html.escape(p['B'])}</pre></div></div>
<label>Decision <select><option value="">Unreviewed</option>
<option>A</option><option>B</option><option value="tie">Tie</option>
<option value="abstain">Cannot assess</option></select></label>
<label>Reason <textarea rows="3"></textarea></label>
</details>""")
    return (Path(__file__).with_name("patch_review.html").read_text()
            .replace("PACKET_HASH", digest(items)).replace("REVIEW_CARDS", "".join(cards)))


def validate(items, data):
    if set(data) != {"packet", "reviewer", "responses"} or data["packet"] != digest(items):
        raise ValueError("Unrecognized or stale review packet")
    reviewer = data["reviewer"]
    if not isinstance(reviewer, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", reviewer):
        raise ValueError("Expected a short reviewer alias")
    if not isinstance(data["responses"], list) or not data["responses"]:
        raise ValueError("No responses")
    remaining = {p["id"]: p for p in items}
    records = []
    for response in data["responses"]:
        if set(response) != {"id", "choice", "reason"}:
            raise ValueError("Unexpected response fields")
        item = remaining.pop(response["id"], None)
        choice, reason = response["choice"], response["reason"]
        if item is None or choice not in ("A", "B", "tie", "abstain"):
            raise ValueError("Unknown or repeated comparison or invalid choice")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A reason is required for each response")
        records.append(dict(**item, choice=choice, reason=reason.strip(), reviewer=reviewer,
                            packet=data["packet"], label_source="human"))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("export", "validate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("run", type=Path)
        if name == "validate":
            cmd.add_argument("answers", type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    if Path("runs").resolve() not in root.parents:
        parser.error("Use an ignored run directory")
    try:
        items = pairs(json.loads((ROOT / "tasks.json").read_text()),
                      json.loads((root / "rows.json").read_text()))
        if args.action == "export":
            path = root / "review.html"
            content = render(items)
            print(len(items), "blinded comparisons")
        else:
            records = validate(items, json.loads(args.answers.read_text()))
            path = root / f"human-{records[0]['reviewer']}.json"
            content = json.dumps(records, indent=2) + "\n"
            print(len(records), "responses,", sum(r["choice"] in ("A", "B") for r in records),
                  "strict preferences")
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
        print("Saved", path)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
