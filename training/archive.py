"""Export allowlisted measurements only from local workflow logs."""
import csv
import hashlib
import json
from pathlib import Path


def export():
    with Path("reports/repair.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("task run model workflow completion_cap status original_status seconds input_tokens output_tokens log_sha256".split())
        for path in sorted(Path("experiments").glob("*/results/*/run.json")):
            raw = path.read_bytes()
            row = json.loads(raw)
            original = (row.get("evaluation") or {}).get("status", row["status"])
            revised = path.parent / "re_evaluation_syntax/result.json"
            status = json.loads(revised.read_text())["status"] if revised.exists() else original
            usage = [r.get("usage") or {} for r in row["roles"]]
            writer.writerow([row["instance_id"], path.parent.name, row["model"], row["workflow"],
                             row.get("completion_budget"), status, original, row["elapsed_seconds"],
                             *(sum(u.get(k, 0) for u in usage) for k in ("prompt_tokens", "completion_tokens")),
                             hashlib.sha256(raw).hexdigest()])


if __name__ == "__main__":
    export()
