"""Download exact public source snapshots. Never extract or run their code here."""
import json
import hashlib
import subprocess
import concurrent.futures
from pathlib import Path

ROOT = Path("runs/repair01")


def download(row):
    path = ROOT/'snapshots'/(row['instance_id']+'.tar.gz')
    if not path.exists():
        tmp = path.with_suffix('.part')
        url = f"https://codeload.github.com/{row['repo']}/tar.gz/{row['base_commit']}"
        subprocess.run(['curl','--retry','3','-fsSL',url,'-o',str(tmp)],check=True)
        tmp.rename(path)
    print(path, path.stat().st_size, flush=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    (ROOT/'snapshots').mkdir(exist_ok=True)
    rows = json.loads((ROOT/'tasks.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        hashes = dict(zip([r['instance_id'] for r in rows],pool.map(download,rows)))
    (ROOT/'snapshots.json').write_text(json.dumps(hashes, indent=2))
