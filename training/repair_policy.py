"""Data and objective for the localized repository PPO development pilot."""
import hashlib
import json
import random
import textwrap
from itertools import combinations
from statistics import mean

from bench.context import ROOT, source
from bench.patches import decode

# Inclusive edit windows selected manually from base code and issue descriptions.
WINDOWS = {
    1343: (893, 896), 1359: (1115, 1119), 1072: (602, 602), 1154: (889, 889),
    1606: (358, 359), 1707: (216, 216), 1854: (223, 228), 1139: (750, 751),
    1256: (227, 230), 1413: (439, 442), 1694: (2495, 2500), 901: (64, 68),
    1196: (2362, 2366), 1268: (458, 460), 1333: (267, 270),
    1866: (957, 957), 1978: (474, 474),
}
ARMS = ("test", "human", "ai", "combined")
SEED = 19
SAMPLES = 3
UPDATES = 3
BUDGET = 128
LR = 3e-5
BETA = 0.05
CLIP = .2


def split(ids):
    ids = sorted(ids)
    if len(ids) != 17 or len(set(ids)) != 17:
        raise ValueError("Expected 17 distinct development issues")
    rng = random.Random(SEED)
    validation = rng.sample(ids, 5)
    train = [x for x in ids if x not in validation]
    rng.shuffle(train)
    return [train[i:i+3] for i in range(0, 12, 3)], validation


def prepare():
    def read(name):
        return json.loads((ROOT / (name + ".json")).read_text())
    controls, snapshots = read("controls"), read("snapshots")
    cases, tests, sources = {}, {}, {}
    for t in read("tasks"):
        uid = t["instance_id"]
        sha = hashlib.sha256((ROOT / "snapshots" / (uid + ".tar.gz")).read_bytes()).hexdigest()
        c = controls[uid]
        if c["status"] != "valid" or sha != snapshots[uid] or sha != c["archive_sha256"]:
            raise ValueError("Unverified control " + uid)
        name, lo, hi, lines = source(uid)
        a, b = WINDOWS[int(uid.split("-")[-1])]
        if not lo <= a <= b <= hi:
            raise ValueError("Window outside source")
        sources[uid] = (name, a, b, lines)
        old = "".join(lines[a-1:b])
        context = ("".join(lines[max(a-23, lo-1):a-1]) + "<EDIT>\n" + old +
                   "</EDIT>\n" + "".join(lines[b:min(b+14, hi)]))
        issue = t["problem_statement"]
        if len(issue) > 2700:
            issue = issue[:1800] + "\n...\n" + issue[-900:]
        cases[uid] = dict(issue=issue, prompt=f"Issue:\n{issue}\nFile {name}:\n{context}")
        tests[uid] = (sha, {k:t[k] for k in ("repo","test_patch","FAIL_TO_PASS")}, c)
    return cases, tests, sources


def replacement(text, snapshot):
    """Deterministically reindent a literal snippet, then apply the existing AST gate."""
    _, a, b, lines = snapshot
    text = text.strip("\r\n")
    if text.startswith(("```python\n", "```\n")) and text.rstrip().endswith("```"):
        text = text.rstrip().split("\n", 1)[1][:-3].strip("\r\n")
    if not text.strip() or any(m in text for m in ("<EDIT>", "</EDIT>", "```")):
        return "", "format"
    indent = lines[a-1][:len(lines[a-1])-len(lines[a-1].lstrip())]
    block = textwrap.indent(textwrap.dedent(text), indent).splitlines()
    return decode(json.dumps(dict(start=a, end=b, lines=block)), snapshot)


def comparisons(rows, cases):
    jobs = []
    for i, j in combinations(range(len(rows)), 2):
        x, y = rows[i], rows[j]
        if x["uid"] == y["uid"] and x["patch"] and y["patch"] and x["patch"] != y["patch"]:
            jobs.append((i, j, cases[x["uid"]]["issue"], x["patch"], y["patch"]))
    return jobs


def feedback(rows, votes):
    """Order-balanced preferences over distinct valid alternatives. Ties score zero."""
    import math
    values = [dict(human=[], ai=[]) for _ in rows]
    for i, j, human, ai in votes:
        for k, margin in (("human", human), ("ai", ai)):
            if not math.isfinite(margin):
                raise ValueError("Nonfinite preference")
            score = math.tanh(margin / 2)
            values[i][k].append(score)
            values[j][k].append(-score)
    for r, v in zip(rows, values, strict=True):
        s = r["result"]
        if s["status"] not in ("passed", "failed", "invalid"):
            raise ValueError("Infrastructure failure must not become a reward")
        if s["status"] == "invalid":
            reward = dict(test=-1., human=-1., ai=-1.)
        else:
            reward = {k:mean(scores) if scores else 0. for k, scores in v.items()}
            reward["test"] = 1. if s["status"] == "passed" else (
                -.5 if s["regressions"] or s["code"] != 1 else 0.)
        reward["combined"] = mean(reward.values())
        r["rewards"] = reward


def objective(current, old, reference, actions, advantage):
    """One response, one scalar advantage, exact forward KL at each sampled prefix."""
    import torch
    lp = current.log_softmax(-1)
    taken = lp.gather(-1, actions[:, None]).squeeze(-1)
    ratio = (taken - old).exp()
    pg = -torch.minimum(ratio * advantage, ratio.clamp(1-CLIP, 1+CLIP) * advantage).mean()
    kl = (lp.exp() * (lp - reference)).sum(-1).mean()
    clipped = ((ratio - 1).abs() > CLIP).float().mean()
    return pg + BETA * kl, torch.stack([pg, kl, clipped]).detach()
