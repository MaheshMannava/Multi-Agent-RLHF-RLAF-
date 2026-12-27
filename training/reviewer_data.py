"""Select one distinct example per prompt. Keep human votes on the local machine."""
import hashlib
import json
import random


def prepare(root, limit=512, seed=714):
    rng = random.Random(seed)
    inputs, labels, seen = [], {}, set()
    for split, suffix in (("validation", "validation-labelled"), ("train", "train-heldout")):
        path = root / f"python-{suffix}.jsonl"
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        rng.shuffle(rows)
        prompts = set()
        count = 0
        for row in rows:
            if row["dataset_split"] != split:
                raise ValueError("Wrong dataset split")
            context = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
            if context in seen:
                raise ValueError("Shared prompt across splits")
            choices = [row[k][0]["content"] for k in ("chosen", "rejected")]
            if context in prompts or choices[0].strip() == choices[1].strip():
                continue
            if split == "train" and count >= limit:
                continue
            prompts.add(context)
            winner = rng.randrange(2)
            if winner:
                choices.reverse()
            uid = hashlib.sha256(context.encode()).hexdigest()
            inputs.append({"id": uid, "context": context, "options": choices})
            labels[uid] = {"split": split, "human": winner}
            count += 1
        seen.update(prompts)
    return inputs, labels
