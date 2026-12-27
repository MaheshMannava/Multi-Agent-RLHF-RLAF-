"""Bounded one-token Python repair pilot with test-reward PPO and LoRA."""
import json
from pathlib import Path

import modal

app = modal.App("mtech-operator-ppo")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0",
                      "numpy==2.2.5", "safetensors==0.5.3", "peft==0.15.2")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_XET": "1"}))


@app.function(image=image, gpu="A100-80GB", timeout=1500, retries=0,
              max_containers=1, scaledown_window=5, memory=32768)
def train(hard: bool = False):
    import operator
    import time
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save
    from transformers import AutoTokenizer, AutoModelForCausalLM

    start = time.monotonic()
    torch.manual_seed(19)
    name = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    rev = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
    tok = AutoTokenizer.from_pretrained(name, revision=rev, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                              task_type="CAUSAL_LM", lora_dropout=0.)).eval()
    actions = [" <", " <=", " >", " >=", " ==", " !="]
    token_ids = [tok.encode(a, add_special_tokens=False) for a in actions]
    assert all(len(t) == 1 for t in token_ids)
    ids = [t[0] for t in token_ids]
    funcs = [operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne]
    outcomes = torch.tensor([[f(v, 0) for v in (-1, 0, 1)] for f in funcs], device="cuda")
    assert len(set(map(tuple, outcomes.tolist()))) == 6
    phrases = [
        ["less than", "at most", "more than", "at least", "equal to", "different from"],
        ["below", "no greater than", "above", "no smaller than", "the same as", "unequal to"],
        ["strictly smaller than", "less than or equal to", "strictly larger than",
         "greater than or equal to", "identical in value to", "distinct in value from"]]
    def examples(names, forms):
        rows = []
        for i, (a,b) in enumerate(names):
            for f in forms:
                for k in range(6):
                    text = f"Return True exactly when {a} is {phrases[f][k]} {b}. Both inputs are integers."
                    first, last, op = a, b, k
                    if hard and i % 2 == 0:
                        first, last = b, a
                        op = [2,3,0,1,4,5][k]
                    if hard and i % 2 == 1:
                        text = text.replace("exactly when", "except when")
                        op = [3,2,1,0,5,4][k]
                    rows.append((text, f"def check({a}, {b}):\n    return {first}", last, op))
        return rows
    fit = examples([("x","y"), ("a","b"), ("score","limit"), ("level","target"),
                    ("count","minimum"), ("price","budget"), ("left","right"), ("total","cap")], [0,1])
    test = examples([("age","threshold"), ("depth","mark"), ("speed","maximum"), ("mass","load")], [2])
    def pack(texts):
        return tok(texts, return_tensors="pt", padding=True).to("cuda")
    def prompts(rows, notes=None):
        return ["# " + row[0] + "\n" + (("# " + notes[i].replace("\n"," ") + "\n") if notes else "") +
                row[1] for i, row in enumerate(rows)]
    def logits(texts):
        return model(**pack(texts), use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
    @torch.no_grad()
    def frozen_chat(texts):
        chats = [tok.apply_chat_template([{"role":"user", "content":t}], tokenize=False,
                                         add_generation_prompt=True) for t in texts]
        batch = pack(chats)
        with model.disable_adapter():
            result = model.generate(**batch, max_new_tokens=32, do_sample=False,
                                    pad_token_id=tok.pad_token_id)
        return tok.batch_decode(result[:, batch.input_ids.size(1):], skip_special_tokens=True)
    def passes(index, rows):
        expected = outcomes[[r[3] for r in rows]]
        return (outcomes[index] == expected).all(-1)
    @torch.no_grad()
    def predict(rows, notes=None):
        selected = logits(prompts(rows, notes)).argmax(-1)
        return dict(correct=passes(selected, rows).tolist(), choices=selected.tolist())
    plans = frozen_chat(["Plan this Python fix in one sentence. " + r[0] for r in test])
    notes = frozen_chat(["Identify the boundary case for this fix. " + r[0] + " Plan: " + p
                         for r,p in zip(test, plans)])
    context = [p + " " + n for p,n in zip(plans, notes)]
    before = [predict(test), predict(test, context)]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5)
    history = []
    with torch.no_grad():
        reference = logits(prompts(fit)).log_softmax(-1)
    for epoch in range(6):
        for indices in torch.randperm(len(fit)).split(16):
            rows = [fit[i] for i in indices.tolist()]
            texts = prompts(rows)
            ref = reference[indices]
            with torch.no_grad():
                old = logits(texts).log_softmax(-1)
                action = torch.multinomial(old.exp(), 1)
                reward = 2*passes(action.flatten(), rows).float()-1
                advantage = reward - reward.mean()
            for _ in range(3):
                logp = logits(texts).log_softmax(-1)
                ratio = (logp-old).gather(1, action).flatten().exp()
                kl = (logp.exp() * (logp-ref)).sum(-1).mean()
                loss = -torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage).mean()+.05*kl
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.)
                optimizer.step()
            history.append([float(reward.mean()),float(kl.detach()),float(loss.detach())])
        print("Pass", epoch+1, history[-1], flush=True)
    after = [predict(test), predict(test, context)]
    reviews = [frozen_chat(["Is this Python correct? " + r[0] + "\n" + r[1] + actions[j] + " " + r[2]
                            for r,j in zip(test, group[1]["choices"])]) for group in [before, after]]
    report = dict(hard=hard, model=name, revision=rev, gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-start,
                  seed=19, actions=actions, history=history, before=before, after=after, train=len(fit),
                  evaluation=test, plans=plans, notes=notes, reviews=reviews,
                  trainable=sum(p.numel() for p in params))
    weights = save({k:p.detach().cpu().contiguous() for k,p in model.named_parameters() if p.requires_grad})
    return report, weights


@app.local_entrypoint()
def main(output: str, hard: bool = False):
    root = Path(output)
    if not root.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Use runs/")
    root.mkdir(parents=True)
    data, weights = train.remote(hard)
    (root/"weights.safetensors").write_bytes(weights)
    (root/"result.json").write_text(json.dumps(data,indent=2))
    print(data["seconds"], [[sum(d["correct"]) for d in data[k]] for k in ("before","after")])
