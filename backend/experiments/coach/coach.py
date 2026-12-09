"""Train / test the coach LLM. GRPO: the LLM writes K rewards for a goal, K robot dogs train on them in physics, how well
each dog does the goal (goals.score, hidden from the LLM) is that answer's reward.
  coach.py sft --out DIR                      warm start: imitate jittered hand-written rewards of TRAIN goals only
  coach.py train --out DIR --steps 100 --init SFT_DIR     (KL penalty to the --init model; aborts on mode collapse)
  coach.py test --out DIR --adapter DIR|none --goals heldout|train --k 8 --tag base"""
import argparse, json, os, random, subprocess, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.coach import goals as G
from experiments.coach.vm import RewardError, compile_reward

a = argparse.ArgumentParser()
a.add_argument("mode", choices=["sft", "train", "test"]); a.add_argument("--out", required=True)
a.add_argument("--model", default="Qwen/Qwen3-4B"); a.add_argument("--steps", type=int, default=100)
a.add_argument("--groups", type=int, default=2); a.add_argument("--k", type=int, default=8)
a.add_argument("--dog-steps", type=int, default=10_000_000); a.add_argument("--lr", type=float, default=3e-5)
a.add_argument("--adapter", default="none"); a.add_argument("--goals", default="heldout"); a.add_argument("--tag", default="t")
a.add_argument("--init", default="none"); a.add_argument("--kl", type=float, default=0.1); a.add_argument("--max-hours", type=float, default=7.0); a.add_argument("--only", default=None); a.add_argument("--seed", type=int, default=0)
A = a.parse_args()
os.makedirs(A.out, exist_ok=True)
T0 = time.time()


class Dogs:
    def __init__(self):
        env = dict(os.environ, PYTHONPATH=".", COACH_N=str(A.groups * A.k))
        self.p = subprocess.Popen(["venv-jax/bin/python", "-u", "experiments/coach/dog_server.py"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(f"{A.out}/dogs.stderr.log", "a"), text=True, env=env,
                                  start_new_session=True)   # a preemption SIGTERM must not kill the dogs mid-step (job 346); stdin EOF ends them
        self.read()

    def read(self):
        for line in self.p.stdout:
            if line.startswith("COACH "):
                r = json.loads(line[6:])
                if "error" in r:
                    raise RuntimeError("dog server: " + r["error"])
                return r
        raise RuntimeError("dog server died, see dogs.stderr.log")

    def train(self, rewards, goals, seed, save):
        self.p.stdin.write(json.dumps(dict(rewards=rewards, goals=goals, steps=A.dog_steps, seed=seed, save=save)) + "\n")
        self.p.stdin.flush()
        return self.read()


tok = AutoTokenizer.from_pretrained(A.model)
dogs = Dogs() if A.mode != "sft" else None
model = AutoModelForCausalLM.from_pretrained(A.model, torch_dtype=torch.bfloat16, device_map="cuda")
from peft import LoraConfig, PeftModel, get_peft_model
if A.init != "none":
    model = PeftModel.from_pretrained(model, A.init).merge_and_unload()
ck = f"{A.out}/ckpt"
start, opt = 0, None
if A.mode != "test":
    have = os.path.exists(f"{ck}/state.json")
    if have:
        model = PeftModel.from_pretrained(model, ck, is_trainable=True)
        start = json.load(open(f"{ck}/state.json"))["step"]
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]))
    ps = [p for p in model.parameters() if p.requires_grad]
    for p in ps: p.data = p.data.float()
    opt = torch.optim.AdamW(ps, lr=A.lr, weight_decay=0.0)
    if have: opt.load_state_dict(torch.load(f"{ck}/opt.pt"))
elif A.adapter != "none":
    model = PeftModel.from_pretrained(model, A.adapter)
model.eval()


@torch.no_grad()
def write_rewards(gid, k):
    ids = tok.apply_chat_template(G.prompt(G.ALL[gid][0]), add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=False).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=k, max_new_tokens=320, pad_token_id=tok.eos_token_id)
    outs = []
    for row in o[:, ids.shape[1]:]:
        e = (row == tok.eos_token_id).nonzero()
        row = row[: int(e[0]) + 1] if len(e) else row
        outs.append((row, tok.decode(row, skip_special_tokens=True)))
    return ids[0], outs


def grade(batch, seed, save):
    """batch: [(gid, text)] -> list of dicts"""
    res, rew, idx = [], [], []
    for i, (gid, text) in enumerate(batch):
        d = dict(goal=gid, text=text, valid=False, score=0.0, error=None)
        try:
            terms = G.parse(text); compile_reward(terms)
            d.update(valid=True, terms=terms); rew.append(terms); idx.append(i)
        except RewardError as e:
            d["error"] = str(e)
        res.append(d)
    if rew:
        r = dogs.train(rew, [batch[i][0] for i in idx], seed, save)
        for j, i in enumerate(idx):
            res[i].update(score=r["scores"][j], survive=r["survive"][j], slot=j, trace=save, dog_s=r["train_s"])
    return res


def log(name, rows):
    with open(f"{A.out}/{name}.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")


def all_logp(ids, out):
    x = torch.cat([ids, out])[None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(x, logits_to_keep=len(out) + 1).logits[0, :-1]
    return torch.log_softmax(lg.float(), -1)


def logp(ids, out):
    return all_logp(ids, out).gather(1, out[:, None])[:, 0]


if A.mode == "sft":
    from experiments.coach.reference import R
    ref = json.load(open("runs/coach/ref3/scores.json"))
    use = [g for g in G.TRAIN if np.mean(ref[g]) >= 0.5]; rng = random.Random(0)     # held-out goals are never seen
    print("sft goals", len(use), use, flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads(); model.train()
    for st in range(start, A.steps):
        opt.zero_grad(); tot = 0.0
        for g in rng.sample(use, 8):
            terms = R[g][:]; rng.shuffle(terms)          # random order and weights, so the model keeps some variety
            text = "\n".join(f"{w * rng.uniform(0.5, 1.8):.1f} | {e}" for w, e in terms)
            ids = tok.apply_chat_template(G.prompt(G.ALL[g][0]), add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=False).to("cuda")[0]
            out = torch.tensor(tok.encode(text, add_special_tokens=False) + [tok.eos_token_id], device="cuda")
            l = -logp(ids, out).mean() / 8; l.backward(); tot += float(l)
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
        print(f"GFLOW_PROGRESS {st + 1}/{A.steps}\nGFLOW_METRIC sft_loss={tot:.4f} step={st}", flush=True)
    model.gradient_checkpointing_disable(); model.eval(); model.save_pretrained(f"{A.out}/adapter")
    uniq, val = [], []
    for g in list(G.TRAIN)[::4]:
        texts = [t for _, t in write_rewards(g, 8)[1]]; uniq.append(len(set(texts)))
        for t in texts:
            try: compile_reward(G.parse(t)); val.append(1)
            except RewardError: val.append(0)
        print(g, uniq[-1], repr(texts[0]), flush=True)
    print("sft unique of 8:", np.mean(uniq), "valid", np.mean(val))
    sys.exit(0 if np.mean(uniq) >= 4 and np.mean(val) >= 0.8 else 4)

if A.mode == "test":
    if os.path.exists(f"{A.out}/test_{A.tag}.jsonl"): os.remove(f"{A.out}/test_{A.tag}.jsonl")
    gs = list(G.HELDOUT if A.goals == "heldout" else G.TRAIN)
    if A.only: gs = A.only.split(",")
    torch.manual_seed(1000 + A.seed)
    todo = [(g, t[1]) for g in gs for t in write_rewards(g, A.k)[1]]
    n = A.groups * A.k
    for b in range(0, len(todo), n):
        rows = grade(todo[b:b + n], 5000 + b, f"{A.out}/traces/{A.tag}_{b:04d}.npz")
        for r in rows: r["tag"] = A.tag
        log(f"test_{A.tag}", rows)
        print(f"GFLOW_PROGRESS {min(b + n, len(todo))}/{len(todo)}", flush=True)
    rows = [json.loads(l) for l in open(f"{A.out}/test_{A.tag}.jsonl")]
    print(A.tag, "valid", np.mean([r["valid"] for r in rows]), "score", np.mean([max(r["score"], 0) for r in rows]))
    for g in gs:
        s = [max(r["score"], 0) for r in rows if r["goal"] == g]
        print(f"  {g:16s} mean {np.mean(s):.3f} best {np.max(s):.3f} std {np.std(s):.3f}")
    dogs.p.stdin.close(); sys.exit(0)

stop = {"x": False}
import signal
signal.signal(signal.SIGTERM, lambda *_: stop.update(x=True))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()


def save_ck(step):
    tmp = ck + ".tmp"
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp); torch.save(opt.state_dict(), f"{tmp}/opt.pt")
    json.dump({"step": step}, open(f"{tmp}/state.json", "w"))
    old = ck + ".old"; shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(ck): os.replace(ck, old)
    os.replace(tmp, ck)
    if step % 20 == 0: shutil.copytree(ck, f"{A.out}/adapter_{step:04d}", ignore=shutil.ignore_patterns("opt.pt"), dirs_exist_ok=True)


names = list(G.TRAIN)
for step in range(start, A.steps):
    rng = random.Random(step // (len(names) // A.groups)); order = names[:]; rng.shuffle(order)   # every goal once per sweep
    pos = (step % (len(names) // A.groups)) * A.groups
    gids = order[pos:pos + A.groups]
    torch.manual_seed(step); t0 = time.time()
    model.gradient_checkpointing_disable(); model.eval()
    gen = [(g,) + write_rewards(g, A.k) for g in gids]
    torch.cuda.empty_cache(); t1 = time.time()
    rows = grade([(g, t) for g, _, outs in gen for _, t in outs], step, f"{A.out}/traces/step{step:04d}.npz"); t2 = time.time()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()
    opt.zero_grad(); i = 0; tot = len(rows)
    for g, ids, outs in gen:
        r = np.array([rows[i + j]["score"] for j in range(len(outs))])
        txt = [t for _, t in outs]
        r = np.array([r[[k for k in range(len(txt)) if txt[k] == t]].mean() for t in txt])   # same answer, same reward
        adv = (r - r.mean()) / (r.std() + 0.1)
        for j, (o, _) in enumerate(outs):
            rows[i + j].update(step=step, adv=float(adv[j]))
            with torch.no_grad(), model.disable_adapter(): ref = all_logp(ids, o)
            lp = all_logp(ids, o)
            kl = (lp.exp() * (lp - ref)).sum()
            rows[i + j]["kl"] = float(kl)
            # sum / 64, not mean: a per-token mean pushes short answers harder (job 346 shrank to one-liners)
            ((-float(adv[j]) * lp.gather(1, o[:, None]).sum() + A.kl * kl) / 64 / tot).backward()
            del ref, lp, kl
        i += len(outs)
    gn = torch.nn.utils.clip_grad_norm_(ps, 1.0)
    for gp in opt.param_groups: gp["lr"] = A.lr * min(1.0, (step + 1) / 5)
    opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    log("train", rows)
    m = float(np.mean([max(r["score"], 0) for r in rows])); v = float(np.mean([r["valid"] for r in rows]))
    print(f"step {step} {gids} score {m:.3f} valid {v:.2f} kl {np.mean([r["kl"] for r in rows]):.2f} uniq {[len({t for _, t in outs}) for _, _, outs in gen]} gn {float(gn):.2f} gen {t1-t0:.0f}s dogs {t2-t1:.0f}s upd {time.time()-t2:.0f}s vram {torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
    print(f"GFLOW_PROGRESS {step + 1}/{A.steps}\nGFLOW_METRIC score={m:.4f} valid={v:.3f} step={step}", flush=True)
    pre = os.environ.get("GFLOW_PREEMPT_FILE"); quit_ = stop["x"] or bool(pre and os.path.exists(pre))
    over = time.time() - T0 > A.max_hours * 3600
    save_ck(step + 1)
    grp = {}
    for l in open(f"{A.out}/train.jsonl"):
        x = json.loads(l); grp.setdefault((x["step"], x["goal"]), set()).add(x["text"])
    div = np.mean([len(v) for v in list(grp.values())[-20:]]) / A.k
    if len(grp) >= 20 and div < 0.3:
        print(f"ABORT: mode collapse, only {div:.0%} distinct answers over the last 20 goals"); dogs.p.stdin.close(); sys.exit(3)
    if quit_ or over:
        print("stopping early at", step + 1); break
dogs.p.stdin.close()
