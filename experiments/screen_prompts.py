"""Screen candidate prompts: keep those where Qwen3.5-0.8B's top-1 next token is correct with p>=0.3.
Also runs Qwen3-0.6B for comparison. Run in the project venv (transformers 5)."""
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

cands = json.load(open(sys.argv[1])); out = sys.argv[2]
def run(name):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
    res = []
    for c in cands:
        ids = tok(c["prompt"], return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            p = torch.softmax(m(ids).logits[0, -1].float(), -1)
        top = p.topk(5)
        toks = [tok.decode(i) for i in top.indices]
        acc = [a.lower() for a in c["accept"]]
        ok = toks[0].strip().lower() in acc
        pa = max((p[i].item() for i in range(len(p)) if False), default=0)
        res.append(dict(top1=toks[0], p_top1=top.values[0].item(), correct=ok,
                        top5=[(t, round(v.item(), 4)) for t, v in zip(toks, top.values)],
                        n_tokens=ids.shape[1]))
    del m; torch.cuda.empty_cache(); return res
q35 = run("Qwen/Qwen3.5-0.8B"); q3 = run("Qwen/Qwen3-0.6B")
sel = []
for c, a, b in zip(cands, q35, q3):
    if a["correct"] and a["p_top1"] >= 0.3:
        sel.append(dict(category=c["category"], prompt=c["prompt"], expected=c["accept"],
                        qwen35_0p8b=a, qwen3_0p6b=b))
json.dump(dict(criteria="Qwen3.5-0.8B top-1 in accepted set with p>=0.3", n_candidates=len(cands), selected=sel,
               rejected=[dict(prompt=c["prompt"], qwen35_top1=a["top1"], p=a["p_top1"]) for c, a in zip(cands, q35) if not (a["correct"] and a["p_top1"] >= 0.3)]),
          open(out, "w"), indent=1, ensure_ascii=False)
from collections import Counter
print(len(sel), Counter(s["category"] for s in sel))
for s in sel: print(f'{s["category"]:12s} {s["prompt"][:55]:55s} 3.5:{s["qwen35_0p8b"]["top1"]!r}:{s["qwen35_0p8b"]["p_top1"]:.2f}  3:{s["qwen3_0p6b"]["top1"]!r}:{s["qwen3_0p6b"]["p_top1"]:.2f}')
