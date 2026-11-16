"""How the prepended start token changes the answers.

For each model and each prefix choice, report how often the top-1 next token is the expected answer.
Prefix choices: none (raw prompt), <|im_end|> (circuit-tracer / TransformerLens convention), and
<|endoftext|> (Qwen's document separator in pretraining).

    python experiments/prefix_screen.py --out results/prefix/screen.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"qwen35": "Qwen/Qwen3.5-0.8B", "qwen3": "Qwen/Qwen3-0.6B"}
PREFIXES = {"none": None, "im_end": "<|im_end|>", "endoftext": "<|endoftext|>"}


def is_correct(top: str, expected: list[str]) -> bool:
    t = top.strip()
    return bool(t) and any(e == t or e.startswith(t) for e in expected)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/prefix/screen.json")
    a = ap.parse_args()
    cases = json.load(open(ROOT / "experiments" / "case_study_prompts.json"))["selected"]
    out = {"n_prompts": len(cases), "models": {}}
    for key, name in MODELS.items():
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
        res = {}
        for pk, ptok in PREFIXES.items():
            rows = []
            for i, c in enumerate(cases):
                ids = tok(c["prompt"], add_special_tokens=False).input_ids
                if ptok is not None:
                    ids = [tok.convert_tokens_to_ids(ptok)] + ids
                logits = model(torch.tensor([ids], device="cuda")).logits[0, -1].float()
                p = logits.softmax(-1)
                top = int(p.argmax())
                top_s = tok.decode([top])
                rows.append(dict(index=i, category=c["category"], top1=top_s, p_top1=float(p[top]),
                                 correct=is_correct(top_s, c["expected"])))
            res[pk] = dict(n_correct=sum(r["correct"] for r in rows), rows=rows)
            print(f"{key:7s} prefix={pk:10s} correct {res[pk]['n_correct']}/{len(cases)}", flush=True)
        out["models"][key] = res
        del model
        torch.cuda.empty_cache()
    both = {pk: [i for i in range(len(cases)) if all(out["models"][m][pk]["rows"][i]["correct"] for m in MODELS)]
            for pk in PREFIXES}
    out["both_correct"] = {pk: dict(n=len(v), indices=v) for pk, v in both.items()}
    for pk, v in both.items():
        print(f"both correct, prefix={pk:10s}: {len(v)}/{len(cases)}")
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)


if __name__ == "__main__":
    main()
