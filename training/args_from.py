"""Print train_transcoders.py CLI flags reproducing a previous run's args.json, with overrides.

  python training/args_from.py runs/transcoders/qwen35_plt16k_k48/args.json model=Qwen/Qwen3-0.6B run=qwen3_plt16k_k48
"""
import json
import shlex
import sys

args = json.load(open(sys.argv[1]))
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    args[k] = v
flags = []
for k, v in args.items():
    if k in ("resume",):
        continue
    if isinstance(v, bool):
        if v:
            flags.append("--" + k.replace("_", "-"))
        continue
    if k == "pilot" and v in ("True", "true"):
        flags.append("--pilot")
        continue
    if k == "pilot":
        continue
    flags += ["--" + k.replace("_", "-"), str(v)]
print(shlex.join(flags))
