# Reproduce


All steps run on one H200.

| Step | Command |
|---|---|
| Train transcoders | `python training/train_transcoders.py $(python training/args_from.py <args.json>)` (Qwen3.5 args: `results/transcoders/`; Qwen3: `results/transcoders_qwen3/`) |
| Qwen3.5 case studies (graphs, path split, faithfulness) | `python experiments/run_case_studies.py <ckpt> --out runs/np/qwen35 --no-prefix --faith-all --top-k 200` |
| Qwen3 case studies | `python experiments/run_case_studies_qwen3.py --transcoders <ckpt> --out runs/np/qwen3_matched --no-prefix --faith-all --top-k 200` |
| Sink-excluded split | `python experiments/sink_paths.py qwen35 --no-prefix --out-tag np_qwen35` (and `qwen3 ...`), then `aggregate` |
| Long contexts | `python experiments/long_prompts.py build`, `run --model qwen35`, `run --model qwen3 --transcoders <ckpt> --tag qwen3_matched`, `aggregate` |
| Causal route ablation (real model) | `python experiments/route_ablation.py --model Qwen/Qwen3.5-0.8B --out results/route_ablation/qwen35.json` |
| Qwen3.5-2B | train with `model=Qwen/Qwen3.5-2B` (args: `results/transcoders_qwen35_2b/`), then the same commands with `--model Qwen/Qwen3.5-2B` and `--out runs/np/qwen35_2b` / `--out-tag np_qwen35_2b` / `--model qwen35_2b` |
| Feature evidence | `python experiments/feature_labels.py --graphs runs/np/qwen35` |
| Aggregate | `python experiments/qwen35_aggregate.py --run runs/np/qwen35 --results results/np/qwen35`, `python experiments/summarize_qwen3.py ...`, `python experiments/matched_comparison.py --res results/np` |
| Figures and paper | `ST_RES=results/np ST_Q3=qwen3_matched python figures/make_figures.py`; `python scripts/make_paper_numbers.py`; `python scripts/make_paper_tables.py`; `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` |

Long GPU jobs can be run through `scripts/job_queue.py` (sequential queue with a RAM and time watcher).
