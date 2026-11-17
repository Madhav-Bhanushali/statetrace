"""Upload the trained Qwen3.5-0.8B transcoders to the Hugging Face Hub.

    python scripts/upload_transcoders.py --dry-run                       # check everything, upload nothing
    python scripts/upload_transcoders.py --private                       # create a private repo and upload
    python scripts/upload_transcoders.py --repo-id you/name --private

Authentication: ``HF_TOKEN`` from the environment if it is set, otherwise the login cached by
``hf auth login``. This script never reads, prints, copies or stores the token itself; it passes
``token=None`` to huggingface_hub, which resolves the credential internally.

What is uploaded: ``config.yaml`` and ``layer_{0..23}.safetensors`` from the checkpoint folder, plus
MODEL_CARD.md as the repo's README.md. Nothing else.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "runs" / "transcoders" / "qwen35_plt16k_k48" / "ckpt_000399M"
DEFAULT_REPO = "Fealtyy/statetrace-qwen3.5-0.8b-transcoders"
N_LAYERS = 24


def check_checkpoint(ckpt: Path) -> list[Path]:
    """Validate the folder before any network call; return the files to upload."""
    if not ckpt.is_dir():
        sys.exit(f"checkpoint folder not found: {ckpt}")
    cfg_path = ckpt / "config.yaml"
    if not cfg_path.is_file():
        sys.exit(f"missing {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text())
    problems = []
    widths = {"Qwen/Qwen3.5-0.8B": 1024, "Qwen/Qwen3.5-2B": 2048}
    if cfg.get("model_name") not in widths:
        problems.append(f"config model_name is {cfg.get('model_name')!r}")
    if (cfg.get("feature_input_hook"), cfg.get("feature_output_hook")) != ("mlp.hook_in", "mlp.hook_out"):
        problems.append("unexpected hooks in config.yaml")
    layers = [ckpt / f"layer_{i}.safetensors" for i in range(N_LAYERS)]
    missing = [p.name for p in layers if not p.is_file()]
    if missing:
        problems.append(f"missing layer files: {missing}")
    extra = sorted(p.name for p in ckpt.iterdir() if p.is_file() and p not in layers and p != cfg_path)
    if problems:
        sys.exit("checkpoint check failed:\n  " + "\n  ".join(problems))

    from safetensors import safe_open

    d = widths[cfg["model_name"]]
    want = {"W_enc": (16384, d), "W_dec": (16384, d), "b_enc": (16384,), "b_dec": (d,),
            "activation_function.threshold": (16384,)}
    with safe_open(str(layers[0]), "pt") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    for k, s in want.items():
        if shapes.get(k) != s:
            sys.exit(f"layer_0.safetensors: {k} has shape {shapes.get(k)}, expected {s}")
    if extra:
        print(f"note: not uploading extra files in the folder: {extra}")
    return [cfg_path] + layers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default=DEFAULT_REPO, help=f"target model repo (default: {DEFAULT_REPO})")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="checkpoint folder")
    ap.add_argument("--model-card", type=Path, default=ROOT / "MODEL_CARD.md", help="uploaded as README.md")
    ap.add_argument("--private", action="store_true", help="create the repo as private (if it doesn't exist)")
    ap.add_argument("--dry-run", action="store_true", help="validate and report; create and upload nothing")
    ap.add_argument("--no-auth-check", action="store_true", help="skip the whoami() check in --dry-run")
    a = ap.parse_args()

    files = check_checkpoint(a.ckpt)
    if not a.model_card.is_file():
        sys.exit(f"model card not found: {a.model_card}")
    total = sum(p.stat().st_size for p in files) + a.model_card.stat().st_size
    print(f"repo      : {a.repo_id} ({'private' if a.private else 'PUBLIC'} if created now)")
    print(f"checkpoint: {a.ckpt}")
    print(f"files     : {len(files)} + README.md (from {a.model_card.name}), {total / 1e9:.2f} GB total")

    from huggingface_hub import HfApi

    api = HfApi()  # token=None: HF_TOKEN env var, else the cached login, resolved inside huggingface_hub
    if a.dry_run:
        if not a.no_auth_check:
            try:
                who = api.whoami()
                print(f"auth      : OK, logged in as {who.get('name')}")
                owner = a.repo_id.split("/")[0]
                orgs = {o.get("name") for o in who.get("orgs", [])}
                if owner != who.get("name") and owner not in orgs:
                    print(f"WARNING   : {owner!r} is not your user or one of your orgs; the upload would fail")
            except Exception as e:  # noqa: BLE001 - report, don't crash a dry run
                print(f"auth      : FAILED ({type(e).__name__}); set HF_TOKEN or run `hf auth login`")
        try:
            exists = api.repo_exists(a.repo_id, repo_type="model")
            print(f"repo state: {'exists (files would be added/overwritten)' if exists else 'does not exist yet'}")
        except Exception as e:  # noqa: BLE001
            print(f"repo state: unknown ({type(e).__name__})")
        print("dry run: nothing was created or uploaded")
        return

    url = api.create_repo(a.repo_id, repo_type="model", private=a.private, exist_ok=True)
    print(f"repo ready: {url}")
    api.upload_folder(
        repo_id=a.repo_id, repo_type="model", folder_path=str(a.ckpt),
        allow_patterns=["config.yaml", "layer_*.safetensors"],
        commit_message="Add Qwen3.5-0.8B per-layer transcoders (16k features, BatchTopK k=48 -> JumpReLU, 400M tokens)",
    )
    api.upload_file(repo_id=a.repo_id, repo_type="model", path_or_fileobj=str(a.model_card),
                    path_in_repo="README.md", commit_message="Add model card")
    print(f"done: https://huggingface.co/{a.repo_id}")


if __name__ == "__main__":
    main()
