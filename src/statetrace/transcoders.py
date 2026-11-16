"""Per-layer transcoders (PLTs) with circuit-tracer-compatible parameters and files.

The parameter names, shapes and files are the same as circuit-tracer's ``SingleLayerTranscoder`` /
``TranscoderSet`` (``circuit_tracer/transcoder/single_layer_transcoder.py``), so these load
interchangeably: mwhanna's Qwen3-0.6B PLTs, our Qwen3.5 PLTs, and anything circuit-tracer itself loads
with ``model_kind: transcoder_set``.

On-disk layout (a local directory, or a HF repo / repo subfolder)::

    config.yaml            model_name: ..., model_kind: transcoder_set,
                           feature_input_hook: mlp.hook_in, feature_output_hook: mlp.hook_out
                           (optional: activation: topk + k: N; JumpReLU vs ReLU is inferred per file)
    layer_{i}.safetensors  W_enc [d_transcoder, d_model]   (rows = encoder vectors)
                           W_dec [d_transcoder, d_model]   (rows = decoder vectors)
                           b_enc [d_transcoder], b_dec [d_model]
                           activation_function.threshold [d_transcoder]   (JumpReLU only)
                           W_skip [d_model, d_model]                      (optional skip connection)

Math (same as circuit-tracer)::

    pre  = x @ W_enc.T + b_enc
    acts = act(pre)            JumpReLU: pre * (pre > threshold); ReLU; or TopK(k) per token
    y    = acts @ W_dec + b_dec (+ x @ W_skip.T)

Hook convention (Qwen3 / Qwen3.5): ``mlp.hook_in`` = output of ``post_attention_layernorm`` (MLP input),
``mlp.hook_out`` = output of ``mlp``.  Any input/output normalisation used in training is folded into
the weights at save time (see :func:`fold_normalization`), so transcoders consume raw MLP inputs and
produce raw MLP outputs.
"""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

__all__ = [
    "JumpReLU",
    "TopK",
    "PerLayerTranscoder",
    "SingleLayerTranscoder",
    "TranscoderSet",
    "load_transcoder",
    "load_transcoder_set",
    "save_transcoder_set",
    "fold_normalization",
    "QWEN_FEATURE_INPUT_HOOK",
    "QWEN_FEATURE_OUTPUT_HOOK",
]

QWEN_FEATURE_INPUT_HOOK = "mlp.hook_in"  # output of layer.post_attention_layernorm
QWEN_FEATURE_OUTPUT_HOOK = "mlp.hook_out"  # output of layer.mlp


def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------------------------------
# Activation functions (identical semantics and parameter names to circuit_tracer.transcoder.activation_functions)
# --------------------------------------------------------------------------------------------------
def _rectangle(x: torch.Tensor) -> torch.Tensor:
    return ((x > -0.5) & (x < 0.5)).to(x)


class _JumpReLUFn(torch.autograd.Function):
    """x * (x > threshold); straight-through-estimator gradient for the threshold (Rajamanoharan et al. 2024)."""

    @staticmethod
    def forward(x: torch.Tensor, threshold: torch.Tensor, bandwidth: float) -> torch.Tensor:
        return (x * (x > threshold)).to(x)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple, output: torch.Tensor) -> None:
        x, threshold, bandwidth = inputs
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        (grad_output,) = grad_outputs
        x, threshold = ctx.saved_tensors
        bandwidth = ctx.bandwidth
        x_grad = (x > threshold) * grad_output
        threshold_grad = -(threshold / bandwidth) * _rectangle((x - threshold) / bandwidth) * grad_output
        threshold_grad = threshold_grad.reshape(-1, threshold_grad.shape[-1]).sum(0)
        return x_grad, threshold_grad.reshape(threshold.shape), None


class JumpReLU(nn.Module):
    """JumpReLU with a per-feature ``threshold`` parameter (state-dict key ``activation_function.threshold``)."""

    def __init__(self, threshold: float | torch.Tensor, bandwidth: float = 0.1) -> None:
        super().__init__()
        if not isinstance(threshold, torch.Tensor):
            threshold = torch.tensor(threshold)
        self.threshold = nn.Parameter(threshold)
        self.bandwidth = bandwidth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _JumpReLUFn.apply(x, self.threshold.to(x.dtype), self.bandwidth)  # type: ignore[return-value]

    def extra_repr(self) -> str:
        return f"d={self.threshold.numel()}, bandwidth={self.bandwidth}"


class TopK(nn.Module):
    """Keep the k largest pre-activations per token (no ReLU, as in circuit-tracer)."""

    def __init__(self, k: int):
        super().__init__()
        self.k = int(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, indices = torch.topk(x, k=self.k, dim=-1)
        gate = torch.zeros_like(x)
        gate.scatter_(dim=-1, index=indices, value=1)
        return x * gate.to(x.dtype)

    def extra_repr(self) -> str:
        return f"k={self.k}"


def _make_activation(
    activation: str | Callable | nn.Module | None,
    d_transcoder: int,
    *,
    threshold: float | torch.Tensor = 0.0,
    bandwidth: float = 0.1,
    k: int | None = None,
    device=None,
    dtype=torch.float32,
):
    if activation is None:
        return F.relu
    if not isinstance(activation, str):
        if not callable(activation):
            raise TypeError(f"activation must be a string or a callable, got {type(activation)}")
        return activation
    name = activation.lower()
    if name == "jumprelu":
        if isinstance(threshold, torch.Tensor):
            thr = threshold.detach().to(device=device, dtype=dtype).expand(d_transcoder).clone()
        else:
            thr = torch.full((d_transcoder,), float(threshold), device=device, dtype=dtype)
        return JumpReLU(thr, bandwidth)
    if name == "relu":
        return F.relu
    if name == "topk":
        if k is None:
            raise ValueError("activation='topk' needs k")
        return TopK(k)
    raise ValueError(f"unknown activation {activation!r} (expected 'jumprelu', 'relu', 'topk' or a callable)")


def activation_name(fn) -> str:
    if isinstance(fn, JumpReLU):
        return "jumprelu"
    if isinstance(fn, TopK):
        return "topk"
    if fn is F.relu or fn is torch.relu:
        return "relu"
    return type(fn).__name__


# --------------------------------------------------------------------------------------------------
# Single-layer transcoder
# --------------------------------------------------------------------------------------------------
class PerLayerTranscoder(nn.Module):
    """A per-layer transcoder (PLT) replacing one MLP; drop-in equivalent of circuit-tracer's SingleLayerTranscoder.

    Args (the first ten are positional in the same order as circuit-tracer's constructor):
        d_model, d_transcoder: sizes.  W_enc / W_dec are both [d_transcoder, d_model].
        activation: "jumprelu" | "relu" | "topk", or any callable / nn.Module (circuit-tracer style).
        layer_idx: the layer whose MLP this replaces.
        skip_connection: add a learned linear skip ``W_skip`` [d_model, d_model].
        transcoder_path: safetensors file backing lazily loaded weights.
        lazy_encoder / lazy_decoder: read W_enc / W_dec from ``transcoder_path`` on every access (saves memory).
        k: for "topk".  threshold, bandwidth: initial JumpReLU threshold (scalar or [d_transcoder]) and STE bandwidth.
    """

    def __init__(
        self,
        d_model: int,
        d_transcoder: int,
        activation: str | Callable | nn.Module | None = "jumprelu",
        layer_idx: int = 0,
        skip_connection: bool = False,
        transcoder_path: str | None = None,
        lazy_encoder: bool = False,
        lazy_decoder: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        *,
        k: int | None = None,
        threshold: float | torch.Tensor = 0.0,
        bandwidth: float = 0.1,
    ):
        super().__init__()
        if device is None:
            device = get_default_device()
        self.d_model = d_model
        self.d_transcoder = d_transcoder
        self.layer_idx = layer_idx
        self.transcoder_path = transcoder_path
        self.lazy_encoder = lazy_encoder
        self.lazy_decoder = lazy_decoder
        if lazy_encoder or lazy_decoder:
            assert transcoder_path is not None, "Transcoder path must be set for lazy loading"

        if not lazy_encoder:
            self.W_enc = nn.Parameter(torch.zeros(d_transcoder, d_model, device=device, dtype=dtype))
        if not lazy_decoder:
            self.W_dec = nn.Parameter(torch.zeros(d_transcoder, d_model, device=device, dtype=dtype))
        self.b_enc = nn.Parameter(torch.zeros(d_transcoder, device=device, dtype=dtype))
        self.b_dec = nn.Parameter(torch.zeros(d_model, device=device, dtype=dtype))
        if skip_connection:
            self.W_skip = nn.Parameter(torch.zeros(d_model, d_model, device=device, dtype=dtype))
        else:
            self.W_skip = None
        self.activation_function = _make_activation(
            activation, d_transcoder, threshold=threshold, bandwidth=bandwidth, k=k, device=device, dtype=dtype
        )

    # -- properties / lazy loading (same mechanism as circuit-tracer) --------------------------------
    @property
    def device(self) -> torch.device:
        return self.b_enc.device

    @property
    def dtype(self) -> torch.dtype:
        return self.b_enc.dtype

    @property
    def activation(self) -> str:
        return activation_name(self.activation_function)

    def __getattr__(self, name):
        if name in ("W_enc", "W_dec"):
            lazy = self.__dict__.get("lazy_encoder" if name == "W_enc" else "lazy_decoder", False)
            path = self.__dict__.get("transcoder_path")
            if lazy and path is not None:
                with safe_open(path, framework="pt", device=str(self.device)) as f:
                    return f.get_tensor(name).to(self.dtype)
        return super().__getattr__(name)

    def _get_decoder_vectors(self, feat_ids=None):
        to_read = feat_ids if feat_ids is not None else np.s_[:]
        if not self.lazy_decoder:
            return self.W_dec[to_read].to(self.dtype)
        if isinstance(to_read, torch.Tensor):
            to_read = to_read.cpu()
        with safe_open(self.transcoder_path, framework="pt", device=str(self.device)) as f:
            return f.get_slice("W_dec")[to_read].to(self.dtype)

    # -- forward pieces --------------------------------------------------------------------------------
    def encode(self, input_acts: torch.Tensor, apply_activation_function: bool = True) -> torch.Tensor:
        W_enc = self.W_enc
        pre_acts = F.linear(input_acts.to(W_enc.dtype), W_enc, self.b_enc)
        if not apply_activation_function:
            return pre_acts
        return self.activation_function(pre_acts)

    def decode(self, acts: torch.Tensor, input_acts: torch.Tensor | None = None) -> torch.Tensor:
        W_dec = self.W_dec
        reconstruction = acts.to(W_dec.dtype) @ W_dec + self.b_dec
        if self.W_skip is not None:
            assert input_acts is not None, "Transcoder has skip connection but no input_acts were provided"
            reconstruction = reconstruction + self.compute_skip(input_acts)
        return reconstruction

    def compute_skip(self, input_acts: torch.Tensor) -> torch.Tensor:
        if self.W_skip is None:
            raise ValueError("Transcoder has no skip connection")
        return input_acts.to(self.W_skip.dtype) @ self.W_skip.T

    def forward(self, input_acts: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(input_acts), input_acts)

    def encode_sparse(self, input_acts: torch.Tensor, zero_positions: slice = slice(0, 1)):
        """[n_pos, d_model] -> (sparse [n_pos, d_transcoder] activations, encoder rows of the active features)."""
        W_enc = self.W_enc
        pre_acts = F.linear(input_acts.to(W_enc.dtype), W_enc, self.b_enc)
        acts = self.activation_function(pre_acts)
        acts[zero_positions] = 0
        sparse_acts = acts.to_sparse()
        _, feat_idx = sparse_acts.indices()
        return sparse_acts, W_enc[feat_idx]

    def decode_sparse(self, sparse_acts: torch.Tensor, input_acts: torch.Tensor | None = None):
        """-> (reconstruction [n_pos, d_model], decoder rows scaled by their activations)."""
        pos_idx, feat_idx = sparse_acts.indices()
        values = sparse_acts.values()
        W_dec = self._get_decoder_vectors(feat_idx.cpu())
        scaled_decoders = W_dec * values[:, None]
        n_pos = sparse_acts.shape[0]
        reconstruction = torch.zeros(n_pos, self.d_model, device=sparse_acts.device, dtype=sparse_acts.dtype)
        reconstruction = reconstruction.index_add_(0, pos_idx, scaled_decoders)
        if self.W_skip is not None:
            assert input_acts is not None, "Transcoder has skip connection but no input_acts were provided"
            reconstruction = reconstruction + self.compute_skip(input_acts)
        reconstruction = reconstruction + self.b_dec
        return reconstruction, scaled_decoders

    # -- serialisation -----------------------------------------------------------------------------------
    def state_tensors(self, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """The tensors written to ``layer_{i}.safetensors`` (CPU, contiguous)."""

        def prep(t):
            t = t.detach()
            if dtype is not None:
                t = t.to(dtype)
            return t.cpu().contiguous()

        out = {"W_enc": prep(self.W_enc), "W_dec": prep(self.W_dec), "b_enc": prep(self.b_enc), "b_dec": prep(self.b_dec)}
        if isinstance(self.activation_function, JumpReLU):
            out["activation_function.threshold"] = prep(self.activation_function.threshold)
        if self.W_skip is not None:
            out["W_skip"] = prep(self.W_skip)
        return out

    def to_safetensors(self, save_path: str | os.PathLike, dtype: torch.dtype | None = None) -> None:
        """Write the circuit-tracer layer file.  (TopK's k goes into config.yaml, not the file: circuit-tracer's
        ``load_transcoder`` loads every key with strict ``load_state_dict``, so an extra ``k`` key would break it.)"""
        save_file(self.state_tensors(dtype), str(save_path))

    def extra_repr(self) -> str:
        return (
            f"layer={self.layer_idx}, d_model={self.d_model}, d_transcoder={self.d_transcoder}, "
            f"activation={self.activation}, skip={self.W_skip is not None}, "
            f"lazy_encoder={self.lazy_encoder}, lazy_decoder={self.lazy_decoder}"
        )


SingleLayerTranscoder = PerLayerTranscoder  # circuit-tracer name


# --------------------------------------------------------------------------------------------------
# Transcoder set
# --------------------------------------------------------------------------------------------------
class TranscoderSet(nn.Module):
    """Per-layer transcoders for layers 0..n_layers-1 (same API as circuit-tracer's TranscoderSet, plus dict-like
    ``keys()/values()/items()/get()``).  ``iter(ts)`` yields transcoders in layer order, as in circuit-tracer."""

    def __init__(
        self,
        transcoders: Mapping[int, PerLayerTranscoder],
        feature_input_hook: str = QWEN_FEATURE_INPUT_HOOK,
        feature_output_hook: str = QWEN_FEATURE_OUTPUT_HOOK,
        scan_name: str | list[str] | None = None,
        config: dict | None = None,
    ):
        super().__init__()
        assert len(transcoders) > 0, "need at least one transcoder"
        assert set(transcoders.keys()) == set(range(max(transcoders.keys()) + 1)), (
            f"Each layer should have a transcoder, but got transcoders for layers {set(transcoders.keys())}"
        )
        self.transcoders = nn.ModuleList([transcoders[i] for i in range(len(transcoders))])
        self.n_layers = len(self.transcoders)
        self.d_transcoder = self.transcoders[0].d_transcoder
        self.d_model = self.transcoders[0].d_model
        for t in self.transcoders:
            assert t.d_transcoder == self.d_transcoder, (
                f"All transcoders must have the same d_transcoder, but got {t.d_transcoder} != {self.d_transcoder}"
            )
        self.feature_input_hook = feature_input_hook
        self.feature_output_hook = feature_output_hook
        self.scan_name = scan_name
        self.skip_connection = self.transcoders[0].W_skip is not None
        self.config = dict(config or {})

    # dict-like / sequence access
    def __len__(self) -> int:
        return self.n_layers

    def __getitem__(self, idx: int) -> PerLayerTranscoder:
        return self.transcoders[idx]  # type: ignore[return-value]

    def __iter__(self) -> Iterator[PerLayerTranscoder]:
        return iter(self.transcoders)  # type: ignore[arg-type]

    def __contains__(self, layer: object) -> bool:
        return isinstance(layer, int) and 0 <= layer < self.n_layers

    def keys(self):
        return range(self.n_layers)

    def values(self):
        return list(self.transcoders)

    def items(self):
        return list(enumerate(self.transcoders))

    def get(self, layer: int, default=None):
        return self.transcoders[layer] if layer in self else default

    @property
    def device(self) -> torch.device:
        return self.transcoders[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.transcoders[0].dtype

    # circuit-tracer API
    def apply_activation_function(self, layer_id: int, features: torch.Tensor) -> torch.Tensor:
        return self.transcoders[layer_id].activation_function(features)  # type: ignore[operator]

    def compute_skip(self, layer_id: int, inputs: torch.Tensor) -> torch.Tensor:
        return self.transcoders[layer_id].compute_skip(inputs)  # type: ignore[operator]

    def encode(self, input_acts: torch.Tensor) -> torch.Tensor:
        """[n_layers, ..., d_model] -> [n_layers, ..., d_transcoder]."""
        return torch.stack([t.encode(input_acts[i]) for i, t in enumerate(self.transcoders)], dim=0)  # type: ignore[operator]

    def encode_layer(self, x: torch.Tensor, layer_id: int, apply_activation_function: bool = True) -> torch.Tensor:
        return self.transcoders[layer_id].encode(x, apply_activation_function=apply_activation_function)  # type: ignore[operator]

    def _get_decoder_vectors(self, layer_id: int, features):
        return self.transcoders[layer_id]._get_decoder_vectors(features)  # type: ignore[operator]

    def decode(self, acts: torch.Tensor, input_acts: torch.Tensor | None) -> torch.Tensor:
        return torch.stack(
            [t.decode(acts[i], None if input_acts is None else input_acts[i]) for i, t in enumerate(self.transcoders)],  # type: ignore[operator]
            dim=0,
        )

    def select_decoder_vectors(self, features: torch.Tensor):
        if not features.is_sparse:
            features = features.to_sparse()
        all_layer_idx, all_pos_idx, all_feat_idx = features.indices()
        all_activations = features.values()
        all_scaled = []
        for unique_layer in all_layer_idx.unique():
            layer_mask = all_layer_idx == unique_layer
            dec = self._get_decoder_vectors(int(unique_layer.item()), all_feat_idx[layer_mask])
            all_scaled.append(all_activations[layer_mask].unsqueeze(-1) * dec)
        encoder_mapping = torch.arange(features._nnz(), device=features.device)
        return all_pos_idx, all_layer_idx, all_feat_idx, torch.cat(all_scaled), encoder_mapping

    def compute_attribution_components(self, mlp_inputs: torch.Tensor, zero_positions: slice = slice(0, 1)) -> dict:
        """Active features + their encoder / activation-scaled decoder vectors, exactly as circuit-tracer.

        mlp_inputs: [n_layers, n_pos, d_model].  Returns activation_matrix (sparse [n_layers, n_pos, d_transcoder]),
        reconstruction [n_layers, n_pos, d_model], encoder_vecs, decoder_vecs, encoder_to_decoder_map,
        decoder_locations.
        """
        reconstruction = torch.zeros_like(mlp_inputs)
        encoder_vectors, decoder_vectors, sparse_acts_list = [], [], []
        for layer, t in enumerate(self.transcoders):
            sparse_acts, active_encoders = t.encode_sparse(mlp_inputs[layer], zero_positions=zero_positions)  # type: ignore[operator]
            reconstruction[layer], active_decoders = t.decode_sparse(sparse_acts, mlp_inputs[layer])  # type: ignore[operator]
            encoder_vectors.append(active_encoders)
            decoder_vectors.append(active_decoders)
            sparse_acts_list.append(sparse_acts)
        activation_matrix = torch.stack(sparse_acts_list).coalesce()
        encoder_to_decoder_map = torch.arange(activation_matrix._nnz(), device=mlp_inputs.device)
        return {
            "activation_matrix": activation_matrix,
            "reconstruction": reconstruction,
            "encoder_vecs": torch.cat(encoder_vectors, dim=0),
            "decoder_vecs": torch.cat(decoder_vectors, dim=0),
            "encoder_to_decoder_map": encoder_to_decoder_map,
            "decoder_locations": activation_matrix.indices()[:2],
        }

    def to_safetensors(self, save_dir: str | os.PathLike, dtype: torch.dtype | None = None) -> None:
        os.makedirs(save_dir, exist_ok=True)
        for i, t in enumerate(self.transcoders):
            t.to_safetensors(os.path.join(save_dir, f"layer_{i}.safetensors"), dtype=dtype)  # type: ignore[operator]

    def extra_repr(self) -> str:
        return (
            f"n_layers={self.n_layers}, d_transcoder={self.d_transcoder}, "
            f"feature_input_hook={self.feature_input_hook!r}, feature_output_hook={self.feature_output_hook!r}, "
            f"scan_name={self.scan_name!r}"
        )


# --------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------
def load_transcoder(
    path: str | os.PathLike,
    layer: int,
    activation_fn: str | Callable | nn.Module | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    lazy_encoder: bool = True,
    lazy_decoder: bool = True,
    k: int | None = None,
) -> PerLayerTranscoder:
    """Load one ``layer_{i}.safetensors`` (circuit-tracer ``load_transcoder`` semantics).

    activation_fn: None -> JumpReLU if the file has ``activation_function.threshold``, else ReLU;
    or "jumprelu" | "relu" | "topk" (needs k) | a callable.
    """
    device = torch.device(device) if device is not None else get_default_device()
    path = str(path)
    param_dict: dict[str, torch.Tensor] = {}
    with safe_open(path, framework="pt", device=str(device)) as f:
        keys = list(f.keys())
        for key in keys:
            if (lazy_encoder and key == "W_enc") or (lazy_decoder and key == "W_dec"):
                continue
            param_dict[key] = f.get_tensor(key)
    param_dict.pop("k", None)  # a TopK k scalar some writers store in the file; k belongs in config.yaml
    d_transcoder = param_dict["b_enc"].shape[0]
    d_model = param_dict["b_dec"].shape[0]
    has_threshold = "activation_function.threshold" in param_dict

    if activation_fn is None or (isinstance(activation_fn, str) and activation_fn.lower() == "jumprelu"):
        activation = "jumprelu" if has_threshold else "relu"
        if activation_fn is not None and not has_threshold:
            raise ValueError(f"{path}: activation 'jumprelu' requested but the file has no activation_function.threshold")
    else:
        activation = activation_fn
        if has_threshold:  # a non-JumpReLU activation was forced; the threshold is not a parameter then
            param_dict.pop("activation_function.threshold")

    with torch.device("meta"):
        transcoder = PerLayerTranscoder(
            d_model,
            d_transcoder,
            activation,
            layer,
            skip_connection="W_skip" in param_dict,
            transcoder_path=path,
            lazy_encoder=lazy_encoder and "W_enc" in keys,
            lazy_decoder=lazy_decoder and "W_dec" in keys,
            device="meta",
            k=k,
        )
    transcoder.load_state_dict(param_dict, assign=True)
    return transcoder.to(dtype)


_HF_URI_RE = re.compile(r"^hf://")


def _parse_hf_ref(ref: str) -> tuple[str, str | None, str | None]:
    """'org/repo[/subfolder][@rev]' or 'hf://org/repo/sub?revision=rev' -> (repo_id, subfolder, revision)."""
    if _HF_URI_RE.match(ref):
        from urllib.parse import parse_qs, urlparse

        parsed = urlparse(ref)
        parts = parsed.path.lstrip("/").split("/", 1)
        repo_id = f"{parsed.netloc}/{parts[0]}"
        sub = parts[1] if len(parts) > 1 and parts[1] else None
        rev = parse_qs(parsed.query).get("revision", [None])[0] or None
        return repo_id, sub, rev
    path_part, _, rev = ref.partition("@")
    comps = path_part.split("/")
    if len(comps) < 2:
        raise ValueError(f"not a local directory or HF repo reference: {ref!r}")
    return "/".join(comps[:2]), ("/".join(comps[2:]) or None), (rev or None)


def _read_yaml(path: str | os.PathLike) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def _layer_files_in(directory: str | os.PathLike) -> dict[int, str]:
    files = glob.glob(os.path.join(str(directory), "layer_*.safetensors"))
    out = {}
    for fp in files:
        m = re.fullmatch(r"layer_(\d+)\.safetensors", os.path.basename(fp))
        if m:
            out[int(m.group(1))] = fp
    return dict(sorted(out.items()))


def _resolve(path_or_hf_repo: str, revision: str | None, local_files_only: bool) -> tuple[dict, dict[int, str], str]:
    """-> (config, {layer: local safetensors path}, scan_name)."""
    if os.path.isdir(path_or_hf_repo):
        cfg_path = os.path.join(path_or_hf_repo, "config.yaml")
        config = _read_yaml(cfg_path) if os.path.exists(cfg_path) else {}
        if "transcoders" in config:
            paths = {i: _resolve_entry(p, path_or_hf_repo, local_files_only) for i, p in enumerate(config["transcoders"])}
        else:
            paths = _layer_files_in(path_or_hf_repo)
        scan = config.get("scan_name") or config.get("scan") or str(Path(path_or_hf_repo).resolve())
        return config, paths, scan

    from huggingface_hub import hf_hub_download, snapshot_download

    repo_id, subfolder, rev = _parse_hf_ref(path_or_hf_repo)
    rev = revision or rev
    cfg_file = hf_hub_download(
        repo_id, "config.yaml", subfolder=subfolder, revision=rev, local_files_only=local_files_only
    )
    config = _read_yaml(cfg_file)
    if "transcoders" in config:
        paths = {i: _resolve_entry(p, None, local_files_only) for i, p in enumerate(config["transcoders"])}
    else:
        pattern = f"{subfolder}/layer_*.safetensors" if subfolder else "layer_*.safetensors"
        root = snapshot_download(repo_id, revision=rev, allow_patterns=[pattern], local_files_only=local_files_only)
        paths = _layer_files_in(os.path.join(root, subfolder) if subfolder else root)
    repo_info = repo_id if subfolder is None else f"{repo_id}//{subfolder}"
    scan = f"{repo_info}@{rev}" if rev else repo_info
    return config, paths, scan


def _resolve_entry(entry: str, base_dir: str | None, local_files_only: bool) -> str:
    if entry.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        repo_id, file_path, rev = _parse_hf_ref(entry)
        assert file_path is not None, f"no file in {entry}"
        return hf_hub_download(repo_id, file_path, revision=rev, local_files_only=local_files_only)
    if base_dir is not None and not os.path.isabs(entry):
        entry = os.path.join(base_dir, entry)
    if entry.endswith(".npz"):
        raise NotImplementedError("GemmaScope .npz transcoders are not supported; convert them to safetensors first")
    return entry


def load_transcoder_set(
    path_or_hf_repo: str | os.PathLike | Mapping[int, str],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    *,
    lazy_encoder: bool = False,
    lazy_decoder: bool = True,
    local_files_only: bool = False,
    revision: str | None = None,
    feature_input_hook: str | None = None,
    feature_output_hook: str | None = None,
    scan_name: str | None = None,
    activation: str | None = None,
    k: int | None = None,
) -> TranscoderSet:
    """Load a set of per-layer transcoders.

    path_or_hf_repo: a local directory (config.yaml + layer_{i}.safetensors), a HF reference
        ("mwhanna/qwen3-0.6b-transcoders-lowl0", "org/repo/subfolder@rev", "hf://org/repo/sub?revision=x"),
        or a dict {layer: safetensors path} (circuit-tracer style; then pass the hooks explicitly or get the
        Qwen defaults).
    lazy_encoder / lazy_decoder: keep W_enc / W_dec on disk and read them on access (defaults as circuit-tracer's
        ``load_transcoder_from_hub``: encoder in memory, decoder lazy).
    local_files_only: only use the HF cache (no network, no downloads).
    activation / k: override config.yaml (e.g. "topk" with k).  By default JumpReLU is used when a layer file has
        ``activation_function.threshold`` and ReLU otherwise (mwhanna's Qwen3-0.6B PLTs are ReLU).
    """
    device = torch.device(device) if device is not None else get_default_device()
    if isinstance(path_or_hf_repo, Mapping):
        config: dict = {}
        paths = {int(layer): str(p) for layer, p in path_or_hf_repo.items()}
        scan = scan_name
    else:
        config, paths, scan = _resolve(str(path_or_hf_repo), revision, local_files_only)
    if not paths:
        raise FileNotFoundError(f"no layer_*.safetensors found for {path_or_hf_repo!r}")
    if config.get("model_kind", "transcoder_set") != "transcoder_set":
        raise ValueError(f"model_kind {config.get('model_kind')!r} is not supported (only per-layer transcoder sets)")

    act = activation if activation is not None else config.get("activation")
    k = k if k is not None else config.get("k")
    if isinstance(act, str) and act.lower() not in ("topk", "relu"):
        act = None  # jumprelu / unknown -> infer from the file, as circuit-tracer does
    transcoders = {
        layer: load_transcoder(
            p, layer, activation_fn=act, device=device, dtype=dtype, lazy_encoder=lazy_encoder, lazy_decoder=lazy_decoder, k=k
        )
        for layer, p in paths.items()
    }
    return TranscoderSet(
        transcoders,
        feature_input_hook=feature_input_hook or config.get("feature_input_hook", QWEN_FEATURE_INPUT_HOOK),
        feature_output_hook=feature_output_hook or config.get("feature_output_hook", QWEN_FEATURE_OUTPUT_HOOK),
        scan_name=scan_name or scan,
        config=config,
    )


# --------------------------------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------------------------------
def save_transcoder_set(
    transcoders: TranscoderSet | Mapping[int, PerLayerTranscoder] | list[PerLayerTranscoder],
    save_dir: str | os.PathLike,
    *,
    model_name: str | None = None,
    feature_input_hook: str = QWEN_FEATURE_INPUT_HOOK,
    feature_output_hook: str = QWEN_FEATURE_OUTPUT_HOOK,
    dtype: torch.dtype | None = None,
    extra_config: dict | None = None,
) -> str:
    """Write ``config.yaml`` + ``layer_{i}.safetensors`` (loadable by circuit-tracer and :func:`load_transcoder_set`).

    The layer files are written first and config.yaml last, so a directory with a config.yaml is complete.
    extra_config: additional (YAML-serialisable) keys, e.g. training statistics; circuit-tracer ignores them.
    """
    import yaml

    if isinstance(transcoders, TranscoderSet):
        items = transcoders.items()
        feature_input_hook = transcoders.feature_input_hook
        feature_output_hook = transcoders.feature_output_hook
    elif isinstance(transcoders, Mapping):
        items = sorted(transcoders.items())
    else:
        items = list(enumerate(transcoders))
    layers = [layer for layer, _ in items]
    assert layers == list(range(len(layers))), f"layers must be 0..n-1, got {layers}"

    os.makedirs(save_dir, exist_ok=True)
    cfg_path = os.path.join(save_dir, "config.yaml")
    if os.path.exists(cfg_path):
        os.remove(cfg_path)
    for layer, t in items:
        t.to_safetensors(os.path.join(save_dir, f"layer_{layer}.safetensors"), dtype=dtype)

    first = items[0][1]
    config: dict[str, Any] = {}
    if model_name is not None:
        config["model_name"] = model_name
    config.update(
        model_kind="transcoder_set",
        feature_input_hook=feature_input_hook,
        feature_output_hook=feature_output_hook,
    )
    if isinstance(first.activation_function, TopK):
        config.update(activation="topk", k=int(first.activation_function.k))
    if extra_config:
        config.update({key: v for key, v in extra_config.items() if key not in config})
    tmp = cfg_path + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    os.replace(tmp, cfg_path)
    return str(save_dir)


# --------------------------------------------------------------------------------------------------
# Normalisation folding
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def fold_normalization(
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
    *,
    in_mean: torch.Tensor | None = None,
    in_scale: float | torch.Tensor = 1.0,
    out_scale: float | torch.Tensor = 1.0,
    threshold: float | torch.Tensor | None = None,
    layer_idx: int = 0,
    activation: str = "jumprelu",
    k: int | None = None,
    scale_activations: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = "cpu",
) -> PerLayerTranscoder:
    """Turn a transcoder trained on normalised data into a raw-space PerLayerTranscoder.

    Training space:  x_n = (x - in_mean) / in_scale,   y_n = y / out_scale,
                     y_n ~ act(W_enc x_n + b_enc; threshold) @ W_dec + b_dec.
    Returned (raw) transcoder maps the raw MLP input x to the raw MLP output y exactly.

    scale_activations=True (default) multiplies pre-activations, activations and the threshold by out_scale and leaves
    W_dec unchanged -- so with unit-norm training decoder rows each raw-space activation equals the L2 norm of
    that feature's write into the residual stream.  (Valid for ReLU/JumpReLU/TopK: positively homogeneous.)
    scale_activations=False keeps activations in training units and multiplies W_dec by out_scale instead.
    """
    f64 = torch.float64
    W_enc, b_enc, W_dec, b_dec = (t.detach().to("cpu", f64) for t in (W_enc, b_enc, W_dec, b_dec))
    d_transcoder, d_model = W_enc.shape
    s_in = torch.as_tensor(in_scale, dtype=f64).cpu()
    s_out = torch.as_tensor(out_scale, dtype=f64).cpu()
    mu = torch.zeros(d_model, dtype=f64) if in_mean is None else in_mean.detach().to("cpu", f64)

    W_enc_raw = W_enc / s_in
    b_enc_raw = b_enc - W_enc_raw @ mu
    if scale_activations:
        c_act, c_dec = s_out, torch.ones((), dtype=f64)
    else:
        c_act, c_dec = torch.ones((), dtype=f64), s_out
    thr = None
    if threshold is not None:
        thr = torch.as_tensor(threshold, dtype=f64).cpu().expand(d_transcoder) * c_act

    t = PerLayerTranscoder(
        d_model, d_transcoder, activation, layer_idx, device="cpu", dtype=dtype,
        threshold=thr if thr is not None else 0.0, k=k,
    )
    t.W_enc.copy_((W_enc_raw * c_act).to(dtype))
    t.b_enc.copy_((b_enc_raw * c_act).to(dtype))
    t.W_dec.copy_((W_dec * c_dec).to(dtype))
    t.b_dec.copy_((b_dec * s_out).to(dtype))
    return t.to(device) if device is not None else t
