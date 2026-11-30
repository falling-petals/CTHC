"""Load the pinned SCTransNet backbone from an author checkout."""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import torch
from torch import Tensor, nn


AUTHOR_COMMIT = "e0276283794e9a54db334c2105f6e70107312202"
SOURCE_HASHES = {
    "model/SCTransNet.py": "5fb7ce711f190ead2bfcc910d2971266b2561e643c9f8a524d2032ffd48c0aeb",
    "model/Config.py": "b7e3e67c379ef4638605ebe612336b0c3cdb1a97f4d6fe731dec80b4847d5596",
}
MEAN = 87.41673278808594
STD = 39.154205322265625


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_source(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _initialize_weights(module: nn.Module) -> None:
    name = type(module).__name__
    if "Conv" in name or "Linear" in name:
        nn.init.kaiming_normal_(module.weight, a=0, mode="fan_in")
    elif "BatchNorm" in name:
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def build_model(source: Path, *, initialize: bool = False) -> nn.Module:
    """Construct the six-head model used for training and inference."""
    for name, expected in SOURCE_HASHES.items():
        path = source / name
        if not path.is_file() or checkpoint_sha256(path) != expected:
            raise ValueError(f"Expected SCTransNet {AUTHOR_COMMIT} file {path}")
    config = _load_source(source / "model/Config.py", "_cthc_sctransnet_config")
    implementation = _load_source(source / "model/SCTransNet.py", "_cthc_sctransnet_model")
    model = implementation.SCTransNet(
        config.get_SCTrans_config(), n_channels=1, n_classes=1, img_size=256,
        mode="train", deepsuper=True,
    )
    if initialize:
        model.apply(_initialize_weights)
    return model


def load_model_state(model: nn.Module, path: Path) -> None:
    """Load a tensor state dict or an archive containing model or state_dict."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping):
        state = state.get("model", state.get("state_dict", state))
    if not isinstance(state, Mapping) or not state or any(
        not isinstance(key, str) or not isinstance(value, Tensor) for key, value in state.items()
    ):
        raise ValueError("Expected a tensor state dict in the checkpoint")
    keys = list(state)
    for prefix in ("module.", "model."):
        if all(key.startswith(prefix) for key in keys):
            state = {key.removeprefix(prefix): value for key, value in state.items()}
            keys = list(state)
    model.load_state_dict(state, strict=True)
