"""Extract and load the cross-attention head and stream embeddings."""

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file

if TYPE_CHECKING:
    from models.sam3d_dino import XRayToVoxelDino

HEAD_ELEMENTS = 17_924_360


def head_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {key: value.detach().cpu().contiguous() for key, value in state.items()
              if key == "stream_emb" or key.startswith("head.")}
    if "stream_emb" not in result or sum(tensor.numel() for tensor in result.values()) != HEAD_ELEMENTS:
        raise ValueError("Expected the two-block ViT-B latent head and its stream embeddings")
    if not all(torch.isfinite(tensor).all() for tensor in result.values()):
        raise ValueError("Nonfinite values in learned weights")
    return result


def load_head(model: "XRayToVoxelDino", path: Path) -> None:
    state = load_file(path)
    if set(state) != {key for key, _ in model.named_parameters()
                      if key == "stream_emb" or key.startswith("head.")}:
        raise ValueError(f"{path} does not match the model head")
    model.head.load_state_dict(
        {key.removeprefix("head."): tensor for key, tensor in state.items() if key.startswith("head.")},
        strict=True,
    )
    with torch.no_grad():
        if model.stream_emb.shape != state["stream_emb"].shape:
            raise ValueError(f"Wrong stream embedding shape in {path}")
        model.stream_emb.copy_(state["stream_emb"])
