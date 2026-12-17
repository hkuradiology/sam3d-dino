"""Load the cross-attention head and stream embeddings."""

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file

if TYPE_CHECKING:
    from models.sam3d_dino import XRayToVoxelDino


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
