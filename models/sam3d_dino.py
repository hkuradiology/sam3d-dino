"""DINO-family radiograph and mask encoders for 3D lung reconstruction.

A cross-attention head maps the two token streams to a (B, 8, 16, 16, 16)
latent. The frozen SparseStructureDecoder produces (B, 1, 64, 64, 64)
occupancy logits.

Three backends are supported, chosen via the ``backend`` argument:

* ``"dinov2"``     – Facebook DINOv2 ViT-B/14 via torch.hub.
* ``"dinov3"``     – Meta DINOv3 ViT-B/16 (LVD-1689M pretraining)
                     using the native DINOv3 code shipped inside the
                     cloned MedDINOv3 repository.
* ``"meddinov3"``  – MedDINOv3 ViT-B/16 (CT-3M pretraining) using the
                     same native DINOv3 code plus the MedDINOv3 weights.

"""
from __future__ import annotations

import os
os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import sys
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SS_DECODER_CKPT = REPO_ROOT / "checkpoints" / "ss_decoder.ckpt"
SS_DECODER_KW = dict(
    out_channels=1,
    latent_channels=8,
    num_res_blocks=2,
    channels=[512, 128, 32],
    num_res_blocks_middle=2,
    reshape_input_to_cube=False,
)
LATENT_CH = 8
LATENT_SIZE = 16
OUT_SIZE = 64

# ─── canonical HF / cached weight locations for the DINOv3 / MedDINOv3 backbones
DEFAULT_DINOV3_REPO    = "Fanqi-Lin-IR/dinov3_vitb16"            # raw .pth from LVD-1689M pretraining
DEFAULT_MEDDINOV3_REPO = "ricklisz123/MedDINOv3-ViTB-16-CT-3M"  # HF model page for MedDINOv3 ViT-B/16 (CT-3M)


class DinoBackbone(nn.Module):
    """Frozen DINOv2 wrapper that returns (cls + patch) tokens.

    Accepts 1- or 3-channel inputs at arbitrary resolution; resizes to
    ``input_size`` and replicates a single channel to 3 to match DINOv2.
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __init__(self, model_name: str = "dinov2_vitb14",
                 input_size: int = 224):
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            local = os.environ.get("DINOV2_SOURCE")
            self.backbone = torch.hub.load(
                local or "facebookresearch/dinov2", model_name,
                source="local" if local else "github", trust_repo=True, verbose=False,
            )
        self.embed_dim = int(self.backbone.embed_dim)
        self.input_size = int(input_size)
        self.patch_size = 14
        self.register_buffer(
            "mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False,
        )
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):  # noqa: D401
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, 1 or 3, H, W) → tokens (B, T, D) with T = 1 + (S/14)**2."""
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size),
                              mode="bilinear", align_corners=False)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        out = self.backbone.forward_features(x)
        tokens = torch.cat(
            [out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]],
            dim=1,
        )
        return tokens


# ─── Shared helper: a thin ImageNet-normalised wrapper around DinoVisionTransformer ─

class _DinoNativeBackbone(nn.Module):
    """Common image preprocessing + token assembly for the native DINOv3 / MedDINOv3 backbones.

    Both DINOv3 and MedDINOv3 share the same ``DinoVisionTransformer``
    class (vendored inside the MedDINOv3 clone); they only differ in
    the loaded weights.  We standardise the public surface to:

        forward(x)  →  tokens : (B, T, D)

    where ``T = 1 + (input_size // patch_size)**2`` — CLS token followed
    by patch tokens, RoPE-positional-aware, with image normalisation
    matching the DINOv3 paper (ImageNet mean/std for LVD-1689M weights).
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __init__(self, vit_model: nn.Module, input_size: int = 224,
                 patch_size: int = 16, n_storage_tokens: int = 0):
        super().__init__()
        self.vit = vit_model
        self.input_size = int(input_size)
        self.patch_size = int(patch_size)
        self.embed_dim = int(vit_model.embed_dim)
        self.n_storage_tokens = int(n_storage_tokens)
        self.register_buffer(
            "mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False,
        )
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.vit.eval()

    def train(self, mode: bool = True):  # noqa: D401
        super().train(mode)
        self.vit.eval()
        return self

    @property
    def n_tokens(self) -> int:
        s = self.input_size // self.patch_size
        return 1 + s * s

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, 1 or 3, H, W) → tokens (B, T, D)."""
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size),
                              mode="bilinear", align_corners=False)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        feats = self.vit.forward_features(x)   # dict
        cls    = feats["x_norm_clstoken"].unsqueeze(1)            # (B, 1, D)
        patches = feats["x_norm_patchtokens"]                     # (B, N, D)
        return torch.cat([cls, patches], dim=1)


def _import_dinov3_native():
    """Make the native DINOv3 / MedDINOv3 code importable.

    The MedDINOv3 repository vendors the DINOv3 source tree under
    ``…/MedDINOv3/nnUNet/nnunetv2/training/nnUNetTrainer/dinov3/dinov3`` —
    inserting its parent directory onto ``sys.path`` lets us ``import
    dinov3.models.vision_transformer``.
    """
    upstream = Path(os.environ.get("MEDDINOV3_ROOT", REPO_ROOT / "external" / "MedDINOv3"))
    repo_parent = upstream / "nnUNet/nnunetv2/training/nnUNetTrainer/dinov3"
    if not (repo_parent / "dinov3").exists():
        raise RuntimeError(
            "DINOv3 source not found at "
            f"{repo_parent / 'dinov3'}."
        )
    parent = str(repo_parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from dinov3.models.vision_transformer import vit_base  # type: ignore  # noqa: E402
    return vit_base


# ─── DINOv3 backbone ─────────────────────────────────────────────────────────

class DinoV3Backbone(_DinoNativeBackbone):
    """Meta DINOv3 ViT-B/16 (LVD-1689M pretraining).

    Loads ``dinov3_vitb16_pretrain_lvd1689m-*.pth`` from the public
    ``Fanqi-Lin-IR/dinov3_vitb16`` HuggingFace mirror.
    """

    DEFAULT_REPO = DEFAULT_DINOV3_REPO

    def __init__(self, input_size: int = 224, repo_id: str | None = None,
                 ckpt_filename: str | None = None):
        vit_base = _import_dinov3_native()
        # Defaults taken from the Meta DINOv3 `vitb_reg4` config
        # (registers = 4, qkv_bias = True, LayerScale = 1.0).
        model = vit_base(
            patch_size=16,
            drop_path_rate=0.0,
            layerscale_init=1.0,
            n_storage_tokens=4,
            qkv_bias=True,
            mask_k_bias=True,
        )
        super().__init__(vit_model=model, input_size=input_size,
                         patch_size=16, n_storage_tokens=4)
        repo_id = repo_id or self.DEFAULT_REPO
        if ckpt_filename is None and repo_id != self.DEFAULT_REPO:
            raise ValueError("An explicit checkpoint filename is required for a different DINOv3 repository")
        ckpt_filename = ckpt_filename or "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        self._load_state(repo_id, ckpt_filename)

    def _load_state(self, repo_id: str, filename: str) -> None:
        from huggingface_hub import hf_hub_download
        revision = "5cede9da4ba136ba3abdf24a05a1fef671b81098" if repo_id == self.DEFAULT_REPO else None
        ckpt_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if not isinstance(sd, dict) or "patch_embed.proj.weight" not in sd:
            raise RuntimeError(
                f"Unexpected checkpoint structure for DINOv3 in {ckpt_path}; "
                "expected a bare state_dict with `patch_embed.proj.weight`."
            )
        backbone = {k: v for k, v in sd.items() if not k.startswith("head.")}
        self.vit.load_state_dict(backbone, strict=True)
        print(f"[dinov3] loaded weights from {ckpt_path}", flush=True)


# ─── MedDINOv3 backbone ──────────────────────────────────────────────────────

class MedDinoV3Backbone(_DinoNativeBackbone):
    """MedDINOv3 ViT-B/16 (CT-3M domain-adaptive pretraining).

    Loads the public ``ricklisz123/MedDINOv3-ViTB-16-CT-3M`` HuggingFace
    checkpoint using the ``backbone.``-stripping convention from the
    MedDINOv3 release.
    """

    DEFAULT_REPO = DEFAULT_MEDDINOV3_REPO

    def __init__(self, input_size: int = 224, repo_id: str | None = None):
        vit_base = _import_dinov3_native()
        # Defaults from the MedDINOv3 README "How to Get Started" snippet
        model = vit_base(
            patch_size=16,
            drop_path_rate=0.2,
            layerscale_init=1.0e-5,
            n_storage_tokens=4,
            qkv_bias=False,
            mask_k_bias=True,
        )
        super().__init__(vit_model=model, input_size=input_size,
                         patch_size=16, n_storage_tokens=4)
        repo_id = repo_id or self.DEFAULT_REPO
        self._load_state(repo_id)

    def _load_state(self, repo_id: str) -> None:
        """Load the selected release with its backbone-prefix convention."""
        from huggingface_hub import hf_hub_download
        revision = "20d233b0ce1b1f93c46550787cf4b409a6f4a95e" if repo_id == self.DEFAULT_REPO else None
        ckpt_path = Path(hf_hub_download(repo_id=repo_id, filename="model.pth", revision=revision))
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

        # Strip ``teacher`` / ``model`` / ``state_dict`` wrappers.
        if isinstance(sd, dict) and "teacher" in sd and isinstance(sd["teacher"], dict):
            sd = sd["teacher"]
        elif isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        elif isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]

        # Strip ``backbone.`` prefix used by the MedDINOv3 trainer.
        sd = {k[len("backbone."):] if k.startswith("backbone.") else k: v
              for k, v in sd.items()}
        # Drop DINO/iBOT head weights — backbone-only.
        drop_prefixes = ("dino_head.", "ibot.", "head.")
        sd = {k: v for k, v in sd.items()
              if not any(k.startswith(p) for p in drop_prefixes)}

        self.vit.load_state_dict(sd, strict=True)
        print(f"[meddinov3] loaded weights from {ckpt_path}", flush=True)


# ─── cross-attention head: tokens → (B, 8, 16, 16, 16) ────────────────────────

class _CrossAttnBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_q  = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(embed_dim)
        h = int(embed_dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, h), nn.GELU(), nn.Linear(h, embed_dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q2, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv),
                          need_weights=False)
        q = q + q2
        q = q + self.ff(self.norm_ff(q))
        return q


class DinoToLatentHead(nn.Module):
    """Learnable cross-attn head: token sequence → (B, 8, 16, 16, 16) latent."""

    def __init__(
        self,
        token_dim: int,
        latent_channels: int = LATENT_CH,
        latent_size: int = LATENT_SIZE,
        num_blocks: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        n_q = latent_size ** 3

        self.in_proj = nn.Linear(token_dim, token_dim)
        self.queries = nn.Parameter(torch.empty(n_q, token_dim))
        nn.init.normal_(self.queries, std=1.0 / (token_dim ** 0.5))

        self.blocks = nn.ModuleList([
            _CrossAttnBlock(token_dim, num_heads, mlp_ratio)
            for _ in range(num_blocks)
        ])
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(token_dim)
        self.out_proj = nn.Linear(token_dim, latent_channels)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T, D)  →  (B, C, S, S, S)."""
        b = tokens.shape[0]
        kv = self.in_proj(tokens)
        q = self.queries.unsqueeze(0).expand(b, -1, -1).contiguous()
        for blk in self.blocks:
            q = blk(q, kv)
        q = self.dropout(q)
        out = self.out_proj(self.out_norm(q))                # (B, n_q, C)
        s = self.latent_size
        out = out.permute(0, 2, 1).contiguous().view(b, self.latent_channels,
                                                     s, s, s)
        return out


# ─── helpers ──────────────────────────────────────────────────────────────────

def _new_ss_decoder() -> nn.Module:
    source = str(Path(os.environ.get("SAM3D_OBJECTS_ROOT", REPO_ROOT / "external" / "sam-3d-objects")))
    if source not in sys.path:
        sys.path.insert(0, source)
    from sam3d_objects.model.backbone.tdfy_dit.models.sparse_structure_vae import SparseStructureDecoder

    return SparseStructureDecoder(**SS_DECODER_KW)


def _load_ss_decoder(ckpt_path: Path) -> nn.Module:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Supply the pretrained SAM 3D Objects decoder: {ckpt_path}")
    decoder = _new_ss_decoder()
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = state.get("state_dict", state) if isinstance(state, dict) else state
    sd = {k.replace("model.", "", 1): v for k, v in sd.items()}
    decoder.load_state_dict(sd, strict=True)
    return decoder


# ─── factory: build the frozen backbone for a given backend ───────────────────

def _make_backbone(backend: str, input_size: int = 224):
    """Return a frozen image backbone that emits (B, T, D) tokens."""
    backend = backend.lower()
    if backend == "dinov2":
        return DinoBackbone(input_size=input_size)
    if backend == "dinov3":
        return DinoV3Backbone(input_size=input_size)
    if backend == "meddinov3":
        return MedDinoV3Backbone(input_size=input_size)
    raise ValueError(
        f"Unknown backend {backend!r}; expected one of dinov2, dinov3, meddinov3"
    )


# ─── X-ray → voxel (DINOv2 / DINOv3 / MedDINOv3 backends) ─────────────────────

class XRayToVoxelDino(nn.Module):
    """DRR + 2-D mask → (B, 1, 64, 64, 64).

    Two streams of the chosen frozen ViT backbone (image, mask) →
    concat tokens (+ learned stream emb) → cross-attention head →
    SparseStructureDecoder.
    """

    def __init__(
        self,
        ss_decoder_ckpt: str | Path = DEFAULT_SS_DECODER_CKPT,
        backend: str = "dinov2",
        dino_input_size: int = 224,
        head_blocks: int = 2,
        head_heads: int = 8,
        head_dropout: float = 0.1,
    ):
        super().__init__()
        self.backend = backend.lower()
        self.dino = _make_backbone(self.backend, input_size=dino_input_size)
        d = self.dino.embed_dim

        # one learned vector per "stream" (image, mask) added to every token
        self.stream_emb = nn.Parameter(torch.zeros(2, d))
        nn.init.normal_(self.stream_emb, std=1.0 / (d ** 0.5))

        self.head = DinoToLatentHead(
            token_dim=d, num_blocks=head_blocks, num_heads=head_heads,
            dropout=head_dropout,
        )

        self.decoder = _load_ss_decoder(Path(ss_decoder_ckpt))
        self.decoder.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        self.decoder.eval()
        return self

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def count_parameters(self) -> dict[str, int | str]:
        head_params = self.stream_emb.numel() + sum(p.numel() for p in self.head.parameters())
        dec_total   = sum(p.numel() for p in self.decoder.parameters())
        dec_train   = sum(p.numel() for p in self.decoder.parameters()
                          if p.requires_grad)
        dino_total  = sum(p.numel() for p in self.dino.parameters())
        return {
            "dino_total":       dino_total,
            "head_trainable":   head_params,
            "decoder_total":    dec_total,
            "decoder_trainable": dec_train,
            "backend":          self.backend,
        }

    def forward(self, drr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        img_tok  = self.dino(drr)  + self.stream_emb[0]      # (B, T, D)
        mask_tok = self.dino(mask) + self.stream_emb[1]      # (B, T, D)
        tokens = torch.cat([img_tok, mask_tok], dim=1)       # (B, 2T, D)
        latent = self.head(tokens)                           # (B, 8, 16, 16, 16)
        return self.decoder(latent)                          # (B, 1, 64, 64, 64)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, logits.dim()))
    inter = (probs * target).sum(dims)
    union = probs.sum(dims) + target.sum(dims)
    return 1.0 - ((2.0 * inter + eps) / (union + eps)).mean()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, bce_weight: float = 0.5) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dsc = soft_dice_loss(logits, target)
    return bce_weight * bce + (1.0 - bce_weight) * dsc
