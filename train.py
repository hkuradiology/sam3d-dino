"""Train SAM3D-DINO or XRayWizard and select the best validation Dice."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, RandomPerspective
from torchvision.transforms import functional as TF

from data.datasets import Case, make_splits
from data.preprocessing import PREDICTED_LUNG_KEY, load_radiograph, percentile_normalize, resize_normalized
from models.checkpoints import head_state
from models.sam3d_dino import XRayToVoxelDino, bce_dice_loss


def augment_wizard(image: torch.Tensor) -> torch.Tensor:
    height, width = image.shape[-2:]
    dx, dy = round(0.1 * width), round(0.1 * height)
    angle = float(torch.empty(1).uniform_(-5, 5))
    shift = [int(torch.randint(-dx, dx + 1, (1,))), int(torch.randint(-dy, dy + 1, (1,)))]
    scale = float(torch.empty(1).uniform_(0.9, 1.1))
    image = TF.affine(image, angle, shift, scale, [0.0, 0.0], InterpolationMode.BILINEAR, fill=0.0)
    start, end = RandomPerspective.get_params(width, height, distortion_scale=0.1)
    return TF.perspective(image, start, end, InterpolationMode.BILINEAR, fill=0.0)


class TrainingCases(Dataset):
    def __init__(
        self, cases: list[Case], mask_roots: dict[str, Path | None], *,
        use_masks: bool, augment: bool = False,
    ):
        self.cases = cases
        self.mask_roots = mask_roots
        self.use_masks = use_masks
        self.augment = augment

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        case = self.cases[index]
        xray = load_radiograph(case.image_path)
        xray = resize_normalized(percentile_normalize(xray, training=True))
        image = torch.from_numpy(xray)[None]
        target = torch.from_numpy(case.target(training=True).astype(np.float32))[None]
        batch = {"image": augment_wizard(image) if self.augment else image, "target": target}
        if self.use_masks:
            root = self.mask_roots[case.source]
            if root is not None:
                mask_path = root / case.case_id / "mask2d.npz"
            elif case.source == "totalseg":
                mask_path = case.folder / "masks2d_pred.npz"
            else:
                raise ValueError("--lidc-masks is required for LIDC-IDRI mask inputs")
            with np.load(mask_path, allow_pickle=False) as archive:
                mask = resize_normalized((archive[PREDICTED_LUNG_KEY] > 0.5).astype(np.float32), mask=True)
            batch["mask"] = torch.from_numpy(mask)[None]
        return batch


def occupancy_dice(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = (logits.detach().float().sigmoid() > 0.5).flatten(1)
    truth = target.flatten(1)
    return float(((2 * (pred * truth).sum(1) + 1) / (pred.sum(1) + truth.sum(1) + 1)).mean())


def epoch(
    model: torch.nn.Module, loader: DataLoader, device: torch.device, scaler: torch.amp.GradScaler,
    *, optimiser: torch.optim.Optimizer | None = None,
    discriminator: torch.nn.Module | None = None,
    disc_optimiser: torch.optim.Optimizer | None = None,
    gan_weight: float = 0.01,
) -> dict[str, float]:
    from baselines.xraywizard import xraywizard_gan_loss

    training = optimiser is not None
    model.train(training)
    if discriminator is not None:
        discriminator.train(training)
    count = 0
    loss_sum = dice_sum = 0.0
    for batch in loader:
        image, target = batch["image"].to(device), batch["target"].to(device)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                logits = model(image, batch["mask"].to(device)) if "mask" in batch else model(image)
                loss = (
                    bce_dice_loss(logits, target) if "mask" in batch
                    else torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
                )
            if discriminator is not None and disc_optimiser is not None and training:
                with torch.autocast(device.type, enabled=scaler.is_enabled()):
                    fake = logits.sigmoid()
                    dloss = 0.5 * (
                        xraywizard_gan_loss(discriminator(image, target), real=True)
                        + xraywizard_gan_loss(discriminator(image, fake.detach()), real=False)
                    )
                disc_optimiser.zero_grad(set_to_none=True)
                scaler.scale(dloss).backward()
                scaler.step(disc_optimiser)
                discriminator.requires_grad_(False)
                with torch.autocast(device.type, enabled=scaler.is_enabled()):
                    loss = loss + gan_weight * xraywizard_gan_loss(discriminator(image, fake), real=True)
            if optimiser is not None:
                optimiser.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimiser)
                scaler.update()
                if discriminator is not None:
                    discriminator.requires_grad_(True)
        size = image.shape[0]
        count += size
        loss_sum += float(loss.detach()) * size
        dice_sum += occupancy_dice(logits, target) * size
    if not count:
        raise ValueError("No complete batches; check split size and batch size")
    return {"loss": loss_sum / count, "dice": dice_sum / count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Training configuration in configs/")
    parser.add_argument("--totalseg", type=Path, required=True, help="Prepared TotalSegmentator dataset")
    parser.add_argument("--lidc", type=Path, help="Prepared LIDC-IDRI dataset for joint training")
    parser.add_argument("--totalseg-masks", type=Path, help="Directory of predicted TotalSegmentator masks")
    parser.add_argument("--lidc-masks", type=Path, help="Directory of predicted LIDC-IDRI masks")
    parser.add_argument("--regime", choices=("synthetic", "joint"), help="Override the configured training cohorts")
    parser.add_argument("--decoder", type=Path, help="Pretrained SAM 3D Objects decoder checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="New directory for checkpoints and validation history")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    regime = args.regime or cfg["regime"]
    if regime not in {"synthetic", "joint"}:
        parser.error("Training regime must be synthetic or joint")
    is_wizard = cfg["encoder"] == "xraywizard"
    if regime == "joint" and args.lidc is None:
        parser.error("Joint training requires --lidc")
    if not is_wizard and args.decoder is None:
        parser.error("SAM3D-DINO training requires --decoder")
    if not is_wizard and regime == "joint" and args.lidc_masks is None:
        parser.error("Joint SAM3D-DINO training requires --lidc-masks")
    device = torch.device(args.device)
    if cfg["amp"] and device.type != "cuda":
        parser.error("AMP training requires a CUDA device")
    seed = cfg.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    _, splits = make_splits(args.totalseg, "totalseg")
    if regime == "joint":
        _, real = make_splits(args.lidc, "lidc")
        for split in splits:
            splits[split].extend(real[split])
    loaders = {}
    for split in ("train", "val"):
        dataset = TrainingCases(splits[split], {"totalseg": args.totalseg_masks, "lidc": args.lidc_masks},
                                use_masks=not is_wizard, augment=is_wizard and split == "train")
        loaders[split] = DataLoader(
            dataset, batch_size=cfg["batch_size"], shuffle=split == "train", num_workers=args.workers,
            generator=torch.Generator().manual_seed(seed), drop_last=split == "train",
            pin_memory=device.type == "cuda",
        )
    discriminator = disc_optimiser = None
    if is_wizard:
        from baselines.xraywizard import XRayWizard, XRayWizardPatchDiscriminators

        model = XRayWizard().to(device)
        discriminator = XRayWizardPatchDiscriminators().to(device)
        optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        disc_optimiser = torch.optim.Adam(discriminator.parameters(), lr=cfg["lr"])
    else:
        model = XRayToVoxelDino(ss_decoder_ckpt=args.decoder, backend=cfg["encoder"]).to(device)
        optimiser = torch.optim.AdamW(model.trainable_parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["amp"])
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / ("best.pt" if is_wizard else "best.safetensors")
    best = -1.0
    history = []
    for number in range(1, cfg["epochs"] + 1):
        train = epoch(model, loaders["train"], device, scaler, optimiser=optimiser,
                      discriminator=discriminator, disc_optimiser=disc_optimiser, gan_weight=cfg.get("gan_weight", 0.01))
        validation = epoch(model, loaders["val"], device, scaler)
        row = {"epoch": number, "train": train, "val": validation}
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation["dice"] > best:
            best = validation["dice"]
            if is_wizard:
                torch.save({"model": model.state_dict(), "epoch": number}, output)
            else:
                metadata = {"recipe": args.config.stem, "epoch": str(number)}
                if regime == "joint":
                    metadata["clinical_mask"] = "torchxrayvision"
                save_file(head_state(model.state_dict()), output, metadata=metadata)
        (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Best validation Dice {best:.6f}: {output}")


if __name__ == "__main__":
    main()
