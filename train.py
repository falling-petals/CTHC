"""Train the IRSTD-1k SCTransNet baseline and its paired CTHC fine-tuning arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_cdt, find_objects, label, maximum_filter
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from backbone import MEAN, STD, build_model, checkpoint_sha256, load_model_state


BASE_EPOCH = {43: 59, 44: 67}
SPLIT_HASHES = (
    "ca76ea9870443abc496369a102af2fbffae7af301bd3aa626e1ef18ed54f0692",
    "8b086fcd2a65df569e49f7a26bd12ab83f1f01ea6caa04bea27e3bd3f069f8aa",
)
NORM = MEAN, STD
CROP_SIZE = 256
NATIVE_SIZE = 512


def list_text(ids: list[str]) -> str:
    return "\n".join(ids) + "\n"


def training_ids(trainval: Path) -> tuple[list[str], list[str]]:
    ids = [line.strip() for line in trainval.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(ids) != 800 or len(set(ids)) != 800 or any(not re.fullmatch(r"XDU[0-9]+", x) for x in ids):
        raise ValueError("Expected the 800 unique image IDs in the official IRSTD-1k trainval.txt")
    shuffled = ids.copy()
    random.Random(42).shuffle(shuffled)
    development = set(shuffled[:160])
    train = [image_id for image_id in ids if image_id not in development]
    dev = [image_id for image_id in ids if image_id in development]
    if tuple(hashlib.sha256(list_text(split).encode()).hexdigest() for split in (train, dev)) != SPLIT_HASHES:
        raise ValueError("The official trainval.txt image IDs or their order differ from the paper's split")
    return train, dev


def dataset_dirs(root: Path) -> tuple[Path, Path]:
    for image_dir, mask_dir in (("IRSTD1k_Img", "IRSTD1k_Label"), ("images", "masks")):
        paths = root / image_dir, root / mask_dir
        if all(path.is_dir() for path in paths):
            return paths
    raise FileNotFoundError("Point --data to the extracted IRSTD-1k directory containing image and mask folders")


def read_image(path: Path, mode: str, *, resize: bool = False) -> np.ndarray:
    with Image.open(path) as source:
        if source.format != "PNG" or source.size != (NATIVE_SIZE, NATIVE_SIZE):
            raise ValueError(f"Expected a 512 x 512 IRSTD-1k PNG: {path.name}")
        gray = source.convert(mode)
        if resize:
            gray = gray.resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
        return np.array(gray, dtype=np.float32)


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        values = np.asarray(source)
        if source.format != "PNG" or values.shape != (NATIVE_SIZE, NATIVE_SIZE) or values.dtype != np.uint8:
            raise ValueError(f"Expected a 512 x 512 uint8 single-channel PNG mask: {path.name}")
        return values >= 128


def fit_normalization(image_dir: Path, ids: list[str]) -> tuple[float, float]:
    means, stds = [], []
    for image_id in ids:
        image = read_image(image_dir / f"{image_id}.png", "I")
        means.append(image.mean())
        stds.append(image.std())
    result = float(np.mean(means)), float(np.mean(stds))
    if not np.allclose(result, NORM, rtol=0, atol=1e-5):
        raise ValueError(f"Source image normalization differs from the paper: {result}")
    return NORM


def training_crop(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    while True:
        top = random.randint(0, NATIVE_SIZE - CROP_SIZE)
        left = random.randint(0, NATIVE_SIZE - CROP_SIZE)
        region = np.s_[top : top + CROP_SIZE, left : left + CROP_SIZE]
        image_patch, mask_patch = image[region], mask[region]
        if random.random() > 0.5 or mask_patch.any():
            break
    if random.random() < 0.5:
        image_patch, mask_patch = image_patch[::-1, :], mask_patch[::-1, :]
    if random.random() < 0.5:
        image_patch, mask_patch = image_patch[:, ::-1], mask_patch[:, ::-1]
    if random.random() < 0.5:
        image_patch, mask_patch = image_patch.T, mask_patch.T
    return image_patch, mask_patch


class SourceDataset(Dataset):
    def __init__(self, dirs: tuple[Path, Path], ids: list[str], kind: str, norm: tuple[float, float]):
        self.image_dir, self.mask_dir = dirs
        self.ids, self.kind = ids, kind
        self.mean, self.std = norm

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        name = f"{self.ids[index]}.png"
        image = read_image(self.image_dir / name, "I" if self.kind == "crop" else "L", resize=self.kind == "dev")
        mask = read_mask(self.mask_dir / name)
        if self.kind == "dev":
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
                (CROP_SIZE, CROP_SIZE), Image.Resampling.NEAREST))
        image = (image - self.mean) / self.std
        if self.kind == "crop":
            image, mask = training_crop(image, mask)
        return (torch.from_numpy(np.ascontiguousarray(image[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(mask[None], dtype=np.float32)))


def contrast_delta(image: np.ndarray, truth: np.ndarray, norm: tuple[float, float]) -> np.ndarray:
    """Return the contrast-increasing edit before applying the scheduled sign."""
    delta = np.zeros_like(image)
    support, ring = 2, 6
    components, count = label(truth, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return delta
    guard = maximum_filter(truth, size=2 * support + 1, mode="constant")
    nearest = np.full(truth.shape, support + 1, dtype=np.int16)
    for component, bounds in enumerate(find_objects(components), start=1):
        box = tuple(slice(max(0, axis.start - ring), min(size, axis.stop + ring))
                    for axis, size in zip(bounds, truth.shape, strict=True))
        obj = components[box] == component
        distance = distance_transform_cdt(~obj, metric="chessboard")
        samples = (distance > support) & (distance <= ring) & ~guard[box]
        if np.count_nonzero(samples) < 16:
            continue
        local = image[box]
        background = np.median(local[samples])
        owner = nearest[box]
        edit = (distance < owner) & (obj | ~truth[box])
        taper = 1 - distance[edit].astype(np.float32) / (support + 1)
        delta[box][edit] = 0.20 * taper * (local[edit] - background)
        owner[edit] = distance[edit]
    mean, std = norm
    low, high = np.float32(-mean / std), np.float32((255 - mean) / std)
    bound = np.minimum(image - low, high - image).clip(0, 0.50)
    return np.clip(delta, -bound, bound)


def exposure_schedule(count: int, seed: int) -> tuple[Tensor, np.ndarray]:
    generator = torch.Generator(device="cpu").manual_seed(seed + 105000)
    first_epoch = torch.zeros(count, dtype=torch.bool)
    first_epoch[torch.randperm(count, generator=generator)[:count // 2]] = True
    signs = np.full(count, -1, dtype=np.int8)
    signs[torch.randperm(count, generator=generator)[:count // 2].numpy()] = 1
    return torch.stack((first_epoch, ~first_epoch)), signs


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def seed_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def adam(model: nn.Module, lr: float) -> torch.optim.Adam:
    return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)


def train_step(model: nn.Module, optimizer: torch.optim.Optimizer, images: Tensor, masks: Tensor) -> Tensor:
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 6:
        raise ValueError("Expected six SCTransNet probability heads")
    loss = sum(F.binary_cross_entropy(head, masks) for head in outputs)
    if not math.isfinite(float(loss.detach())):
        raise FloatingPointError("Non-finite loss")
    loss.backward()
    optimizer.step()
    return loss.detach()


@torch.inference_mode()
def development_iou(model: nn.Module, batches: DataLoader, device: torch.device) -> float:
    model.eval()
    intersection, union = 0, 0
    for images, masks in batches:
        predicted = model(images.to(device))[-1].cpu() > 0.5
        truth = masks.bool()
        intersection += (predicted & truth).sum().item()
        union += (predicted | truth).sum().item()
    return intersection / union if union else 0.0


def save_checkpoint(path: Path, model: nn.Module, metadata: dict) -> None:
    pending = path.with_suffix(".tmp")
    torch.save({"model": {key: value.detach().cpu() for key, value in model.state_dict().items()}, **metadata}, pending)
    pending.replace(path)


def baseline(args: argparse.Namespace, train: SourceDataset, dev: SourceDataset, device: torch.device) -> dict:
    train_loader = DataLoader(train, batch_size=4, shuffle=True, num_workers=6, worker_init_fn=seed_worker,
                              pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(args.seed))
    dev_loader = DataLoader(dev, batch_size=1, generator=torch.Generator().manual_seed(args.seed))
    model = build_model(args.sctransnet, initialize=True).to(device)
    optimizer = adam(model, 0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80, eta_min=1e-5)
    best_iou, best_epoch = -1.0, None
    history = []
    for epoch in range(80):
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        losses = [float(train_step(model, optimizer, x.to(device, non_blocking=device.type == "cuda"),
                                   y.to(device, non_blocking=device.type == "cuda"))) for x, y in train_loader]
        iou = development_iou(model, dev_loader, device)
        scheduler.step()
        row = {"seed": args.seed, "norm": {"mean": train.mean, "std": train.std},
               "epoch": epoch, "loss": sum(losses) / len(losses), "lr": lr, "dev_iou": iou,
               "updates": (epoch + 1) * len(losses)}
        if iou > best_iou:
            best_iou, best_epoch = iou, epoch
            save_checkpoint(args.output / "best.pt", model, row)
        if epoch == BASE_EPOCH[args.seed]:
            save_checkpoint(args.output / f"epoch-{epoch:03d}.pt", model, row)
        history.append(row)
        print(f"epoch={epoch} loss={row['loss']:.6f} dev_iou={iou:.6f}", flush=True)
    return {"best_epoch": best_epoch, "best_dev_iou": best_iou, "history": history}


def finetune(args: argparse.Namespace, train: SourceDataset, device: torch.device) -> dict:
    initial_sha = checkpoint_sha256(args.init)
    model = build_model(args.sctransnet).to(device)
    load_model_state(model, args.init)
    model.train()
    optimizer = adam(model, 5e-5)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    orders = [torch.randperm(len(train), generator=generator) for _ in range(2)]
    ordered_ids = [[train.ids[index] for index in order.tolist()] for order in orders]
    order_sha = hashlib.sha256(json.dumps(ordered_ids, separators=(",", ":")).encode()).hexdigest()
    selected, signs = exposure_schedule(len(train), args.seed)
    history = []
    for epoch, order in enumerate(orders):
        losses = []
        changed = 0
        for indices in order.split(2):
            images, masks = [], []
            for index in indices.tolist():
                image, mask = train[index]
                if args.arm == "contrast" and selected[epoch, index]:
                    pixels = image[0].numpy()
                    delta = contrast_delta(pixels, mask[0].numpy().astype(bool), (train.mean, train.std))
                    perturbed = pixels + signs[index] * delta
                    changed += int(np.any(pixels != perturbed))
                    image = torch.from_numpy(perturbed[None])
                images.append(image)
                masks.append(mask)
            losses.append(train_step(model, optimizer, torch.stack(images).to(device), torch.stack(masks).to(device)))
        row = {"epoch": epoch, "updates": len(losses), "loss": float(torch.stack(losses).mean()),
               "scheduled_augmented_images": int(selected[epoch].sum()) if args.arm == "contrast" else 0,
               "changed_images": changed}
        history.append(row)
        print(json.dumps(row), flush=True)
    metadata = {"seed": args.seed, "arm": args.arm, "initial_checkpoint_sha256": initial_sha,
                "train_order_sha256": order_sha, "completed_epochs": 2,
                "updates": sum(row["updates"] for row in history), "norm": {"mean": train.mean, "std": train.std}}
    terminal = args.output / "terminal.pt"
    save_checkpoint(terminal, model, metadata)
    return {**metadata, "terminal_sha256": checkpoint_sha256(terminal), "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("splits", help="Write the ordered paper train and development IDs")
    split.add_argument("--trainval", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    base = commands.add_parser("baseline", help="Train the 80-epoch SCTransNet baseline from scratch")
    fine = commands.add_parser("finetune", help="Run two clean or contrast-perturbed epochs")
    for command in (base, fine):
        command.add_argument("--trainval", type=Path, required=True)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--sctransnet", type=Path, required=True)
        command.add_argument("--seed", type=int, choices=tuple(BASE_EPOCH), required=True)
        command.add_argument("--device", default="cuda:0", help="PyTorch device (default: cuda:0)")
        command.add_argument("--output", type=Path, required=True)
    fine.add_argument("--init", type=Path, required=True, help="SCTransNet baseline checkpoint for this seed")
    fine.add_argument("--arm", choices=("plain", "contrast"), required=True)
    args = parser.parse_args()
    train_ids, dev_ids = training_ids(args.trainval)
    if args.command == "splits":
        args.output.mkdir(parents=True, exist_ok=False)
        for name, ids in (("train", train_ids), ("dev", dev_ids)):
            (args.output / f"{name}.txt").write_text(list_text(ids), encoding="utf-8", newline="\n")
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    dirs = dataset_dirs(args.data)
    norm = fit_normalization(dirs[0], train_ids)
    seed_training(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "baseline":
        train = SourceDataset(dirs, train_ids, "crop", norm)
        dev = SourceDataset(dirs, dev_ids, "dev", norm)
        result = baseline(args, train, dev, device)
    else:
        train = SourceDataset(dirs, train_ids, "native", norm)
        result = finetune(args, train, device)
    (args.output / "training.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
