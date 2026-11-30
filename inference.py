"""Predict native-grid CTHC masks or score existing native probability maps."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
import torch

from backbone import MEAN, STD, build_model, checkpoint_sha256, load_model_state


PAPER_CALIBRATION = Path(__file__).resolve().parent / "paper_calibration.json"
BASELINE_CALIBRATION = PAPER_CALIBRATION.with_name("baseline_calibration.json")
WEIGHT_MANIFEST = PAPER_CALIBRATION.with_name("weights.sha256")
IMAGE_EXTENSIONS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".pgm"}
COUNT_FIELDS = ("tp", "fp", "fn", "num_targets", "matched_targets", "false_alarm_pixels",
                "total_pixels", "num_images", "missed_targets", "empty_frames", "empty_alert_frames")


def sampled_anchor(sampled: np.ndarray) -> float:
    """Top-tail logit for a probability field already sampled at odd/odd."""
    flat = np.ascontiguousarray(sampled).ravel()
    if not flat.size:
        raise ValueError("HSC needs at least one odd-row, odd-column probability")
    k = (flat.size + 4095) // 4096
    mean = np.partition(flat, flat.size - k)[-k:].mean(dtype=np.float64)
    if 0 < mean < 1:
        return float(np.log(mean) - np.log1p(-mean))
    return -128.0 if mean == 0 else 128.0


def safe_logit(probability: np.ndarray) -> np.ndarray:
    values = probability.astype(np.float64)
    interior = (values > 0) & (values < 1)
    result = np.empty_like(values)
    result[interior] = np.log(values[interior]) - np.log1p(-values[interior])
    result[values == 0] = -128.0
    result[values == 1] = 128.0
    return result


def apply_rule(probability: np.ndarray, record: dict, policy: str, working_point: str,
               threshold: float | None = None) -> np.ndarray:
    """Apply the paper's comparison rule to an unpadded float32 score map."""
    if (probability.ndim != 2 or not probability.size or probability.dtype != np.float32
            or not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1):
        raise ValueError("Expected a nonempty 2-D float32 probability map in [0, 1]")
    model_key = {"hsc": "model", "global": "global"}.get(policy)
    model = record[model_key] if model_key is not None else None
    q = sampled_anchor(probability[1::2, 1::2]) if policy == "hsc" else 0.0
    if working_point == "mean-dice":
        base = threshold if threshold is not None else record["hsc_cutoff" if policy == "hsc" else "raw_cutoff"]
        boundary = base
        if policy == "hsc" and 0 < base < 1:
            offset = model["c"] / model["w"] * (q - model["q_mean"]) / model["q_sd"]
            if offset != 0:
                boundary = expit(np.log(base) - np.log1p(-base) - offset)
        return probability.astype(np.float64) >= boundary

    if policy == "fixed" and working_point == "default":
        return probability > 0.5

    canonical = safe_logit(probability)
    if policy == "hsc":
        canonical += model["c"] * ((q - model["q_mean"]) / model["q_sd"]) / model["w"]
    if working_point == "default":
        return canonical > -model["b"] / model["w"]
    boundary = model["fitted_boundary"] if model is not None else record["raw_fitted_boundary"]
    return canonical >= boundary


@torch.inference_mode()
def predict(model: torch.nn.Module, gray: np.ndarray, norm: dict, device: torch.device) -> np.ndarray:
    """Apply source normalization, bottom/right zero padding, and the final head."""
    height, width = gray.shape
    normalized = (gray.astype(np.float32, copy=False) - norm["mean"]) / norm["std"]
    padded = np.pad(normalized, ((0, (-height) % 32), (0, (-width) % 32)))
    inputs = torch.from_numpy(padded[None, None]).to(device)
    outputs = model(inputs)
    if not isinstance(outputs, tuple) or len(outputs) != 6 or outputs[-1].shape != inputs.shape:
        raise RuntimeError("Expected six SCTransNet heads at the padded input shape")
    return outputs[-1][0, 0, :height, :width].cpu().numpy().copy()


def components(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if not count:
        return np.empty((0, 2)), np.empty(0, dtype=np.int64)
    indices = np.arange(1, count + 1)
    centers = np.asarray(ndimage.center_of_mass(mask, labels, indices))
    areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    return centers, areas


def image_counts(prediction: np.ndarray, truth: np.ndarray) -> dict[str, int]:
    """Count pixels and 8-connected matches at strict centroid distance <3."""
    if prediction.shape != truth.shape:
        raise ValueError("Prediction and label dimensions differ")
    target_centers, _ = components(truth)
    pred_centers, pred_areas = components(prediction)
    matched = np.empty(0, dtype=np.int64)
    targets = len(target_centers)
    n_predictions = len(pred_centers)
    if targets and n_predictions:
        distances = np.linalg.norm(target_centers[:, None, :] - pred_centers[None, :, :], axis=2)
        eligible = distances < 3.0
        unmatched_cost = float(targets + 1)
        costs = np.full((targets, n_predictions + targets), unmatched_cost)
        costs[:, :n_predictions] = np.where(eligible, distances / 3.0, 2.0 * unmatched_cost)
        _, columns = linear_sum_assignment(costs)
        matched = columns[columns < n_predictions]
    tp = int(np.count_nonzero(prediction & truth))
    return dict(tp=tp, fp=int(np.count_nonzero(prediction)) - tp,
                fn=int(np.count_nonzero(truth)) - tp, num_targets=targets, matched_targets=len(matched),
                false_alarm_pixels=int(pred_areas.sum() - pred_areas[matched].sum()),
                total_pixels=prediction.size, num_images=1, missed_targets=targets - len(matched),
                empty_frames=int(targets == 0), empty_alert_frames=int(targets == 0 and n_predictions > 0))


def path_index(directory: Path, extensions: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"Expected a directory at {directory}")
    index = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in index:
                raise ValueError(f"Multiple files for image ID {path.stem} under {directory}")
            index[path.stem] = path
    return index


def validate_calibration(record: dict, policy: str, working_point: str, threshold: float | None) -> None:
    if policy == "global" and working_point == "mean-dice":
        raise ValueError("Mean-Dice evaluation defines the fixed and HSC rules")
    if threshold is not None:
        if working_point != "mean-dice" or policy != "fixed" or not 0 <= threshold <= 1:
            raise ValueError("--threshold requires --policy fixed --working-point mean-dice and [0, 1]")
    if working_point == "mean-dice" and threshold is None:
        key = "hsc_cutoff" if policy == "hsc" else "raw_cutoff"
        if key not in record:
            raise ValueError("This record has no mean-Dice cutoff. Choose --working-point default or provide a fitted record.")
        if not 0 <= record[key] <= 1:
            raise ValueError(f"Calibration cutoff {key} must lie in [0, 1]")
    norm = record.get("norm", {"mean": MEAN, "std": STD})
    if not math.isfinite(norm["mean"]) or not math.isfinite(norm["std"]) or norm["std"] <= 0:
        raise ValueError("Normalization needs a finite mean and a finite positive standard deviation")
    if policy in {"hsc", "global"}:
        model = record["model" if policy == "hsc" else "global"]
        keys = ["w", "b", "c", "q_mean", "q_sd"]
        if working_point == "source-iou":
            keys.append("fitted_boundary")
        if not all(math.isfinite(model[key]) for key in keys) or model["w"] <= 0 or model["q_sd"] <= 0:
            raise ValueError("Invalid calibration coefficients or moments")
    if working_point == "source-iou" and policy == "fixed" and not math.isfinite(record["raw_fitted_boundary"]):
        raise ValueError("Invalid fixed IoU cutoff")


def run(args: argparse.Namespace) -> None:
    if args.paper_arm is not None or args.seed is not None:
        if args.paper_arm is None or args.seed is None or args.calibration is not None:
            raise ValueError("Choose both --paper-arm and --seed, or provide --calibration")
        path = BASELINE_CALIBRATION if args.paper_arm == "original" else PAPER_CALIBRATION
        records = json.loads(path.read_text(encoding="utf-8"))
        record = records[args.paper_arm][str(args.seed)]
    else:
        record = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else {}
    if args.policy == "fixed" and args.working_point == "mean-dice" and not record and args.threshold is None:
        raise ValueError("Provide --threshold, --calibration, or the paper arm and seed")
    validate_calibration(record, args.policy, args.working_point, args.threshold)
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    norm = record.get("norm", {"mean": MEAN, "std": STD})
    model = None
    if args.images is not None:
        if args.sctransnet is None or args.checkpoint is None:
            raise ValueError("--images requires --sctransnet and --checkpoint")
        expected_digests = {record.get("checkpoint_sha256"), record.get("release_sha256")} - {None}
        if args.paper_arm == "original" and WEIGHT_MANIFEST.is_file():
            for line in WEIGHT_MANIFEST.read_text(encoding="utf-8").splitlines():
                if line:
                    digest, name = line.split()
                    if name == f"baseline_seed{args.seed}.pt":
                        expected_digests.add(digest)
        if expected_digests and checkpoint_sha256(args.checkpoint) not in expected_digests:
            raise ValueError("Checkpoint SHA-256 differs from the selected calibration record")
        if device.type == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
        model = build_model(args.sctransnet)
        load_model_state(model, args.checkpoint)
        model = model.to(device).eval()
        images = path_index(args.images, IMAGE_EXTENSIONS)
    else:
        if any(value is not None for value in (args.save_scores, args.checkpoint, args.sctransnet)):
            raise ValueError("Use --save-scores, --checkpoint and --sctransnet with --images")
        images = path_index(args.scores, {".npy"})
    ids = args.ids.read_text(encoding="utf-8-sig").split() if args.ids else sorted(images)
    masks = path_index(args.masks, IMAGE_EXTENSIONS) if args.masks is not None else None
    if not ids or len(set(ids)) != len(ids) or any(key not in images for key in ids):
        raise ValueError("Each requested image ID must be unique and have an input file")
    if masks is not None and any(key not in masks for key in ids):
        raise ValueError("Each selected image ID must have a mask")
    if any(path is not None and path.resolve() == args.output.resolve() for path in (args.images, args.masks)):
        raise ValueError("Write predicted masks to a directory separate from the input images and labels")

    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_scores is not None:
        args.save_scores.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in ids:
        if model is None:
            field = np.load(images[key], allow_pickle=False)
        else:
            with Image.open(images[key]) as image:
                gray = np.asarray(image.convert("L"), dtype=np.float32)
            field = predict(model, gray, norm, device)
        prediction = apply_rule(field, record, args.policy, args.working_point, args.threshold)
        if masks is not None:
            with Image.open(masks[key]) as image:
                truth = np.asarray(image.convert("L")) >= args.mask_threshold
            rows.append(dict(image_id=key, **image_counts(prediction, truth)))
        Image.fromarray(prediction.astype(np.uint8) * 255).save(args.output / f"{key}.png")
        if args.save_scores is not None:
            np.save(args.save_scores / f"{key}.npy", field, allow_pickle=False)
    if rows:
        with (args.output / "counts.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("image_id", *COUNT_FIELDS))
            writer.writeheader()
            writer.writerows(rows)
        totals = {key: sum(row[key] for row in rows) for key in COUNT_FIELDS}
        union = totals["tp"] + totals["fp"] + totals["fn"]
        summary = {
            **totals,
            "iou": totals["tp"] / union if union else 1.0,
            "pd": totals["matched_targets"] / totals["num_targets"] if totals["num_targets"] else None,
            "fa_ppm": 1e6 * totals["false_alarm_pixels"] / totals["total_pixels"],
            "empty_frame_alarm_rate": (totals["empty_alert_frames"] / totals["empty_frames"]
                                       if totals["empty_frames"] else None),
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", type=Path, help="directory of native grayscale images")
    inputs.add_argument("--scores", type=Path, help="directory of existing native float32 .npy maps")
    parser.add_argument("--sctransnet", type=Path, help="pinned SCTransNet checkout")
    parser.add_argument("--checkpoint", type=Path, help="path to trained weights")
    parser.add_argument("--paper-arm", choices=("original", "plain", "contrast"))
    parser.add_argument("--seed", choices=(43, 44), type=int)
    parser.add_argument("--calibration", type=Path, help="calibration JSON for a local checkpoint")
    parser.add_argument("--policy", choices=("fixed", "hsc", "global"), default="hsc")
    parser.add_argument("--working-point", choices=("mean-dice", "default", "source-iou"), default="mean-dice")
    parser.add_argument("--threshold", type=float, help="explicit inclusive raw cutoff for fixed-rule prediction")
    parser.add_argument("--device", default="cpu", help="PyTorch device such as cpu or cuda:0")
    parser.add_argument("--threads", type=int, default=2, help="CPU thread count (default 2)")
    parser.add_argument("--ids", type=Path, help="optional text file of ordered filename stems")
    parser.add_argument("--masks", type=Path, help="optional directory of labels with the same filename stems")
    parser.add_argument("--mask-threshold", type=int, choices=range(1, 256), metavar="1..255", default=1)
    parser.add_argument("--save-scores", type=Path, help="write unpadded float32 maps to this directory")
    parser.add_argument("--output", required=True, type=Path, help="directory for binary masks and optional counts")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
