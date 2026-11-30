"""Fit a global and an image-specific decision rule on labeled source images."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit

from backbone import MEAN, STD, checkpoint_sha256
from inference import IMAGE_EXTENSIONS, path_index, sampled_anchor

EDGES = np.linspace(-16., 16., 1025)
CENTERS = (EDGES[1:] + EDGES[:-1]) / 2
NORM = {"mean": MEAN, "std": STD}


def load_source(ids, score_dir, mask_dir, mask_threshold):
    score_paths = path_index(score_dir, {".npy"})
    mask_paths = path_index(mask_dir, IMAGE_EXTENSIONS)
    counts, targets, anchors, cases = [], [], [], []
    for i, key in enumerate(ids):
        if key not in score_paths or key not in mask_paths:
            raise ValueError(f"Expected one probability map and one mask for source ID {key}")
        field = np.load(score_paths[key], allow_pickle=False)
        with Image.open(mask_paths[key]) as image:
            truth = np.asarray(image.convert("L")) >= mask_threshold
        if field.dtype != np.float32 or field.ndim != 2 or field.shape != truth.shape or min(field.shape) < 2:
            raise ValueError(f"Expected a native float32 map and aligned binary mask for {key}")
        if not np.isfinite(field).all() or field.min() < 0 or field.max() > 1:
            raise ValueError(f"Invalid probability in {key}")
        sampled = field[1::2, 1::2]
        p = sampled.astype(np.float64)
        y = truth[1::2, 1::2]
        anchors.append(sampled_anchor(sampled))
        with np.errstate(divide="ignore"):
            logits = np.clip(np.log(p) - np.log1p(-p), EDGES[0], EDGES[-1])
        counts.append(np.histogram(logits, EDGES)[0])
        targets.append(np.histogram(logits[y], EDGES)[0])
        if y.any():
            cases.append((i, np.sort(p, axis=None), np.sort(p[y])))
    if not cases:
        raise ValueError("No foreground pixels survive odd-row/odd-column source sampling")
    return np.array(counts,dtype=float), np.array(targets,dtype=float), np.array(anchors), cases


def fit(counts, positives, q, conditional):
    mean, sd = float(q.mean()), float(q.std())
    sd = sd if sd >= 1e-12 else 1.
    z = (q - mean) / sd
    total = counts.sum()

    def objective(theta):
        b,w = theta[:2]
        c = theta[2] if conditional else 0.
        eta = b + w * CENTERS + c * z[:, None]
        residual = (counts * expit(eta) - positives) / total
        loss = (counts * np.logaddexp(0, eta) - positives * eta).sum() / total
        gradient = [residual.sum(), (residual * CENTERS).sum()]
        if conditional:
            gradient.append((residual * z[:, None]).sum())
        return loss + 0.5e-10 * np.dot(theta, theta), np.asarray(gradient) + 1e-10 * theta

    bounds = [(None, None), (1e-6, 100.)] + ([(None,None)] if conditional else [])
    result = minimize(objective, [0.,1.,0.] if conditional else [0.,1.], jac=True, method="L-BFGS-B",
                      bounds=bounds, options=dict(maxiter=2000, ftol=1e-13, gtol=1e-8, maxls=50))
    gradient = result.jac.copy()
    w = result.x[1]
    if (w <= 1e-6 and gradient[1] > 0) or (w >= 100. and gradient[1] < 0):
        gradient[1] = 0.
    if not result.success or not np.isfinite(result.x).all() or max(abs(gradient)) >= 1e-5:
        raise ValueError(f"Source logistic fit did not converge: {result.message}")
    return dict(b=float(result.x[0]), w=float(w), c=float(result.x[2]) if conditional else 0.,
                q_mean=mean, q_sd=sd)


def select(cases, offsets):
    for denominator in (100, 1000, 10000):
        grid = np.arange(denominator+1, dtype=float) / denominator
        scores = []
        for index, field, positive in cases:
            threshold = grid
            if offsets[index] != 0:
                threshold = grid.copy()
                p = grid[1:-1]
                threshold[1:-1] = expit(np.log(p) - np.log1p(-p) - offsets[index])
            predicted = field.size - np.searchsorted(field, threshold, side="right")
            matched = positive.size - np.searchsorted(positive, threshold, side="right")
            scores.append(2 * matched / (positive.size + predicted))
        mean_dice = np.mean(scores, axis=0)
        peaks = np.flatnonzero(mean_dice == mean_dice.max())
        if peaks[-1] - peaks[0] + 1 == len(peaks):
            return float(np.median(grid[peaks]))
    return float(grid[peaks[np.argmin(np.abs(peaks - np.median(peaks)))]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("scores", "masks", "ids", "checkpoint", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--mask-threshold", type=int, choices=range(1, 256), metavar="1..255", default=128,
                        help="minimum positive label intensity (128 for original IRSTD-1k PNGs, 1 for 0/1 masks)")
    args = parser.parse_args()
    ids = args.ids.read_text(encoding="utf-8-sig").split()
    if not ids or len(ids) != len(set(ids)):
        parser.error("Source ID file must contain unique image basenames")
    counts, positives, q, cases = load_source(ids, args.scores, args.masks, args.mask_threshold)
    model = fit(counts, positives, q, True)
    offset = model["c"] / model["w"] * (q - model["q_mean"]) / model["q_sd"]
    rule = dict(checkpoint_sha256=checkpoint_sha256(args.checkpoint), norm=NORM, model=model,
                raw_cutoff=select(cases,np.zeros(len(q))), hsc_cutoff=select(cases,offset),
                source_images=len(ids), nonempty_sampled_source_masks=len(cases))
    rule["global"] = fit(counts, positives, q, False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rule, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Wrote {args.output} from {len(ids)} source images")


if __name__ == "__main__":
    main()
