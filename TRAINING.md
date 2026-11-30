# Train CTHC on IRSTD-1k

`train.py` implements the project’s two SCTransNet reproductions and the paired ordinary (`plain`) and contrast-perturbed (`contrast`) continuation. The commands regenerate models from the public source data. The trained weights associated with the paper are the right inputs for replaying its reported inference. Fresh weights depend on the software and accelerator, and their calibration must be fitted again.

## Source data and backbone

Follow the environment setup in [README.md](README.md). Clone the backbone from the SCTransNet authors and check out `e0276283794e9a54db334c2105f6e70107312202`. The upstream tree at that revision has no license file, and GitHub reports no repository license. The training script loads the required files from the separate checkout. [Pinned SCTransNet revision](https://github.com/xdFai/SCTransNet/tree/e0276283794e9a54db334c2105f6e70107312202)

Download and extract IRSTD-1k from the ISNet authors' data link. Point `--data` at the directory containing `IRSTD1k_Img/` and `IRSTD1k_Label/`, or `images/` and `masks/` with the same PNG basenames. Point `--trainval` at the authors' `trainval.txt`, which lists the 800 training-pool image IDs in order. The official `test.txt` identifies 201 separate images. [ISNet data instructions](https://github.com/RuiZhang97/ISNet) · [Pinned 800-image list](https://github.com/RuiZhang97/ISNet/blob/c5a7548a9abca04208fdf7bd5a5ee97e33cc056d/IRSTD-1k/trainval.txt) · [Official test list](https://github.com/RuiZhang97/ISNet/blob/c5a7548a9abca04208fdf7bd5a5ee97e33cc056d/IRSTD-1k/test.txt)

```bash
git clone -c core.autocrlf=false https://github.com/xdFai/SCTransNet.git SCTransNet
git -C SCTransNet checkout e0276283794e9a54db334c2105f6e70107312202

python train.py splits --trainval trainval.txt --output splits
```

The script shuffles a copy of the 800 IDs with Python `random.Random(42)` and assigns the first 160 shuffled IDs to development. The generated `splits/train.txt` and `splits/dev.txt` preserve the authors' order within each subset. All training commands use these same assignments and verify the ordered lists by SHA-256. The PNG masks are thresholded at original uint8 intensity `>= 128` before any geometry changes. The exact training-only grayscale normalization is mean `87.41673278808594` and standard deviation `39.154205322265625`, each the average of the corresponding per-image statistic over the 640 training images. `train.py` checks these statistics before use.

## Obtain the starting baselines

Download `baseline_seed43.pt` and `baseline_seed44.pt` from the release linked in the [README](README.md) and save them under `weights/`. These contain the model tensors from the development-selected checkpoints used to initialize both arms. Pass the matching file to `--init` in the continuation commands below to start directly from those weights.

### Train the baselines from scratch

Run each seed separately, using a fresh directory per run. Commands below use a CUDA device and assume the extracted data directory is `IRSTD-1k/`.

```bash
python train.py baseline --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet --seed 43 --output runs/baseline43
python train.py baseline --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet --seed 44 --output runs/baseline44
```

Each baseline runs 80 epochs and 12,800 updates with batches of four and six loader workers. Training reads PIL integer grayscale, normalizes, and samples 256×256 crops. A background-only crop is retried with probability one half. The three independent augmentations are vertical flip, horizontal flip and transposition, each with probability one half. Development uses PIL grayscale, bilinear resize to 256×256, and nearest-neighbor mask resize. Adam starts at `0.001` with cosine annealing to `1e-5` over 80 epochs. `best.pt` is the earliest checkpoint with the highest pooled development IoU, measured using the sixth probability head and `p > 0.5`. The script also writes the historical epoch for the seed and logs the development scores.

| Seed | Historical epoch, zero-based | Historical starting checkpoint SHA-256 |
| --- | ---: | --- |
| 43 | 59 | `c1f42dfaee6d0a8f9af3fa3a109dcc8dc34d62a498cf134eb0811398dbf98bf3` |
| 44 | 67 | `4284635e58c827b665dad931a81d8f3e496dff4d22bad807ee7c9440438c2bde` |

The paper initializes both continuations for each seed from the **same development-selected checkpoint** in this table. To rerun the selection rule on fresh weights, use that run's `best.pt` in both arms. The historical epoch can be inspected separately via `epoch-059.pt` or `epoch-067.pt`. The checkpoint hashes above identify the original full training archives. The released model-only files and your new `best.pt` files have their own hashes. The authors' mixed-dataset SCTransNet weights were outside this training protocol.

## Run the two continuation arms

```bash
python train.py finetune --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet --seed 43 --init weights/baseline_seed43.pt --arm plain --output runs/plain43
python train.py finetune --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet --seed 43 --init weights/baseline_seed43.pt --arm contrast --output runs/contrast43
python train.py finetune --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet --seed 44 --init weights/baseline_seed44.pt --arm plain --output runs/plain44
python train.py finetune --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet --seed 44 --init weights/baseline_seed44.pt --arm contrast --output runs/contrast44
```

Both arms train all parameters and update batch-normalization statistics on native 512×512 grayscale images. Each arm uses two epochs, batch size two, 640 total Adam steps, and a constant learning rate of `5e-5`. Across baseline and fine-tuning, Adam uses `betas=(0.9, 0.999)`, `eps=1e-8`, and zero weight decay. Each of the six probability heads contributes one mean BCE with coefficient 1.0 and no positive-class reweighting. Training uses FP32 tensors with cuDNN TF32 allowed and CUDA matmul TF32 disabled. The historical baseline and continuation ran with CUDA 12.8, PyTorch `2.11.0+cu128`, Python `3.10.22`, NumPy `2.2.6`, SciPy `1.15.3` and Pillow `12.3.0`.

Batch order uses two `torch.randperm` draws from a dedicated CPU generator seeded with the training seed. A separate generator seeded with `seed + 105000` selects half the images for perturbation in the first epoch and the other half in the second. A second draw from that generator assigns half the images a positive sign and half a negative sign. This gives one clean and one scheduled perturbed view per image. The plain arm uses both clean views. The contrast arm uses the median background at Chebyshev distances 3–6 from each 8-connected object, excluding pixels within 2 pixels of any object, and requires at least 16 background pixels. The 20% contrast edit tapers across the 2-pixel halo and is capped at 0.50 normalized units and the nearer intensity limit. Masks stay fixed.

Each continuation saves its terminal `terminal.pt` and a `training.json` receipt with its initial checkpoint and batch-order hashes, update count, and training history. Use `terminal.pt` with the inference entry point. To obtain HSC for a newly trained arm, export its clean native probability maps for `splits/train.txt` with `inference.py --policy fixed --threshold 0.5 --save-scores`, then fit its calibrator and select its cutoffs with `fit_calibration.py` on those source maps and their labels. For raw IRSTD-1k masks, use a mask threshold of 128. [Inference and calibration instructions](README.md)
