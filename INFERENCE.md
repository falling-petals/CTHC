# Inference and evaluation

Install the Python dependencies from this repository. Get the SCTransNet implementation from its author repository at the same commit used for the paper. The loader verifies the SHA-256 digests of the model and configuration before importing either file. [SCTransNet author repository](https://github.com/xdFai/SCTransNet)

```sh
git clone -c core.autocrlf=false https://github.com/xdFai/SCTransNet.git SCTransNet
git -C SCTransNet checkout e0276283794e9a54db334c2105f6e70107312202
```

## Run the paper weights

Save the release checkpoint files in `weights/`. The two ordinary fine-tuning checkpoints are `plain_seed43.pt` and `plain_seed44.pt`. The two contrast fine-tuning checkpoints are `contrast_seed43.pt` and `contrast_seed44.pt`. `paper_calibration.json` pairs each checkpoint with its source normalization, calibration coefficients and selected thresholds. The script checks the file digest against that record before loading it.

```sh
python inference.py --sctransnet SCTransNet --checkpoint weights/contrast_seed43.pt --paper-arm contrast --seed 43 --images /path/to/images --output predictions --policy hsc
```

Each prediction is an 8-bit PNG with background 0 and foreground 255 at the input image's resolution. The image is converted to grayscale, normalized by the source mean and standard deviation, zero-padded on the bottom and right to a multiple of 32, and passed once through SCTransNet. The final sigmoid head is cropped to the input dimensions. HSC derives its offset from the odd-row, odd-column probabilities on this cropped grid and applies it to the full grid.

- `--working-point mean-dice` uses the source cutoff selected by mean per-image Dice and includes scores equal to the cutoff. Set `--policy fixed` to apply the fixed cutoff for the same weights.
- `--working-point default` uses a strict cutoff of 0.5 on the selected probability scale. `--policy global` applies the checkpoint's global logistic calibration. `--policy fixed` applies the raw prediction cutoff.
- `--working-point source-iou` uses the saved pooled-IoU boundary in canonical logit units and includes scores equal to that boundary.
- `--device cuda:0` selects CUDA. CPU is the default. Numerical backend differences can move scores near the cutoff across the decision boundary.

### Official IRSTD-1k ablation

Table 1 uses `--working-point default`. The commands below select the original SCTransNet with global calibration and the full CTHC method for seed 43. Run both for seed 44 as well, changing the checkpoint, seed and output path. `baseline_calibration.json` holds the original model's calibration. The original model also supports `--policy fixed` for the raw 0.5 row. Use the `plain` arm with `global` or `hsc` for the ordinary rows, and the `contrast` arm with `global` for contrast with global calibration.

```sh
python download_weights.py baseline_seed43.pt contrast_seed43.pt
python inference.py --sctransnet SCTransNet --checkpoint weights/baseline_seed43.pt --paper-arm original --seed 43 --images IRSTD-1k/IRSTD1k_Img --masks IRSTD-1k/IRSTD1k_Label --mask-threshold 128 --ids rosters/IRSTD1k201.txt --output official-original-global-43 --policy global --working-point default
python inference.py --sctransnet SCTransNet --checkpoint weights/contrast_seed43.pt --paper-arm contrast --seed 43 --images IRSTD-1k/IRSTD1k_Img --masks IRSTD-1k/IRSTD1k_Label --mask-threshold 128 --ids rosters/IRSTD1k201.txt --output official-cthc-43 --policy hsc --working-point default
```

## Compute per-image counts

Use `--ids` to select images by filename stem from a text roster, and `--masks` to provide same-stem native reference masks. The default mask rule treats nonzero grayscale values as foreground. Use `--mask-threshold 128` for the original IRSTD-1k annotation images.

```sh
python inference.py --sctransnet SCTransNet --checkpoint weights/contrast_seed43.pt --paper-arm contrast --seed 43 --images /path/to/images --masks /path/to/masks --ids rosters/IRDST-real192.txt --output evaluation --policy hsc --save-scores scores
```

This also writes `counts.csv` and `summary.json`. The counts include true-positive, false-positive and false-negative pixels, matched and reference objects, false-alarm pixels, and empty-frame alarms. Predictions and references use eight-connected components. Eligible centroid distances are strictly below three pixels on the evaluation grid. One-to-one matching maximizes the number of pairs and then minimizes their total distance. False-alarm area counts the pixels of unmatched predictions. The summary gives pooled IoU and Pd as fractions and Fa in parts per million. Compute each seed's pooled rates before taking their arithmetic mean. See the cohort rosters and results files for the exact membership and archived paper counts.

The optional score directory contains unpadded, unquantized float32 NumPy arrays. Reuse these maps to change a decision rule without a second forward pass.

```sh
python inference.py --scores scores --paper-arm contrast --seed 43 --masks /path/to/masks --ids rosters/IRDST-real192.txt --output fixed-masks --policy fixed
```

When using `--scores`, match the score maps to their checkpoint and dataset before choosing a calibration record.

For a release check, one IRDST-real frame was run on CPU with all four released fine-tuning checkpoints. Seven of the eight checkpoint and rule combinations reproduced the archived per-image counts exactly. The ordinary seed 44 HSC run counted 140 false-alarm pixels, compared with 141 on the CUDA run used in the paper. The three archived MassMIND probability maps used for the case figure reproduced all counts with both rules. These checks cover individual frames. The archived counts are the inputs for reproducing the reported cohort results.

## Run locally trained weights

The loader accepts a PyTorch tensor state dict or a checkpoint containing it under `model` or `state_dict`. The checkpoint must load through PyTorch's `weights_only=True` reader. Use the matching calibration JSON with `--calibration`, or specify an explicit inclusive fixed cutoff with `--policy fixed --threshold 0.5`.

```sh
python inference.py --sctransnet SCTransNet --checkpoint run/terminal.pt --images /path/to/images --output predictions --policy fixed --threshold 0.5
```

Use `train.py` and [TRAINING.md](TRAINING.md) for training. Fit a separate calibration record on clean training predictions for each local checkpoint before using HSC. In the example below, `splits/train.txt` is the training list from `train.py splits` and `images` and `masks` are the original IRSTD-1k images and labels.

```sh
python inference.py --sctransnet SCTransNet --checkpoint run/terminal.pt --images images --ids splits/train.txt --output train-masks --policy fixed --threshold 0.5 --save-scores train-scores
python fit_calibration.py --checkpoint run/terminal.pt --scores train-scores --masks masks --ids splits/train.txt --mask-threshold 128 --output run/calibration.json
python inference.py --sctransnet SCTransNet --checkpoint run/terminal.pt --calibration run/calibration.json --images /path/to/images --output predictions --policy hsc
```

The record stores `checkpoint_sha256`, `norm.mean`, `norm.std`, `raw_cutoff`, `hsc_cutoff`, and `model` with `w`, `b`, `c`, `q_mean`, and `q_sd`. `raw_cutoff` and `hsc_cutoff` are on the raw probability scale. `hsc_cutoff` represents the cutoff at zero image offset. The optional global calibration and pooled-IoU boundaries use the schema illustrated in `paper_calibration.json`.
