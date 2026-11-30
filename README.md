# Contrast-Tuned High-score Calibration (CTHC)

Code for *Contrast-tuned high-score calibration for single-frame infrared small-target segmentation*, by Zhuangzhuang He and Jiahao Li. CTHC fine-tunes SCTransNet with local contrast perturbations, then uses the upper tail of each image's foreground scores to set a threshold.

## Recompute the main tables

Run this from the repository root with Python. It uses the released per-image counts and requires no model or dataset downloads.

~~~bash
python summarize.py
~~~

| Paper comparison | Control IoU (%) | CTHC IoU (%) | Difference (pp) |
| --- | ---: | ---: | ---: |
| IRSTD-1k official, 201 images, calibrated 0.5 | 62.991 | 65.011 | +2.020 |
| IRDST-real, 192 images, source mean-Dice cutoffs | 17.657 | 21.267 | +3.610 |
| NUDT, 595 images, source mean-Dice cutoffs | 27.689 | 26.380 | −1.309 |
| MassMIND, 320 images, source mean-Dice cutoffs | 1.283 | 1.468 | +0.185 |

The first row compares the reproduced baseline with global Platt calibration against full CTHC. The other rows compare ordinary fine-tuning with a fixed threshold against full CTHC. Each IoU pools pixels within a seed before averaging the two seeds. The CSVs in [results](results) reproduce the point estimates in Tables 1–3, including detections and false-alarm pixels. Table 3 compares three rules on the **ordinary** weights on a separate, official 664-image NUDT roster.

## Run a trained model

Use Python 3.10 or later. Install PyTorch for your CPU or CUDA device, then install the remaining dependencies. The experiments used Python 3.10.22, PyTorch 2.11.0 with CUDA 12.8, NumPy 2.2.6, SciPy 1.15.3 and Pillow 12.3.0. The loader checks the model source files against the recorded SCTransNet revision. [PyTorch installation](https://pytorch.org/get-started/locally/) · [SCTransNet](https://github.com/xdFai/SCTransNet)

~~~bash
python -m pip install torch
python -m pip install -r requirements.txt
git clone -c core.autocrlf=false https://github.com/xdFai/SCTransNet.git SCTransNet
git -C SCTransNet checkout e0276283794e9a54db334c2105f6e70107312202
python download_weights.py contrast_seed43.pt
python inference.py --sctransnet SCTransNet --checkpoint weights/contrast_seed43.pt --paper-arm contrast --seed 43 --images images --output predictions --policy hsc
~~~

The last command reads local images and writes native-resolution binary PNGs. To compute metrics, pass the corresponding ground-truth directory and the paper roster. Use a separate output directory for each dataset, arm and seed.

~~~bash
python inference.py --sctransnet SCTransNet --checkpoint weights/contrast_seed43.pt --paper-arm contrast --seed 43 --images IRSTD1k_Img --masks IRSTD1k_Label --mask-threshold 128 --ids rosters/IRSTD1k201.txt --working-point default --policy hsc --output runs/official43
~~~

Repeat with seed 44 and its matching file for the two-seed result. The external mean-Dice evaluations use the default CLI working point, `mean-dice`. The [inference guide](INFERENCE.md) covers ordinary weights, fixed and global thresholds, reusing saved scores and the output files. [Trained checkpoints](https://github.com/falling-petals/CTHC/releases/tag/v1.0.0)

## Train and fit a new calibration

The [training guide](TRAINING.md) gives the official dataset and trainval list, both baseline training commands and the matched ordinary and contrast arms. With the original initialization downloaded, a two-epoch run is:

~~~bash
python download_weights.py baseline_seed43.pt
python train.py finetune --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet --seed 43 --init weights/baseline_seed43.pt --arm contrast --output runs/contrast43
~~~

To calibrate a newly trained checkpoint, save its clean source training probabilities, then fit the rules against the corresponding training masks. These commands use the original IRSTD-1k folder names. Pass the resulting JSON and matching weights together at inference.

~~~bash
python train.py splits --trainval trainval.txt --output splits
python inference.py --sctransnet SCTransNet --checkpoint runs/contrast43/terminal.pt --images IRSTD-1k/IRSTD1k_Img --ids splits/train.txt --policy fixed --threshold 0.5 --save-scores runs/train_scores --output runs/train_predictions
python fit_calibration.py --scores runs/train_scores --masks IRSTD-1k/IRSTD1k_Label --ids splits/train.txt --checkpoint runs/contrast43/terminal.pt --output runs/contrast43/calibration.json
python inference.py --sctransnet SCTransNet --checkpoint runs/contrast43/terminal.pt --calibration runs/contrast43/calibration.json --images images --policy hsc --output predictions_retrained
~~~

## Dataset rosters

Obtain the images from the providers and keep the filename stems, including leading zeros. Image and mask directories passed to inference each contain one file per ID. The [rosters](rosters) specify the images in the paper comparisons.

| Roster | Images and annotation preparation |
| --- | --- |
| IRSTD1k201 | Official IRSTD-1k test images. For the original grayscale label PNGs use `--mask-threshold 128`. [ISNet](https://github.com/RuiZhang97/ISNet) |
| IRDST-real192 | Real test images and masks from IRDST. Decode grayscale labels as nonzero foreground and include the 192 listed frames. [IRDST authors](https://github.com/sun11999/RDIAN) |
| NUDT595 / NUDT664 | The 595 IDs come from the authors' training list. The 664 IDs form the official test list of the same release. Use the NUDT-SIRST binary masks with nonzero foreground. [NUDT-SIRST](https://github.com/YeRen123455/Infrared-Small-Target-Detection) |
| MassMIND320 | Original 640×512 images and class **3** from the semantic masks. The roster contains 160 positive and 160 empty frames. [MassMIND authors](https://github.com/uml-marine-robotics/MassMIND) |

To prepare MassMIND from the official archives:

~~~bash
python prepare_massmind.py --images-zip Images.zip --masks-zip Segmentation_Masks.zip --output MassMIND320
~~~
