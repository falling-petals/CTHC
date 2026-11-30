# Contrast-Tuned High-score Calibration (CTHC)

CTHC segments small targets in single infrared images. During fine-tuning, it varies the contrast around labeled targets. At test time, it uses the highest foreground scores in each image to choose that image's segmentation threshold.

## Run a checkpoint

From the repository root, install PyTorch for your device and the packages in `requirements.txt`. Use Python 3.10 or later. The checkpoint expects the SCTransNet revision below. [PyTorch install instructions](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
git clone -c core.autocrlf=false https://github.com/xdFai/SCTransNet.git SCTransNet
git -C SCTransNet checkout e0276283794e9a54db334c2105f6e70107312202
```

Put your infrared images in `images/` and run the following command.

```bash
python download_weights.py contrast_seed43.pt
python inference.py --sctransnet SCTransNet --checkpoint weights/contrast_seed43.pt \
  --paper-arm contrast --seed 43 --policy hsc --images images --output predictions
```

Each input gets a binary mask of the same size in `predictions/`. Inference runs on CPU by default. Add `--device cuda:0` to use a GPU. [All six checkpoints](https://github.com/falling-petals/CTHC/releases/tag/v1.0.0)

## Test on IRSTD-1k

For the 201-image test set in Table 1, use the original grayscale masks and the paper's `default` working point.

```bash
python inference.py --sctransnet SCTransNet --checkpoint weights/contrast_seed43.pt \
  --paper-arm contrast --seed 43 --policy hsc --working-point default \
  --images IRSTD-1k/IRSTD1k_Img --masks IRSTD-1k/IRSTD1k_Label --mask-threshold 128 \
  --ids rosters/IRSTD1k201.txt --output runs/official43
```

The output includes `counts.csv` for individual images and `summary.json` for the full set. Table 1 averages seeds 43 and 44. For the external datasets in Table 2, use `mean-dice` and the corresponding [image list](rosters). [Inference guide](INFERENCE.md)

## Fine-tune SCTransNet

This example starts from the seed 43 baseline and runs two epochs of contrast fine-tuning. Use the official IRSTD-1k `trainval.txt`.

```bash
python download_weights.py baseline_seed43.pt
python train.py finetune --trainval trainval.txt --data IRSTD-1k --sctransnet SCTransNet \
  --seed 43 --init weights/baseline_seed43.pt --arm contrast --output runs/contrast43
```

For the ordinary fine-tuning control, use `--arm plain` with the same starting checkpoint and a separate output directory. The [training guide](TRAINING.md) covers the data split and training from scratch. After a new run, [fit the thresholds](INFERENCE.md#run-locally-trained-weights) on its training-set predictions.

## Reproduce Tables 1–3

```bash
python summarize.py
```

This reads the [per-image counts](results) and prints the reported IoU, detections and false-alarm pixels. You can run it with Python alone. To evaluate MassMIND from the original archives, `prepare_massmind.py` extracts the 320 listed frames and converts class 3 to a binary mask.

Download the datasets from their project pages. [IRSTD-1k](https://github.com/RuiZhang97/ISNet) · [IRDST](https://github.com/sun11999/RDIAN) · [NUDT-SIRST](https://github.com/YeRen123455/Infrared-Small-Target-Detection) · [MassMIND](https://github.com/uml-marine-robotics/MassMIND)
