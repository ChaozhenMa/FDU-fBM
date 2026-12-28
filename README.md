# FDU-fBM

**Fractional Deep Unfolding with fBM Diffusion for Infrared and Visible Image Fusion**

Chaozhen Ma, Rencan Nie, Jinde Cao, Ying Zhang, and Mingchuan Tan

This repository contains the PyTorch implementation of FDU-fBM for registered infrared and visible image pairs. It provides two-phase training, fusion inference, the MSRS split manifest, and a small CPU test. The trained fusion checkpoint is included for inference. Dataset images and downstream task models are excluded.

## Setup

Use a clean Python environment. The implementation was checked with Python 3.9.20, PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.0.1 and Pillow 8.2.0. Install the PyTorch build appropriate for your CPU or CUDA system, then run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

The smoke test uses synthetic tensors. It checks the pretraining loss, the number of stages, complementary modality weights, the fusion loss and the expected gradient paths. It requires no downloads or training data after installation.

## Quick start with the trained model

Run these commands from the repository root. Replace the two input paths with your own aligned infrared and visible files. No pretraining or joint training is required.

```bash
python test.py --ir path/to/ir.png --vi path/to/vi.png --out results/demo
```

For a directory of aligned images with matching filenames, use

```bash
python test.py --ir data/MSRS_Split/test/ir --vi data/MSRS_Split/test/vi --dataset-type MSRS --out results/msrs
```

`test.py` loads the [Table I fusion checkpoint](fusion_K3_H075.pth) by default. It contains the complete model after joint training (K = 3, H = 0.75). Its SHA-256 digest is `bffbb2fd1cca3d79f1a86a020451a0936640dae246aea307849859d402e25792`.

The predicted image is saved as an 8-bit PNG named after the infrared input. Use a new or empty output folder. The script uses CUDA when a GPU is available and falls back to CPU otherwise. Add `--device cpu` to force CPU inference.

## Verification

With the included checkpoint and the original aligned inputs, the saved 8-bit pixels matched the archived fusion outputs for all 112 MSRS, 44 TNO and 300 M3FD test pairs in the checked CUDA environment. This compares decoded pixels. It does not recalculate the metrics in Table I. Different library versions and hardware can affect rounding.

## Data

Obtain MSRS from the dataset authors under its terms of use. The file [msrs_split.csv](msrs_split.csv) records the filenames assigned to each split. Use the same filename for the infrared and visible images in each pair.

```text
data/MSRS_Split/
├── train/
│   ├── ir/
│   └── vi/
├── val/
│   ├── ir/
│   └── vi/
└── test/
    ├── ir/
    └── vi/
```

| Split | Pairs | Use |
| --- | ---: | --- |
| train | 904 | Pretraining and joint optimization |
| val | 112 | Checkpoint selection and parameter analysis |
| test | 112 | Held-out fusion evaluation |

Training reads the train and val directories. Arrange the files according to the manifest before running the commands below. The dry run reports the number of matched filenames in each directory. It does not move files.

## Training

```bash
python train.py --dataset-root data/MSRS_Split --dry-run
python train.py --dataset-root data/MSRS_Split --phase both --out runs/main --device cuda
```

Phase I trains a conditional U-Net to predict added Gaussian noise on infrared luminance. The MA-fBM marginal standard deviation determines the scale. The network receives the noisy luminance, the signed structural condition and the Hurst index. The sampled time sets the noise scale only.

Phase II initializes the shared U-Net with the best Phase I checkpoint and jointly trains the fusion network. Each phase selects its checkpoint by validation loss. To run the phases separately, use distinct output directories.

```bash
python train.py --dataset-root data/MSRS_Split --phase pretrain --out runs/phase1 --device cuda
python train.py --dataset-root data/MSRS_Split --phase joint --pretrained runs/phase1/stage1_pretrain/unet_pretrain_best.pth --out runs/phase2 --device cuda
```

| Setting | Phase I | Phase II |
| --- | --- | --- |
| Epochs | 50 | 100 |
| Batch size | 16 | 8 |
| AdamW learning rate | 1e-4 | 1e-4 for update parameters and Weight-Net, 1e-6 for the U-Net |
| Weight decay | 1e-4 | 1e-4 |

Use a new output directory for each run. The default seed is 42. Device, software versions and the stochastic training process can affect results.

## Inference with a newly trained checkpoint

The following examples use the best Phase II state dictionary from the combined training command. Replace the checkpoint path if using a different run. The Phase I checkpoint alone cannot run fusion.

```bash
python test.py --ir data/MSRS_Split/test/ir/00357D.png --vi data/MSRS_Split/test/vi/00357D.png --checkpoint runs/main/stage2_joint/dual_frac_dun_best.pth --out results/single --device auto
python test.py --ir data/MSRS_Split/test/ir --vi data/MSRS_Split/test/vi --checkpoint runs/main/stage2_joint/dual_frac_dun_best.pth --out results/retrained_msrs --dataset-type MSRS --device auto
```

- The two inputs must be registered and have the same dimensions. Reflection padding is removed before saving the output.
- MSRS and M3FD use visible chrominance for color reconstruction. With `--dataset-type TNO`, the output is grayscale stored in three identical channels. Folder mode supports matching filenames and also pairs `IR<number>.tif` with `VIS<number>.tif` for TNO.
- The script writes PNG files and an inference report. An optional `--reference` file or folder enables exact pixel checks and returns exit status 2 for differences. The script does not compute benchmark metrics.

## Paper and implementation

| Component | File | Details |
| --- | --- | --- |
| Source-fidelity update | [model.py](model.py) | Eqs. (1)–(3). Weight-Net is shared, with stage-specific step sizes and intensity coefficients. |
| Structural condition | [model.py](model.py) | Eqs. (4)–(6). Four finite GL responses, gradient-dependent spatial modulation and a detached signed difference. |
| MA-fBM noise scales | [noise_generator.py](noise_generator.py) | Eqs. (7)–(8). The finite approximation uses five OU components and a unit time horizon. The weight calculation follows the FDBM formulation (see the MA-fBM reference in the paper). |
| Residual correction | [model.py](model.py) | Eq. (9). The shared conditional U-Net predicts a residual subtracted from the intermediate estimate. Fusion uses no noise sampling. |
| Training objectives | [train.py](train.py) and [loss.py](loss.py) | Eqs. (10)–(14). Noise-prediction MSE in Phase I, followed by intensity, SSIM and inter-stage information consistency losses in Phase II. |

[config.py](config.py) sets three stages, H = 0.75 and κ = 5. The nominal fractional order 0.1 maps to approximately 0.1019. The structural condition is detached, so the joint loss does not update the order or attenuation coefficient. The intensity, SSIM and ISIC weights are 1, 0.5 and 0.2, respectively.

The repository covers the fusion model and its training procedure. Medical image preprocessing, downstream evaluation, training logs and figure-generation scripts are outside its scope.
