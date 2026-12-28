# FDU-fBM

**Fractional Deep Unfolding with fBM Diffusion for Infrared and Visible Image Fusion**

Chaozhen Ma, Rencan Nie, Jinde Cao, Ying Zhang, and Mingchuan Tan

[Quick start](#quick-start) · [Examples](#examples) · [Datasets](#datasets) · [Evaluation](#evaluation) · [Training](#training) · [Implementation](#paper-and-implementation)

FDU-fBM fuses a registered infrared and visible image pair in three deterministic stages. Each stage updates the luminance estimate using spatially varying source weights. A shared conditional U-Net then predicts a residual correction guided by finite fractional features. During pretraining, the marginal standard deviation of a Markovian approximation of fractional Brownian motion sets the Gaussian noise scale.

![FDU-fBM. The top row shows the unfolded fusion stages. The middle panels detail the source update, fractional features and conditional U-Net. The bottom panel shows pretraining and joint optimization.](assets/framework.png)

## Quick start

The [trained fusion model](fusion_K3_H075.pth) from Table I is included. Install the dependencies once in a Python environment with a suitable CPU or CUDA build of PyTorch. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python test.py
```

**PyCharm:** select the environment with the dependencies installed, right-click `test.py` and choose **Run**. Leave the script parameters empty. No training, manual checkpoint selection or MATLAB installation is needed.

On the first run, `test.py` downloads **three aligned pairs** from the official [MSRS repository](https://github.com/Linfeng-Tang/MSRS) and verifies all six files by SHA-256. This requires access to `raw.githubusercontent.com`. Subsequent runs reuse the verified images in `examples/ir` and `examples/vi` offline. Each run prints its output path and saves three PNGs and `inference_report.json` in a new `results/demo_*/` folder.

For an **offline demo**, run `python prepare_msrs.py --split examples --source path/to/MSRS-main` once with the original upstream train/test tree, then run `python test.py`. Alternatively, copy the verified `examples/ir` and `examples/vi` folders from a previous run. Keep your own images in separate folders.

### Fuse your own images

Supply both `--ir` and `--vi` to bypass the demo and all downloads. Use two aligned images of the same dimensions or two directories with matching filenames. If you omit `--out`, each run creates a new `results/fused_*/` folder. An explicit output folder must be new or empty to protect earlier results.

```bash
python test.py --ir path/to/ir.png --vi path/to/vi.png --out results/single
python test.py --ir path/to/ir --vi path/to/vi --out results/batch
```

- Use `--device cpu` to force CPU inference. Otherwise the script selects CUDA when available.
- The default is color reconstruction with visible chrominance. Use `--dataset-type TNO` for grayscale output stored in three identical channels.
- Run `python smoke_test.py` for a small offline CPU check with synthetic tensors.
- Tested with Python 3.9.20, PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.0.1 and Pillow 8.2.0.
- The included checkpoint contains the complete model after joint training (K = 3, H = 0.75). SHA-256: `bffbb2fd1cca3d79f1a86a020451a0936640dae246aea307849859d402e25792`.

## Examples

The two source columns link directly to images hosted by the MSRS authors. The final column shows unmodified 8-bit outputs from the included model. Click a panel to view it at full resolution.

| MSRS pair | Infrared | Visible | FDU-fBM |
| :-- | :--: | :--: | :--: |
| 00196D<br>Fig. 3 | [![00196D ir](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/ir/00196D.png)](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/ir/00196D.png) | [![00196D vi](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/vi/00196D.png)](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/vi/00196D.png) | [![00196D fused](examples/expected/00196D.png)](examples/expected/00196D.png) |
| 00357D<br>Fig. 5 | [![00357D ir](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/ir/00357D.png)](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/ir/00357D.png) | [![00357D vi](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/vi/00357D.png)](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/test/vi/00357D.png) | [![00357D fused](examples/expected/00357D.png)](examples/expected/00357D.png) |
| 00010N<br>Night | [![00010N ir](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/train/ir/00010N.png)](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/train/ir/00010N.png) | [![00010N vi](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/train/vi/00010N.png)](https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/train/vi/00010N.png) | [![00010N fused](examples/expected/00010N.png)](examples/expected/00010N.png) |

To compare against the bundled results, append `--reference examples/expected` to the demo inference command. This optional check requires exact pixel equality. Hardware and library differences can change the last rounding step. In a CPU test on 00357D the maximum difference from the CUDA output was one 8-bit level.

## Datasets

### MSRS

The paper uses a **custom split of 1,128 pairs** from [MSRS](https://github.com/Linfeng-Tang/MSRS/tree/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5). Use the paper split for comparison. The folder names in the upstream release do not specify our train, validation and test assignments.

| Paper split | Pairs | From upstream train | From upstream test | Use |
| --- | ---: | ---: | ---: | --- |
| Train | 904 | 678 | 226 | Both training phases |
| Validation | 112 | 112 | 0 | Checkpoint selection and parameter analysis |
| Test | 112 | 56 | 56 | Fusion comparison and ablation |

[msrs_split.csv](msrs_split.csv) lists the assignments. [msrs_sources.csv](splits/msrs_sources.csv) provides upstream locations and SHA-256 hashes for both modalities. The three splits are disjoint by sample ID. All 2,256 files were matched by content to the pinned upstream revision.

Choose **one** of the following options. Downloads resume by checking existing files. Mismatches stop the script.

```bash
# Test set only
python prepare_msrs.py --split test

# All 1,128 pairs, downloaded from the MSRS authors
python prepare_msrs.py --split all

# Offline alternative using a local copy of the official train and test folders
python prepare_msrs.py --split all --source path/to/MSRS-main
```

The resulting structure is `data/MSRS_Split/{train,val,test}/{ir,vi}/`. The script keeps the original data intact. Follow the dataset authors' terms and cite their work.

### External benchmarks

| Benchmark | Test pairs | Source | Test manifest |
| --- | ---: | --- | --- |
| TNO | 44 | [TNO Image Fusion Dataset](https://doi.org/10.6084/m9.figshare.1008029.v2) | [tno_test.csv](splits/tno_test.csv) |
| M3FD | 300 | [TarDAL / M3FD](https://github.com/JinyuanLiu-CV/TarDAL) | [m3fd_test.csv](splits/m3fd_test.csv) |

These are the exact inputs used in our evaluation. The short numeric names are **local experiment identifiers**. Public archives may have different names, preprocessing or subsets. Each manifest gives the dimensions, original file hashes and SHA-256 of row-major RGB bytes after Pillow decoding. The preparation script uses the dimensions and decoded pixels to find pairs, even if the inputs were renamed. It never resizes or substitutes images.

Point each command at two flat input directories. Omit `--out` for verification only. With `--out`, use a new directory for paired, lossless PNGs. The TNO check also works with the paired IR1.tif / VIS1.tif naming convention.

```bash
python prepare_external.py --dataset TNO --ir path/to/TNO/ir --vi path/to/TNO/vi --out data/TNO
python prepare_external.py --dataset M3FD --ir path/to/M3FD/ir --vi path/to/M3FD/vi --out data/M3FD
```

## Evaluation

Run inference on the prepared test folders. The [MATLAB evaluator](evaluation/README.md) reads the resulting PNGs and reports per-image scores and dataset means. MATLAB is needed only for these metrics.

```bash
python test.py --ir data/MSRS_Split/test/ir --vi data/MSRS_Split/test/vi --dataset-type MSRS --out results/msrs
python test.py --ir data/TNO/ir --vi data/TNO/vi --dataset-type TNO --out results/tno
python test.py --ir data/M3FD/ir --vi data/M3FD/vi --dataset-type M3FD --out results/m3fd
```

**FDU-fBM results in Table I**

| Test set | Pairs | NMI ↑ | Q<sub>Y</sub> ↑ | Q<sub>AB/F</sub> ↑ | VIFP ↑ | IFC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3FD | 300 | 0.8953 | 0.9318 | 0.5532 | 0.3928 | 5.3782 |
| MSRS | 112 | 0.8810 | 0.9514 | 0.6835 | 0.5147 | 4.6101 |
| TNO | 44 | 0.9750 | 0.9710 | 0.5940 | 0.4764 | 7.2949 |

With the supplied checkpoint and the original inputs, all 456 decoded fusion outputs matched the archived results pixel for pixel in the tested CUDA environment. All 15 FDU-fBM means recomputed with the bundled MATLAB evaluator matched Table I to four decimal places. See the [per-image scores and means](evaluation/README.md#run).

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

## Acknowledgments and licensing

- The MSRS dataset is associated with L. Tang et al., *PIAFusion: A progressive infrared and visible image fusion network based on illumination aware*, Information Fusion, 2022. See [MSRS](https://github.com/Linfeng-Tang/MSRS) for its sources, including MFNet, and citation instructions.
- We thank A. Toet for TNO and J. Liu et al. for M3FD. Please consult the dataset providers for access and usage terms.
- For the MA-fBM construction, see G. Nobis et al., [Generative Fractional Diffusion Models](https://arxiv.org/abs/2310.17638) (NeurIPS 2024) and *Fractional Diffusion Bridge Models* (NeurIPS 2025). Our weight calculation follows the [FDBM weight formulation](https://github.com/GabrielNobis/FDBM_paired/blob/main/fdbm/optimal_weights.py).
- We acknowledge the Laboratory for Image and Video Engineering (LIVE), The University of Texas at Austin, for VIFP and IFC, and the Lab for Computational Vision for matlabPyrTools. See [evaluation credits and terms](evaluation/README.md#credits-and-terms).
- The [MIT license](LICENSE) applies to the original FDU-fBM software and the included fusion checkpoint. Datasets, example images, paper artwork and third-party components are excluded. Their respective rights and terms remain in force.
