# Table I evaluation in MATLAB

Run this step **after** generating the fusion outputs with [test.py](../test.py). It evaluates one method at a time. No training, network connection, additional images or compiled MEX files are required for scoring.

## Run

Tested with MATLAB R2022b and Image Processing Toolbox. Start in the repository root with the standard MATLAB path. Run the command for the dataset you prepared. Choose new output folders.

```matlab
addpath('evaluation')
[msrs, msrsMean] = evaluate_fusion('data/MSRS_Split/test/ir', ...
    'data/MSRS_Split/test/vi', 'results/msrs', 'results/scores_msrs', 112);
[tno, tnoMean] = evaluate_fusion('data/TNO/ir', 'data/TNO/vi', ...
    'results/tno', 'results/scores_tno', 44);
[m3fd, m3fdMean] = evaluate_fusion('data/M3FD/ir', 'data/M3FD/vi', ...
    'results/m3fd', 'results/scores_m3fd', 300);
```

For a short installation check, first run the three-pair example in the [main README](../README.md#quick-start). Then run:

```matlab
addpath('evaluation')
[demo, demoMean] = evaluate_fusion('examples/ir', 'examples/vi', ...
    'results/demo', 'results/scores_demo', 3);
```

The demo mean describes three examples only. Use all test pairs for Table I. Each run creates `per_image.csv` and `summary.csv`. Reference files from the released model are indexed below.

| Dataset | Per-image scores | Dataset mean |
| --- | --- | --- |
| MSRS | [112 pairs](reference/MSRS/per_image.csv) | [Summary](reference/MSRS/summary.csv) |
| TNO | [44 pairs](reference/TNO/per_image.csv) | [Summary](reference/TNO/summary.csv) |
| M3FD | [300 pairs](reference/M3FD/per_image.csv) | [Summary](reference/M3FD/summary.csv) |

## Input and averaging conventions

- Use one infrared folder, one visible folder and one output folder. All images must be registered, equal in size and stored as 8-bit grayscale or RGB. A fused file uses the infrared stem and the extension `.png`. The visible filename must match the infrared filename, with support for TNO pairs such as `IR1.tif` and `VIS1.tif`.
- The infrared directory defines the evaluation list. The optional final argument checks the number of pairs. The evaluator rejects missing files, incompatible sizes, name collisions and nonfinite scores. Each method must cover the stated evaluation set.
- Convert color inputs to grayscale with MATLAB `rgb2gray` on uint8 images. Use intensities in [0, 255]. No registration, resizing or range stretching is applied.
- Compute each metric per pair, then take the arithmetic mean across pairs before rounding to four decimals. Scores are higher-is-better. Reference CSVs use the original input filenames. Match rows by the fused filename when using renamed pairs.

## Metric conventions

| Column | Computation used in the paper |
| --- | --- |
| NMI | Sum of the two source-to-fusion terms, each equal to 2 MI(X,F) / (H(X) + H(F)), using 256 gray levels and base-2 entropy. |
| QY | Yang et al. Valid 7 × 7 windows, population moments and a source similarity threshold of 0.75. The original implementation clamps negative covariance to zero. |
| QABF | Xydeas and Petrović edge preservation with Sobel gradients. The implementation retains the original equal-magnitude branch in [fusion_scores.m](fusion_scores.m). |
| VIFP | Pixel-domain multiscale visual information fidelity. Average the two source-to-fusion scores. |
| IFC | Information fidelity criterion. Average the two source-to-fusion scores. For IFC only, extend dimensions to multiples of 32 with a minimum of 128 pixels using the original symmetric edge and constant corner convention. |

## Credits and terms

NMI, QY and QABF are implemented in [fusion_scores.m](fusion_scores.m) following the evaluation conventions of the paper. For QY and QABF, see C. Yang et al., *Information Fusion*, 2008, and C. S. Xydeas and V. Petrović, *Electronics Letters*, 2000.

We acknowledge the **Laboratory for Image and Video Engineering (LIVE), The University of Texas at Austin** for the following implementations. Their copyright notices and citation conditions apply. See the two original notices for the full terms.

- [VIFP](vendor/vifp/readme.txt) — H. R. Sheikh and A. C. Bovik, “Image Information and Visual Quality,” IEEE Transactions on Image Processing, 2006.
- [IFC](vendor/ifc/readme.txt) — H. R. Sheikh, A. C. Bovik, and G. de Veciana, “An Information Fidelity Criterion for Image Quality Assessment Using Natural Scene Statistics,” IEEE Transactions on Image Processing, 2005. The primary MATLAB function name in `distsub_est_M.m` was aligned with the filename.
- The six MATLAB routines in [vendor/pyr](vendor/pyr) come from [matlabPyrTools](https://github.com/LabForComputationalVision/matlabPyrTools) under its [MIT license](vendor/pyr/LICENSE). The repeated MEX installation message was removed from the pure MATLAB fallback. Only the reflect1 boundary convention is used here.

The repository's top-level license does not replace these terms.
