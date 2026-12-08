# chung-defect-detection-aps360

Cost-aware visual inspection of manufactured parts with a two-stage deep learning pipeline (APS360 course project, Henry Chung).

The pipeline decides to **ship or scrap** a part from one image, aiming for the lowest expected cost per part rather than the highest accuracy. Shipping a defective part (an escape) is assumed to cost 100 times as much as scrapping a good one (a false reject).

## Pipeline

```
image (128x128 grayscale)
  -> Stage 1: convolutional autoencoder, trained on good parts only -> error map (x - x_hat)^2
  -> Stage 2: two-stream CNN on [image, error map] -> defect types + "good"
  -> p = 1 - P(good)
  -> scrap if p > 1/101 (100:1 cost ratio), else ship
```

One autoencoder and one Stage 2 model are trained per MVTec category (metal_nut, screw, grid).

## Repository layout

```
data/raw/            datasets (not tracked; see "Data sources")
  mvtec/             metal_nut, screw, grid
  manta/             nut/nut/test, screw/screw/test (external test only)
  NEU-CLS/, gc10/    steel datasets (explored; not used in the final pipeline)
src/loaders.py       one loader per dataset (load_mvtec, load_neu, load_gc10, load_manta)
notebooks/           run in order, from inside notebooks/
```

| Notebook | What it does | Saves |
|---|---|---|
| `01_explore_data.ipynb` | Counts images per dataset and class | - |
| `02_data_split.ipynb` | Fixed splits (seed 42): train-good 70/15/15, each defect type 40/20/40; checks 0 overlap | `splits_mvtec.pt` |
| `03_baseline.ipynb` | Linear classifier (32x32) and mean-template baselines; ship-all / scrap-all costs | `baseline_predictions.pt` |
| `04_autoencoder.ipynb` | Stage 1 autoencoder: overfit check, training, AUROC | `checkpoints/`, `ae_predictions.pt` |
| `05_error_maps.ipynb` | Error maps for every split, worst-1% anomaly score, threshold tau (chosen on validation) | `error_maps.pt`, `stage1_predictions.pt` |
| `06_stage2.ipynb` | Stage 2: image-only model A vs two-stream model B, class-imbalance fix, selection by validation macro F1 | `stage2_predictions.pt` |
| `07_cost.ipynb` | Decision rule, expected cost per part for every policy, cost-ratio sweep, costly mistakes | `cost_results.pt`, figures |
| `08_manta.ipynb` | External test on MANTA with the MVTec-trained models, no retraining | `manta_predictions.pt` |
| `09_report_figures.ipynb` | Figures for the final report, from saved files only | `report_figures/` |

Notebooks 07 and 08 only read saved prediction files, so the report tables can be rebuilt without retraining. If 05 or 06 is rerun, rerun everything after it so all numbers come from the same run.

## Reproducing

1. Put the datasets in `data/raw/` as shown above.
2. Install PyTorch, torchvision, numpy, pandas, matplotlib and pillow.
3. Run the notebooks in order from inside `notebooks/`.

The test split is used once for the reported numbers; every threshold, epoch and setting is chosen on validation.

## Results (test set, 100:1 cost ratio, 5% assumed defect rate)

| | metal_nut | screw | grid |
|---|---|---|---|
| Stage 1 AUROC (autoencoder, worst-1% score) | 0.634 | 0.661 | 0.731 |
| Stage 2 macro F1: linear baseline / model A / model B | 0.438 / 0.408 / 0.447 | 0.104 / 0.258 / 0.239 | 0.099 / 0.102 / 0.211 |
| Expected cost per part, full pipeline (scrap-all = 0.950) | 1.758 | 1.895 | 1.060 |

Pooled over categories, no policy beats scrapping every part at 100:1 and a 5% defect rate. At a 1% defect rate, Stage 1 only, Stage 2 only and the full pipeline all beat both ship-all and scrap-all. On MANTA (plastic parts, side view) the MVTec-trained models flag every part, so they do not carry over to a different part type without retraining. Details are in `07_cost.ipynb` and `08_manta.ipynb`.

## Data sources and attribution

- **MVTec AD** (metal_nut, screw, grid). Downloaded from https://www.mvtec.com/company/research/datasets/mvtec-ad. License: CC BY-NC-SA 4.0. Used for non-commercial coursework.
- **MANTA** (Mechanics: nut and screw, test folders only). Downloaded from figshare via the project page https://grainnet.github.io/MANTA. License: CC BY-NC-SA 4.0. Used only as an external test set; its training images are not used.
- **NEU-CLS** (1,800 images, 6 classes). Downloaded from <figshare or authors' page URL>.
- **GC10-DET** (about 2,294 images, 10 classes). Downloaded from the Roboflow Universe mirror (version 5, COCO export): https://universe.roboflow.com/nanjing-university-of-information-science-and-technology/gc10-det-zukta. License on the mirror: CC BY 4.0.

## References

1. P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. International Journal of Computer Vision 129(4):1038-1059, 2021. https://doi.org/10.1007/s11263-020-01400-4
2. P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR, 2019. https://doi.org/10.1109/CVPR.2019.00982
3. K. Song and Y. Yan. A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects. Applied Surface Science 285:858-864, 2013.
4. X. Lv, F. Duan, J. Jiang, X. Fu, L. Gan. Deep Metallic Surface Defect Detection: The New Benchmark and Detection Network. Sensors 20(6):1562, 2020. https://doi.org/10.3390/s20061562
5. L. Fan, D. Fan, Z. Hu, Y. Ding, D. Di, K. Yi, M. Pagnucco, Y. Song. MANTA: A Large-Scale Multi-View and Visual-Text Anomaly Detection Dataset for Tiny Objects. CVPR, 2025. https://arxiv.org/abs/2412.04867
