# KITTI uncertainty analysis for SIGMA

Run from this directory with Python 3.9+ on CPU. The statistics come from the [KITTI benchmark](https://doi.org/10.1109/CVPR.2012.6248074) and our [3D detector](../). [BibTeX](../references.bib)

```sh
python -m pip install numpy scipy scikit-learn
python analyze.py --json results.json
```

The included `matches.npz` contains scalar statistics extracted from the epoch-80 KITTI validation predictions. The analysis reads no model weights or images. The command recomputes the results below.

## Uncertainty versus localization error

For the trend plot we retain all 14,619 car detections with score at least 0.3. Each row in `trend` records mean predicted standard deviation over x, y and z in metres and one minus the best available BEV IoU. A detection with no available overlap has loss one. Grouped by uncertainty quintile, the means are 0.1290, 0.1513, 0.2255, 0.3701 and 0.4880.

The two coverage studies below require a matched car. In each frame we process detections in descending score order and consume the best remaining ground truth at IoU ≥ 0.1. The 12,314 matched rows contain the frame ID, metric standard deviations, BEV IoU, predicted planar range and two different geometric margins. Both studies split by frame, so all cars from a frame remain on the same side of each split.

## Full-box calibration

The base radius inverts the CDF of the largest absolute planar center error under independent normal errors. The field `radius` measures the smallest world-axis square that, added to the predicted rectangle by Minkowski addition, encloses the true footprint. This check includes size and yaw errors.

Shuffle the sorted matched frame IDs with NumPy seed 2830. The first half supplies 6,189 calibration matches. For target p, take the ceil((n+1)p)-th smallest ratio of required to base radius. Apply that one scale to the remaining 6,125 matches.

| Target | Median radius before / after (m) | Full coverage before / after | Absolute error before / after (pp) |
| --- | --- | --- | --- |
| 85% | 0.402 / 0.243 | 96.03% / 85.09% | 11.03 / 0.09 |
| 90% | 0.446 / 0.285 | 97.06% / 89.60% | 7.06 / 0.40 |
| 95% | 0.513 / 0.372 | 98.12% / 95.15% | 3.12 / 0.15 |

The calibration changes the margin around each prediction. Box centers, sizes and detection scores stay fixed.

## Range-dependent padding

Here `padding` is the extra distance per side in the predicted box's own axes. The fit uses 9,746 matches with frame ID modulo five different from zero. Compute the 90th percentile in each 5 m bin, pool ranges from 55 m onward and apply nondecreasing isotonic regression weighted by bin count. Interpolate linearly between bin centers and hold the end values outside them. The JSON keys `centers_m` and `q90_m` under `range_fit` define the resulting curve.

The holdout covers 2,315 of 2,568 matches (90.15%) overall. Coverage varies by distance. Below 5 m the fitted margin is about 0.256 m at the first bin center, compared with the raw 0.449 m quantile. The holdout covers 31 of 41 such cars. The five-fold diagnostic evaluates each car once and covers 160 of 232 below 5 m. These checks reuse KITTI validation frames and do not establish performance in a new driving domain.

## Regenerate the statistics

Use a single GPU for the [Gaussian export](../tools/test_gaussian.py). Supply trusted pickle files from your own evaluation. The car-only configuration uses class ID 1. The exporter provides x, y and z uncertainty. As in the original analysis, x and y are scaled by the predicted BEV diagonal and z by the predicted height.

```sh
python -m pip install opencv-python-headless
python extract.py /path/to/result_with_uncertainty_epoch_80.pkl /path/to/kitti_infos_val.pkl new.npz
python analyze.py --data new.npz
```

The [ROI head](../pcdet/models/roi_heads/voxelrcnn_gaussian_iou_head.py) trains seven encoded residuals including yaw. It uses inverse-variance-weighted Smooth L1 plus half the log variance, with corner regularization enabled by the [configuration](../tools/cfgs/kitti_models/GLENet_VR_gaussian.yaml). The planar calibration uses only x and y uncertainty.
