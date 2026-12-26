# KITTI localization plots

After [exporting validation predictions](../README.md#inference-and-visualization), run this command from the repository root.

```sh
python -m tools.uncertain_influence \
  --cfg_file tools/cfgs/kitti_models/GLENet_VR_gaussian.yaml \
  --pred_pkl output/kitti_models/GLENet_VR_gaussian/default/eval/epoch_80/val/default/final_result/data/result_with_uncertainty_epoch_80.pkl \
  --gt_info_pkl data/kitti/kitti_infos_val.pkl \
  --save_dir uncertain_influence/results
```

The script groups detections by the mean predicted standard deviation of the three center coordinates and plots the mean BEV overlap loss in each group. The output directory contains the figures and per-detection statistics. See [KITTI calibration](../analysis/) for the coverage experiments.
