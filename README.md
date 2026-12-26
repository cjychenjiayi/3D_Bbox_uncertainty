# 3D bounding box uncertainty

This is the standalone 3D perception module for [SIGMA](https://arxiv.org/abs/2610.09520). The [full SIGMA repository](https://github.com/cjychenjiayi/SIGMA) also includes 2D perception and a CARLA planning demo.

Our implementation builds on [GLENet](https://github.com/Eaphan/GLENet) and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet). GLENet estimates uncertainty in ground-truth annotations. We extend its [Voxel R-CNN](https://arxiv.org/abs/2012.15712) detector with a Gaussian regression head that estimates uncertainty for each predicted box at inference time.

![KITTI camera and bird’s-eye views of predicted boxes and positional uncertainty](assets/readme/qualitative_uncertainty_frame_000008.png)

## KITTI analysis

Run the [calibration analysis](analysis/) on CPU with the included statistics. From the repository root, run the following commands.

```sh
python -m pip install numpy scipy scikit-learn
python analysis/analyze.py
```

The analysis groups detections by predicted uncertainty, measures full-box coverage and fits a distance-dependent margin for CARLA.

![Mean BEV overlap loss by uncertainty group](assets/readme/uncertainty_tracks_error.png)

## Detector setup

Run each command block below from the repository root. Use the CUDA toolkit matching PyTorch and set `CUDA_HOME` to its installation directory. One compatible environment uses Python 3.8, PyTorch 1.10.2 and CUDA 11.3.

```sh
conda create -n sigma-3d python=3.8 -y
conda activate sigma-3d
python -m pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install -r requirements.txt spconv-cu113
python setup.py develop
```

Download the [KITTI object detection data](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d). The object directory should contain `training/` and `testing/` with calibration, left camera images and Velodyne scans, plus `training/label_2/`. The training configuration uses [road planes](https://drive.google.com/file/d/1d5mq0RXRnvHPVeKx6Q612z0YRO1t2wAp/view?usp=sharing) under `training/planes/`.

```sh
bash tools/scripts/setup_kitti_symlinks.sh /path/to/KITTI/object
python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos \
  tools/cfgs/dataset_configs/kitti_dataset.yaml
```

## Inference and visualization

Our [epoch 80 checkpoint](https://github.com/cjychenjiayi/3D_Bbox_uncertainty/releases/tag/bbox_uncertain_checkpoint) is available in this repository. Use one GPU to export the validation predictions.

```sh
mkdir -p checkpoints/gaussian
wget -O checkpoints/gaussian/checkpoint_epoch_80.pth \
  https://github.com/cjychenjiayi/3D_Bbox_uncertainty/releases/download/bbox_uncertain_checkpoint/checkpoint_epoch_80.pth
cd tools
python test_gaussian.py --cfg_file cfgs/kitti_models/GLENet_VR_gaussian.yaml \
  --batch_size 4 --ckpt ../checkpoints/gaussian/checkpoint_epoch_80.pth --save_to_file
```

The [exporter](tools/eval_utils/eval_utils_gaussian.py) saves box coordinates, labels, detection scores and `uncertainty_xyz`. See [localization plots](uncertain_influence/) for the export path and [calibration](analysis/) to regenerate the scalar statistics.

```sh
cd tools
python vis_pic_uncertain.py --cfg_file cfgs/kitti_models/GLENet_VR_gaussian.yaml \
  --ckpt ../checkpoints/gaussian/checkpoint_epoch_80.pth \
  --uncertainty_scale 1.0 --save_dir ../visualization_outputs/vis_full_uncertainty
```

## Training

The [Gaussian head](pcdet/models/roi_heads/voxelrcnn_gaussian_iou_head.py) predicts log variance for seven encoded box residuals, including yaw. The [training configuration](tools/cfgs/kitti_models/GLENet_VR_gaussian.yaml) uses inverse-variance-weighted Smooth L1 and corner regularization.

```sh
cd tools
bash scripts/dist_train.sh 2 --cfg_file cfgs/kitti_models/GLENet_VR_gaussian.yaml \
  --batch_size 4 --epochs 80 --extra_tag full_gaussian_run
```

For GLENet's original label uncertainty workflow, see the [CVAE instructions](cvae_uncertainty/).

## References and licenses

Please cite [SIGMA](https://arxiv.org/abs/2610.09520) and the original work relevant to your use. [BibTeX](references.bib)

- Zhang et al., [GLENet: Boosting 3D Object Detectors with Generative Label Uncertainty Estimation](https://doi.org/10.1007/s11263-023-01869-9), IJCV, 2023.
- Deng et al., [Voxel R-CNN: Towards High Performance Voxel-based 3D Object Detection](https://arxiv.org/abs/2012.15712), AAAI, 2021.
- OpenPCDet Development Team, [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), 2020.
- Geiger et al., [Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite](https://doi.org/10.1109/CVPR.2012.6248074), CVPR, 2012.

[GLENet](https://github.com/Eaphan/GLENet/blob/main/LICENSE) and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet/blob/master/LICENSE) use the [Apache License, Version 2.0](LICENSE). The bundled [KITTI evaluator](https://github.com/traveller59/kitti-object-eval-python) retains its [MIT License](pcdet/datasets/kitti/kitti_object_eval_python/LICENSE).
