# GLENet label uncertainty

This optional workflow estimates label uncertainty using the generative model of [Zhang et al. (IJCV 2023)](https://doi.org/10.1007/s11263-023-01869-9). Complete the [KITTI setup](../README.md#detector-setup) first. Run each block from the directory containing this README.

Train the conditional variational autoencoder on ten folds.

```bash
mkdir -p logs
exp_id=exp20
GPU_IDS="${GPU_IDS:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
for fold in $(seq 0 9); do
  sed "s@# FOLD_IDX: 0@FOLD_IDX: ${fold}@" cfgs/${exp_id}_gen_ori.yaml > cfgs/${exp_id}_gen.yaml
  CUDA_VISIBLE_DEVICES="${GPU_IDS}" bash scripts/dist_train.sh "${NUM_GPUS}" \
    --cfg_file cfgs/${exp_id}_gen.yaml \
    --tcp_port 18889 \
    --max_ckpt_save_num 10 \
    --workers 1 \
    --extra_tag fold_${fold}
done
```

Sample predictions for each fold.

```bash
exp_id=exp20
for fold in $(seq 0 9); do
  sed "s@# FOLD_IDX: 0@FOLD_IDX: ${fold}@" cfgs/${exp_id}_gen_ori.yaml > cfgs/${exp_id}_gen.yaml
  sh predict.sh ${exp_id}_gen fold_${fold} 400 0
done
```

Compute the variance and write it to the KITTI metadata.

```bash
mkdir -p output/uncertainty_dump
python mapping_uncertainty.py
mkdir -p kitti
cp -n ../data/kitti/kitti_infos_train.pkl kitti/kitti_infos_train_ori.pkl
cp -n ../data/kitti/kitti_dbinfos_train.pkl kitti/kitti_dbinfos_train_ori.pkl
python change_gt_infos.py
```
