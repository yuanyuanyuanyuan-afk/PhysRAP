### PhysRAP

---

#### Introduction

Main code of [**To Remember, To Adapt, To Preempt: A Continual Test-Time Adaptation Framework for Remote Physiological Measurement in Dynamic Domain Shifts**](https://arxiv.org/html/2510.01282v1).

![main_framework_rebuttal_version](readme/main_framework_rebuttal_version.png)

---

#### Reproduce our method

##### 1 video preprocess

For raw PURE recordings, use the optional `face_alignment` package to crop faces with FAN.

```shell
python ./datasets/video_preprocess.py --dataset PURE --dataset_dir /path/to/PURE --landmarks fan
```

##### 2 dataset preprocess

For PURE, prepare the cropped recordings in place:

```shell
python ./datasets/dataset_preprocess.py --dataset PURE --dataset_dir /path/to/PURE --landmarks fan \
  --output_dir ./runs/data/pure_fan
```

For UBFC-rPPG, convert an existing PhysBench HDF5 archive containing 128×128 cropped RGB
video, BVP and timestamps. The converter resamples both video and BVP to 30 Hz.

```shell
python ./datasets/dataset_preprocess.py --dataset UBFC \
  --dataset_dir /path/to/ubfc_dataset.h5 --output_dir ./runs/data/ubfc_128 --h 128 --w 128
```

##### 3 test-time adaptation (PhysRAP)

- Perform contionual test-time adaptation with ([Pretrained Model](https://drive.google.com/file/d/18LgvH-crx_dGpP6eP5eatNmi3VD-9Z91/view?usp=sharing)):

```shell
python ./trainer.py --gpu 0 --save_path ./runs \
  --ubfc_dir /path/to/preprocessed/UBFC \
  --pure_dir /path/to/preprocessed/PURE
```

The default entry point loads `checkpoints/rppg_estimator_stu_dataset_0.pth`
into both the student and teacher, skips source training, and adapts sequentially
to `UBFC_UBFCA_PURE_PUREA`. No VIPL dataset or VIPL path is needed.
Use `--pretrained /path/to/model.pth` to select another source checkpoint, or
`--datasets PURE_PUREA` to run only selected target domains.

Both dataset paths must contain preprocessed `sample.hdf5` files with
`video_data` shaped `(C, T, H, W)` and `ecg_data` shaped `(T,)`, sampled at
30 Hz. PURE uses one recording directory per sample. UBFC is searched
recursively in sorted directory order. The A domains reuse their
base dataset path and apply horizontal flip, gamma correction, Gaussian blur and
random crop on reading. The CTTA teacher views use their own transforms.
Each run writes video-level reference and predicted heart rates to one CSV
per domain, and the domain metrics and their arithmetic means to `metrics.csv`.
The run configuration and comparisons with the paper are documented in
[the reproduction audit](experiments/paper_alignment.md).

Downloaded checkpoint: Google Drive file `18LgvH-crx_dGpP6eP5eatNmi3VD-9Z91`.
SHA-256: `a9cf6456f9bd4e9c77e4f5d8c35d83756a8a53302adfe7208aca6563c1f35adf`.
Target checkpoint indices now start at 0 (UBFC in the default sequence);
old runs whose index 0 represents VIPL are not compatible with this indexing.
The adapted student checkpoint with index 0 is saved under the run’s `ckpt/`
directory.

---

#### Cite our method

```
@inproceedings{10.1145/3746027.3754751,
author = {Chu, Shuyang and Shi, Jingang and Cheng, Xu and Chen, Haoyu and Liu, Xin and Xu, Jian and Zhao, Guoying},
title = {To Remember, To Adapt, To Preempt: A Stable Continual Test-Time Adaptation Framework for Remote Physiological Measurement in Dynamic Domain Shifts},
year = {2025},
doi = {10.1145/3746027.3754751},
booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
pages = {7307–7316}
}
```




