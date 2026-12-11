#!/bin/bash
set -eu
cd /home/yjx/PhysRAP
experiment="$PWD/runs/vipl_four_targets_20261211"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
exec > "$experiment/console.log" 2>&1
trap 'echo "$?" > "$experiment/exit_code"' EXIT
.venv/bin/python -u "$experiment/code/trainer.py" --gpu 0 --pretrained "$PWD/checkpoints/rppg_estimator_stu_dataset_0.pth" --datasets UBFC_UBFCA_PURE_PUREA --ubfc_dir "$PWD/runs/data/ubfc" --pure_dir /home/yjx/PURE_yjx --save_path "$experiment/output" --num_rppg 160 --batch_size 4 --img_size 128
.venv/bin/python "$experiment/report.py"
