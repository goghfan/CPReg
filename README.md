# CPReg: Conditional Pose Proposal Coverage for Robust 2D–3D Medical Registration

Official PyTorch implementation for **Conditional Pose Proposal Coverage for Robust 2D–3D Medical Registration** (AAAI 2027).

> **Authors:** Fan Gao, Yuanbo He, Jiahao Cui, Yuting Guo, Qing Xia, Shuai Li, Aimin Hao

- **Supplementary Material:** [Supplementary_Material.pdf](Supplementary_Material.pdf)

## Overview

CPReg addresses projection-induced ambiguity and wrong-basin convergence in single-view 2D–3D medical image registration. Instead of initializing local similarity optimization from a single deterministic pose regression, CPReg predicts an image-conditioned Gaussian mixture proposal on $\mathfrak{se}(3)$ and performs:

1. **Conditional multi-start proposal generation**: samples candidate poses around the predicted mixture components and covariances.
2. **Short-horizon MNCC probing**: evaluates competing trajectories using differentiable DRR rendering (DiffDRR) and Multiscale Normalized Cross-Correlation (`MNCC`).
3. **Long-horizon refinement**: selects the leading trajectory and continues similarity optimization with optimizer state transfer.

## Installation

A Linux + CUDA environment with Python 3.10+ is recommended.

```bash
git clone https://github.com/goghfan/CPReg-AAAI2027.git
cd CPReg-AAAI2027
pip install -r requirements.txt
```

## Datasets

Public datasets are not included in this repository:

- **DeepFluoro** (pelvic X-ray to CT registration, 6 specimens / 366 X-rays): prepare `ipcai_2020_full_res_data.h5` and pass its path via `--dataset_path`.
- **Ljubljana** (2D–3D cerebral DSA registration, 10 subjects × AP/LAT = 20 views): prepare `ljubljana.h5` and pass its path via `--dataset_path`.

## Usage

### 1. DeepFluoro Benchmark

#### Train CPReg (per specimen, synthetic DRR supervision)

```bash
python scripts/train_deepfluoro.py \
    --dataset_path /path/to/ipcai_2020_full_res_data.h5 \
    --save_root ./checkpoints/deepfluoro \
    --ids 1 2 3 4 5 6 \
    --gpu 0
```

#### Evaluate CPReg

```bash
python scripts/eval_deepfluoro.py \
    --dataset_path /path/to/ipcai_2020_full_res_data.h5 \
    --ckpt_root ./checkpoints/deepfluoro \
    --out_dir ./outputs/deepfluoro \
    --short_steps 60 \
    --long_steps 200 \
    --gpu 0
```

### 2. Ljubljana DSA Benchmark

#### Train CPReg on AP and LAT views

```bash
python scripts/train_ljubljana.py \
    --dataset_path /path/to/ljubljana.h5 \
    --save_root ./checkpoints/ljubljana \
    --ids 0 1 2 3 4 5 6 7 8 9 \
    --views ap lat \
    --gpu 0
```

#### Evaluate CPReg on Ljubljana DSA

```bash
python scripts/eval_ljubljana.py \
    --dataset_path /path/to/ljubljana.h5 \
    --ckpt_root ./checkpoints/ljubljana \
    --out_dir ./outputs/ljubljana \
    --short_steps 1000 \
    --long_steps 4000 \
    --gpu 0
```

## Repository Structure

```text
CPReg-AAAI2027/
├── cpreg/
│   ├── calibration.py       # RigidTransform, SE(3)/SO(3) conversions, perspective projection
│   ├── deepfluoro.py        # DeepFluoro HDF5 loader, DRR setup, and landmark TRE evaluator
│   ├── ljubljana.py         # Ljubljana DSA loader, DRR setup, and evaluator
│   ├── metrics.py           # GeodesicSE3, DoubleGeodesic, NCC wrappers
│   ├── models.py            # CPRegK2GMM, CPRegK2Diagonal, CPRegK2FixedSigma
│   ├── optimizer.py         # Proposal sampling, MNCC probing, and long-horizon refinement
│   └── probabilistic.py     # Cholesky & diagonal GMM NLL and entropy losses
├── scripts/
│   ├── train_deepfluoro.py  # DeepFluoro training CLI
│   ├── eval_deepfluoro.py   # DeepFluoro evaluation CLI
│   ├── train_ljubljana.py   # Ljubljana training CLI
│   └── eval_ljubljana.py    # Ljubljana evaluation CLI
└── tests/
    └── test_smoke.py        # CPU smoke tests
```

## Tests

```bash
python tests/test_smoke.py
```

## Citation

```bibtex
@inproceedings{gao2027cpreg,
  title     = {Conditional Pose Proposal Coverage for Robust 2D--3D Medical Registration},
  author    = {Gao, Fan and He, Yuanbo and Cui, Jiahao and Guo, Yuting and Xia, Qing and Li, Shuai and Hao, Aimin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
