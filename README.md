# Consist-Retinex

**One-Step Noise-Emphasized Consistency Training Accelerates High-Quality Retinex Enhancement**

Consist-Retinex is a consistency-model framework for **one-step** low-light image enhancement.
It first uses a Retinex Transformer Decomposition Network (TDN) to factorize an image into
reflectance and illumination, then trains two conditional consistency models — one for
reflectance (`Diff_RDA`) and one for illumination (`Diff_IDA`) — with a **Retinex-aware dual
objective** (temporal consistency + paired ground-truth fixed-point alignment) and
**adaptive noise-emphasized sampling** that concentrates supervision near the high-noise
endpoint used at inference. At test time each component is restored in a single forward pass
and the result is reconstructed as `Î = R̂ ⊙ L̂`.

![Consist-Retinex architecture](assets/architecture.png)

## Method overview

1. **TDN decomposition** (`model/Diff_TDN`): `(R_l, L_l) = D(I_l)`, `(R_n, L_n) = D(I_n)`.
2. **Reflectance consistency model** `f^R` (`model/Diff_RDA`, Restormer+U-Net hybrid, ~45M).
3. **Illumination consistency model** `f^L` (`model/Diff_IDA`, compact U-Net, ~12M).
4. **Dual objective**: `L_total = λ_consist · L_consist + λ_fixed · L_fixed`
   (`λ_consist = 1.0`, `λ_fixed = 0.3`).
5. **Noise-emphasized sampling**: 95% of fixed-point supervision drawn from
   `[0.95·σ_max, σ_max]`, 5% full-range (`σ_min = 0.002`, `σ_max = 80`, EDM preconditioning).
6. **One-step inference**: `R̂ = f^R(σ_max·ε | R_l)`, `L̂ = f^L(σ_max·ε | L_l)`, `Î = R̂ ⊙ L̂`.

## Repository structure

```
.
├── model/
│   ├── Diff_TDN/       # Stage 1: Retinex Transformer Decomposition Network
│   ├── Diff_RDA/       # Stage 2: reflectance consistency model (train/test)
│   └── Diff_IDA/       # Stage 3: illumination consistency model (train/test)
├── test.py             # integrated multi-stage inference driver
├── hc-n.py             # fuse reflectance & illumination components (Î = R̂ ⊙ L̂)
├── eva.py              # full-reference metrics (PSNR/SSIM/LPIPS/FID/MAE)
├── environment.yaml    # conda environment
└── config/, core/, dataloader/
```

## Environment

```bash
conda env create -f environment.yaml
conda activate diff_retinex_env
```

## Pretrained weights

One-step inference needs the TDN decomposition weights and the two consistency-model
students (`_gen`). Download them from the
[v1.0 release](https://github.com/xujianscut/Consist-Retinex/releases/tag/v1.0):

```bash
bash download_weights.sh      # extracts to ./weights
```

Layout after extraction:

```
weights/
├── tdn/checkpoint_LOL_Diff_TDN.pth         # TDN (LOL / LOL-v1)
├── tdn/checkpoint_lolv2_real_Diff_TDN.pth  # TDN (VE-LOL-L / LOL-v2 real)
├── rda/final_gen.pth                       # reflectance consistency model
└── ida/final_gen.pth                       # illumination consistency model
```

Point each test config's `resume_state` at the corresponding checkpoint, e.g.
`"resume_state": "weights/rda/final_gen.pth"` for `test_rda.py` and
`"weights/ida/final_gen.pth"` for `test_ida.py`. Only the `_gen` (student) weights are
required; the EMA target is copied from the student automatically when absent.

## Datasets

Paired training/testing on **LOL** and **VE-LOL-L**; unpaired evaluation on **DICM** and **VV**.
Organize each split as `low/` and `high/` folders. The consistency models are trained on
TDN-decomposed component maps produced in Stage 1 (see `model/Diff_TDN/train_decom.py`).

## Training (three stages)

```bash
# Stage 1 — TDN decomposition
cd model/Diff_TDN && python train_decom.py

# Stage 2 — reflectance consistency model
cd model/Diff_RDA && python train_rda.py -c config/Consistency_RDA.json

# Stage 3 — illumination consistency model
cd model/Diff_IDA && python train_ida.py -c config/Consistency_IDA.json
```

## One-step inference & evaluation

Ready-to-use configs are provided under `model/Diff_RDA/config/inference_{lol,velol}.json` and
`model/Diff_IDA/config/inference_{lol,velol}.json`. They point `resume_state` at the downloaded
`weights/` and write outputs to `outputs/`. Example for **LOL**:

```bash
# 1) restore reflectance (one step)
cd model/Diff_RDA && python test_rda.py -c config/inference_lol.json && cd ../..

# 2) restore illumination (one step)
cd model/Diff_IDA && python test_ida.py -c config/inference_lol.json && cd ../..

# 3) fuse components  Î = R̂ ⊙ L̂
python hc-n.py \
  --rda_dir outputs/lol/rda/results \
  --ida_dir outputs/lol/ida/results \
  --output_dir outputs/lol/fused \
  --gt_dir <normal-light GT dir>

# 4) full-reference metrics
python eva.py --results_dir outputs/lol/fused --gt_dir <normal-light GT dir>
```

For **VE-LOL-L**, swap `inference_lol.json` → `inference_velol.json` (component data
`dataset/LOL_L/test`) and evaluate against the VE-LOL-L normal-light images. Metrics are
computed **without** GT-mean adjustment (add `--use_gtmeans` to `hc-n.py` only if you want the
brightness-normalized variant). `eva.py` pairs results and ground truth by sorted order.

## Reproduced results (one-step)

| Dataset  | PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ | MAE↓ |
|----------|:-----:|:-----:|:------:|:----:|:----:|
| LOL      | 21.82 | 0.819 | 0.125 | 62.8 | 0.087 |
| VE-LOL-L | 25.94 | 0.878 | 0.105 | 44.0 | 0.048 |

Numbers are from a clean end-to-end run of the pipeline above and match the paper's Table 1 to
within stochastic-sampling noise (perceptual metrics LPIPS/FID essentially exact).

## Acknowledgement

This codebase builds on [Diff-Retinex](https://github.com/XunpengYi/Diff-Retinex)
(Yi et al., ICCV 2023) and reuses its TDN decomposition and Retinex pipeline. The original
code is released under the MIT License (see `LICENSE`).

## Citation

If you find this work useful, please cite:

```bibtex
@article{xu2025consist,
  title={Consist-Retinex: One-Step Noise-Emphasized Consistency Training Accelerates High-Quality Retinex Enhancement},
  author={Xu, Jian and Chen, Wei and Li, Shigui and Zeng, Delu and Paisley, John and Zhao, Qibin},
  journal={arXiv preprint arXiv:2512.08982},
  year={2025}
}
```
