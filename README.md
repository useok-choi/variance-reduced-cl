# Towards Efficient Consistency Models via Variance-Reduced Distillation

**Useok Choi, Seungjoon Lee, MyeongAh Cho**  
Kyung Hee University

*IEEE Transactions on Neural Networks and Learning Systems (TNNLS)*

[Project page](https://useok-choi.github.io/variance-reduced-cl/) · [Paper (arXiv)](https://arxiv.org/abs/2612.47028)

![vrCL overview](assets/overview.webp)

Official PyTorch implementation of **vrCL** (Variance-Reduced Consistency Learning). vrCL trains consistency models with
the stability of consistency distillation at the cost of consistency training: no teacher is evaluated during training.

## Overview

A consistency model is trained by asking two points of the same trajectory, $`\mathbf{x}_t`$ and a less noisy
$`\mathbf{x}_r`$, to map to the same endpoint. Consistency distillation obtains $`\mathbf{x}_r`$ from a pretrained
teacher, which is stable but costs a teacher call every iteration. Consistency training uses the one-sample estimate
$`\mathbf{x}_r = \mathbf{x}_0 + r\,\boldsymbol{\epsilon}`$, which is free but has high variance.

**Student-guided reference.** vrCL builds a low-variance reference from the student's own prediction, which the
consistency loss computes anyway:

```math
\mathbf{x}_r^{\theta} = \frac{r}{t}\,\mathbf{x}_t + \Big(1 - \frac{r}{t}\Big)\, f_\theta(\mathbf{x}_t, t).
```

**From stable to unbiased.** The two references are mixed, and the weight moves to the unbiased one during training
($`k`$: iteration, $`K`$: total iterations):

```math
\hat{\mathbf{x}}_r^{\theta} = \beta(k)\,\mathbf{x}_r + \big(1 - \beta(k)\big)\,\mathbf{x}_r^{\theta},
\qquad \beta(k) = \tanh\!\Big(s \cdot \Big\lfloor \frac{k}{K/n} \Big\rfloor\Big).
```

Two inexpensive additions complete the method: the unbiased estimate is stabilized with the other samples of the
minibatch as references, and the convolutional layers of the pretrained backbone are frozen.

## Results

CIFAR-10, FID (lower is better), against the [ECT](https://github.com/locuslab/ect) baseline at the same training budget.

| Iterations | ECT 1-step | **vrCL 1-step** | ECT 2-step | **vrCL 2-step** |
|:--|:--:|:--:|:--:|:--:|
| 100k | 4.54 | **3.16** | 2.20 | **2.02** |
| 200k | 3.86 | **3.06** | 2.15 | **2.01** |
| 400k | 3.60 | **2.96** | 2.11 | **2.01** |

<p align="center"><img src="assets/cifar10_samples.webp" width="420" alt="One-step CIFAR-10 samples from vrCL"></p>
<p align="center"><em>One-step samples on CIFAR-10 (FID 3.16, 100k iterations).</em></p>

## Getting started

**Environment**

```bash
conda env create -f env.yml
conda activate ect
```

**Data.** Prepare CIFAR-10 in EDM's dataset format as `datasets/cifar10-32x32.zip`; see
[EDM: Preparing datasets](https://github.com/NVlabs/edm?tab=readme-ov-file#preparing-datasets).

**Training.** `cm_run.sh` starts from the pretrained EDM checkpoint for CIFAR-10. Arguments after the GPU count and port
are passed to `ct_train.py`; add the vrCL flags to train vrCL rather than the ECT baseline:

```bash
bash cm_run.sh <NGPUs> <PORT> --vrct --stf --conv
```

| Flag | Meaning |
|:--|:--|
| `--vrct` | Use the vrCL loss (student-guided reference with the $`\beta`$ schedule) |
| `-s` | Growth rate $`s`$ of $`\beta`$ (default `0.5`) |
| `--stf` | Stabilize the unbiased estimate with minibatch references |
| `--conv` | Freeze the convolutional layers (also `--qkv`, `--skip`) |

**Evaluation**

```bash
bash cm_eval.sh <NGPUs> <PORT> --resume <CKPT_PATH>
```

## Citation

```bibtex
@article{choi2026vrcl,
  title   = {Towards Efficient Consistency Models via Variance-Reduced Distillation},
  author  = {Choi, Useok and Lee, Seungjoon and Cho, MyeongAh},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year    = {2026}
}
```

## Acknowledgements and license

This code builds on [ECT](https://github.com/locuslab/ect) and [EDM](https://github.com/NVlabs/edm). Files derived from
EDM (`dnnlib/`, `torch_utils/`, `training/networks.py` and others carrying the NVIDIA header) are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as stated in their headers, and so is this
repository as a whole; see [LICENSE](LICENSE).
