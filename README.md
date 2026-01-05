# Towards Efficient Consistency Models via Variance-Reduced Distillation

This repository provides the PyTorch implementation of vrCL, an efficient training scheme designed for optimizing consistency generative modeling.

## TL;DR

This research introduces a novel technique for training consistency models that combines the stability of Consistency Distillation with the efficiency of Consistency Training.


## Datasets

Prepare the dataset in the EDM's format. See a reference [here](https://github.com/NVlabs/edm?tab=readme-ov-file#preparing-datasets).

## Training
You can run the following command to set up the Python environment through `conda`. 

```bash
conda env create -f env.yml
```

To start training, use the following command:

```bash
bash cm_run.sh <NGPUs> <PORT>
```

For evaluation, run the following command:

```bash
bash cm_eval.sh <NGPUs> <PORT> --resume <CKPT_PATH>
```

## ImageNet training
you can see imagenet training code on imgnet branch
