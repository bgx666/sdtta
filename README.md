To use the repository, please set up the environment using Anaconda:

```bash
conda update conda
conda env create -f environment.yml
conda activate tta 
````

## Data Preparation

To run the benchmarks, the corresponding datasets need to be prepared.

* **CIFAR-10-C / CIFAR-100-C**: The data will be automatically downloaded via RobustBench when running the code for the first time.
* **ImageNet-C**: You need to manually download [ImageNet-C](https://zenodo.org/record/2235448#.Yj2RO_co_mF) and the original [ImageNet](https://www.image-net.org/).

**Note**: After downloading ImageNet-C, please update the root directory path in `conf.py`:

```python
_C.DATA_DIR = "./data"  # Change this to your actual data path
```

## Usage

We provide a unified interface to run experiments on CIFAR-10-C, CIFAR-100-C, and ImageNet-C.

### Running Experiments

The general command to run an experiment is:

```bash
python test_time.py --cfg cfgs/<dataset>/<method>.yaml
```

### Examples

**1. CIFAR-10-C**
To run your method on CIFAR-10-C:

```bash
python test_time.py --cfg cfgs/cifar10_c/sdtta.yaml
```

**2. CIFAR-100-C**
To run your method on CIFAR-100-C:

```bash
python test_time.py --cfg cfgs/cifar100_c/sdtta.yaml
```

**3. ImageNet-C**
To run your method on ImageNet-C (Standard setting):

```bash
python test_time.py --cfg cfgs/imagenet_c/sdtta.yaml
```


## Acknowledgements

This codebase is based on the [Online Test-time Adaptation](https://github.com/DauphinL/WACV2024-Universal-Test-time-Adaptation) repository by Robert A. Marsden et al. We thank the authors for their excellent open-source contribution.

We also acknowledge the following libraries and repositories that facilitated this research:

* [RobustBench](https://github.com/RobustBench/robustbench)
* [TENT](https://github.com/DequanWang/tent)
* [CoTTA](https://github.com/qinenergy/cotta)
* [AdaContrast](https://github.com/DianCh/AdaContrast)
* [EATA](https://github.com/mr-eggplant/EATA)
* [RoTTA](https://github.com/BIT-DA/RoTTA)
* [Torchvision](https://pytorch.org/vision/stable/index.html)
* [TIMM](https://github.com/huggingface/pytorch-image-models)
