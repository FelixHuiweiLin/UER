# DLER: Dual-logits Experience Replay for Online Continual Learning

Implementation of **Dual-logits Experience Replay (DLER)** and **Unbias Experience Replay (UER)** for online class-incremental continual learning.

The framework is based on [online-continual-learning](https://github.com/RaptorMai/online-continual-learning). This README follows the layout of the [PCR repository](https://github.com/FelixHuiweiLin/PCR/blob/main/README.md).

## Requirements

Install the project dependencies from [requirements.txt](requirements.txt) in a compatible Python environment:

```shell
pip install -r requirements.txt
```

The requirements file contains the original framework's pinned dependencies. For the existing local setup, activate the prepared environment with `conda activate online_cl`.

## Data Preparation

The DLER paper uses CIFAR-100, Mini-ImageNet, and Tiny-ImageNet. CIFAR-10 is used only for UER.

- CIFAR-10 and CIFAR-100 are downloaded automatically during the first run.
- Mini-ImageNet: download the dataset from [Kaggle](https://www.kaggle.com/whitemoon/miniimagenet) and place the following cache files in `datasets/mini_imagenet/`:

  ```text
  datasets/mini_imagenet/
  ├── mini-imagenet-cache-train.pkl
  ├── mini-imagenet-cache-val.pkl
  └── mini-imagenet-cache-test.pkl
  ```

### Tiny-ImageNet

Tiny-ImageNet contains 200 classes of 64×64 RGB images. This implementation uses the official training split (500 images per class) for training and the labeled validation split (50 images per class) for evaluation. The class-incremental protocol has 20 disjoint tasks of 10 classes each; use `--num_tasks 20`.

From the repository root, download the official archive, verify its checksum, extract it, and generate NumPy caches:

```shell
python scripts/prepare_tiny_imagenet.py --download
```

Alternatively, extract an existing `tiny-imagenet-200.zip` into `datasets/` yourself and prepare the cache without downloading:

```shell
python scripts/prepare_tiny_imagenet.py
```

The expected raw dataset layout is:

```text
datasets/tiny-imagenet-200/
├── wnids.txt
├── train/
│   └── <wnid>/images/*.JPEG
└── val/
    ├── images/*.JPEG
    └── val_annotations.txt
```

The preparation script converts images to RGB and creates these reusable cache files:

```text
datasets/tiny_imagenet/
├── metadata.json
├── train_images.npy
├── train_labels.npy
├── val_images.npy
└── val_labels.npy
```

For an existing dataset stored elsewhere, specify the raw and cache directories:

```shell
python scripts/prepare_tiny_imagenet.py --raw-root /path/to/tiny-imagenet-200 --cache-root /path/to/tiny_imagenet_cache
```

Then append `--tiny_imagenet_cache /path/to/tiny_imagenet_cache` to the training command. You can also pass `--tiny_imagenet_root /path/to/tiny-imagenet-200` to training to build a missing cache from existing raw images. A complete, valid cache can be used without the raw images. Training does not download the dataset automatically.

Both `--data tiny_imagenet` and `--data tinyimagenet` are accepted.

Run the commands below from the repository root.

## DLER

DLER is implemented in [agents/dler.py](agents/dler.py). It uses a shared classifier to produce cosine and dot-product logits, combines their cross-entropy losses, and adds supervised contrastive learning with `--uer_scale 0.5`.

**Dual-logits memory update (DLMU)** is implemented in [utils/buffer/dlmu_update.py](utils/buffer/dlmu_update.py). It rescores stored and incoming samples using `max(P_dot(y) - P_cos(y), 0)` and retains high-scoring samples within class-balanced memory quotas.

### CIFAR-100

```shell
python general_main.py --num_runs 10 --seed 2026 --data cifar100 --cl_type nc --num_tasks 10 --agent DLER --retrieve random --update DLMU --mem_size 1000 --uer_alpha 1.0 --uer_beta 0.3 --uer_scale 0.5
```

### Tiny-ImageNet

Example configuration with 20 tasks and memory size 1000. Prepare the dataset as described above before running.

```shell
python general_main.py --num_runs 10 --seed 2026 --data tiny_imagenet --cl_type nc --num_tasks 20 --agent DLER --retrieve random --update DLMU --mem_size 1000 --uer_alpha 1.0 --uer_beta 0.3 --uer_scale 0.5
```

### Mini-ImageNet

```shell
python general_main.py --num_runs 10 --seed 2026 --data mini_imagenet --cl_type nc --num_tasks 10 --agent DLER --retrieve random --update DLMU --mem_size 1000 --uer_alpha 1.0 --uer_beta 0.3 --uer_scale 0.5
```

## UER

UER is implemented as a separate agent in [agents/uer.py](agents/uer.py). It uses the same dual-logits training objective with reservoir memory updates and no supervised contrastive loss. Selecting `--agent UER` defaults to and requires `--update random --uer_scale 0`.

### CIFAR-100

```shell
python general_main.py --num_runs 10 --seed 2026 --data cifar100 --cl_type nc --num_tasks 10 --agent UER --retrieve random --update random --mem_size 1000 --uer_alpha 1.0 --uer_beta 0.3 --uer_scale 0
```

### CIFAR-10

```shell
python general_main.py --num_runs 10 --seed 2026 --data cifar10 --cl_type nc --num_tasks 5 --agent UER --retrieve random --update random --mem_size 200 --uer_alpha 1.0 --uer_beta 0.3 --uer_scale 0
```

### Mini-ImageNet

```shell
python general_main.py --num_runs 10 --seed 2026 --data mini_imagenet --cl_type nc --num_tasks 10 --agent UER --retrieve random --update random --mem_size 1000 --uer_alpha 1.0 --uer_beta 0.3 --uer_scale 0
```

## Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--uer_alpha` | Cosine CE weight for current samples; dot CE weight is `1-alpha`. | `1.0` |
| `--uer_beta` | Dot CE weight for replay samples; cosine CE weight is `1-beta`. | `0.3` |
| `--uer_scale` | Supervised contrastive loss weight. | DLER: `0.5`; UER: `0` |
| `--update` | Memory update method. | DLER: `DLMU`; UER: `random` |
| `--mem_size` | Total memory capacity. | `1000` |
| `--mem_per_class` | Optional per-class capacity limit for DLMU. | No additional limit |
| `--num_runs` | Number of experiment runs. | `10` |

The examples use the same seed and memory capacity for both methods on their shared datasets, CIFAR-100 and Mini-ImageNet. Set `--num_runs 10` for ten runs. The backbone is a reduced ResNet18 with `nf=20`.

See [general_main.py](general_main.py) or run `python general_main.py --help` for all options. 
