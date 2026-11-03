"""Portable RGB uint8 caches for the official Tiny ImageNet train/val split."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = PROJECT_ROOT / 'datasets/tiny-imagenet-200'
DEFAULT_CACHE_ROOT = PROJECT_ROOT / 'datasets/tiny_imagenet'


def load_cache(cache_root, num_classes=200, train_per_class=500, val_per_class=50):
    root = Path(cache_root)
    with (root / 'metadata.json').open() as stream:
        metadata = json.load(stream)
    classes = metadata.get('classes', [])
    if (metadata.get('version') != 1 or len(classes) != num_classes
            or classes != sorted(set(classes))
            or metadata.get('evaluation_split') != 'official_val'
            or metadata.get('color_order') != 'RGB'
            or metadata.get('image_dtype') != 'uint8'
            or metadata.get('image_shape') != [64, 64, 3]):
        raise ValueError('Invalid Tiny ImageNet cache metadata')
    arrays = {}
    for split, per_class in (('train', train_per_class), ('val', val_per_class)):
        images = np.load(root / f'{split}_images.npy', mmap_mode='r', allow_pickle=False)
        labels = np.load(root / f'{split}_labels.npy', mmap_mode='r', allow_pickle=False)
        count = num_classes * per_class
        if images.shape != (count, 64, 64, 3) or images.dtype != np.uint8:
            raise ValueError(f'Invalid {split} images: {images.shape}, {images.dtype}')
        if (labels.shape != (count,) or labels.dtype != np.int64
                or np.any(labels < 0) or np.any(labels >= num_classes)
                or not np.all(np.bincount(labels, minlength=num_classes) == per_class)):
            raise ValueError(f'Invalid {split} class labels/counts')
        arrays[split] = (images, labels)
    return arrays, metadata


def prepare_cache(raw_root=DEFAULT_RAW_ROOT, cache_root=DEFAULT_CACHE_ROOT,
                  num_classes=200, train_per_class=500, val_per_class=50):
    """Decode once, preserving canonical splits and consistent class IDs."""
    try:
        _, metadata = load_cache(cache_root, num_classes, train_per_class, val_per_class)
        return metadata
    except (OSError, ValueError):
        pass
    raw, cache = Path(raw_root), Path(cache_root)
    if not (raw / 'wnids.txt').is_file():
        raise FileNotFoundError(f'Tiny ImageNet was not found at {raw}. '
                                'Run: python scripts/prepare_tiny_imagenet.py --download')
    classes = sorted(line.strip() for line in (raw / 'wnids.txt').read_text().splitlines() if line.strip())
    if len(classes) != num_classes or len(set(classes)) != num_classes:
        raise ValueError(f'Expected {num_classes} distinct Tiny ImageNet classes')
    mapping = {name: index for index, name in enumerate(classes)}
    train = []
    for name in classes:
        paths = sorted(p for p in (raw / 'train' / name / 'images').glob('*')
                       if p.suffix.lower() in ('.jpeg', '.jpg', '.png'))
        if len(paths) != train_per_class:
            raise ValueError(f'{name}: expected {train_per_class} training images, found {len(paths)}')
        train.extend((path, mapping[name]) for path in paths)
    val, seen_names = [], set()
    for line in (raw / 'val/val_annotations.txt').read_text().splitlines():
        fields = line.split()
        if len(fields) < 2:
            raise ValueError('Malformed validation annotation')
        filename, name = fields[:2]
        if filename in seen_names or Path(filename).name != filename or name not in mapping:
            raise ValueError(f'Invalid validation annotation: {filename}')
        seen_names.add(filename)
        val.append((raw / 'val/images' / filename, mapping[name]))
    val.sort(key=lambda item: item[0].name)
    counts = np.bincount([label for _, label in val], minlength=num_classes)
    if len(val) != num_classes * val_per_class or not np.all(counts == val_per_class):
        raise ValueError(f'Expected {val_per_class} labeled validation images per class')
    cache.mkdir(parents=True, exist_ok=True)
    metadata = dict(version=1, classes=classes, evaluation_split='official_val',
                    train_count=len(train), val_count=len(val),
                    image_shape=[64, 64, 3], image_dtype='uint8', color_order='RGB')
    with TemporaryDirectory(prefix='.prepare-', dir=cache) as temporary:
        stage = Path(temporary)
        for split, samples in (('train', train), ('val', val)):
            array = np.lib.format.open_memmap(stage / f'{split}_images.npy', mode='w+',
                                             dtype=np.uint8, shape=(len(samples), 64, 64, 3))
            labels = np.empty(len(samples), dtype=np.int64)
            for index, (path, label) in enumerate(samples):
                with Image.open(path) as image:
                    image = image.convert('RGB')
                    if image.size != (64, 64):
                        raise ValueError(f'Expected a 64x64 image: {path}')
                    array[index] = np.asarray(image, dtype=np.uint8)
                labels[index] = label
                if (index + 1) % 10000 == 0:
                    print(f'{split}: decoded {index + 1}/{len(samples)} images', flush=True)
            array.flush()
            del array
            np.save(stage / f'{split}_labels.npy', labels, allow_pickle=False)
        (stage / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        load_cache(stage, num_classes, train_per_class, val_per_class)
        for filename in ('train_images.npy', 'train_labels.npy', 'val_images.npy',
                         'val_labels.npy', 'metadata.json'):
            (stage / filename).replace(cache / filename)
    return metadata
