import contextlib
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import torch
from continuum.dataset_scripts.tiny_imagenet_data import prepare_cache, load_cache
from scripts import prepare_tiny_imagenet as preparation


class TinyImageNetTests(unittest.TestCase):
    def create_raw(self, root):
        root.mkdir()
        (root / 'wnids.txt').write_text('n00000002\nn00000001\n')
        for name in ('n00000002', 'n00000001'):
            images = root / 'train' / name / 'images'
            images.mkdir(parents=True)
            for index in range(2):
                image = (Image.new('RGB', (64, 64), (255, 0, 0))
                         if name.endswith('1') else Image.new('L', (64, 64), 127))
                image.save(images / f'{index}.PNG')
        (root / 'val/images').mkdir(parents=True)
        Image.new('RGB', (64, 64), (0, 0, 255)).save(root / 'val/images/b.png')
        Image.new('L', (64, 64), 63).save(root / 'val/images/a.png')
        (root / 'val/val_annotations.txt').write_text(
            'a.png\tn00000002\t0\t0\t64\t64\nb.png\tn00000001\t0\t0\t64\t64\n')

    def test_rgb_uint8_split_labels_and_cache_only_reload(self):
        with TemporaryDirectory() as folder:
            root, cache = Path(folder) / 'raw', Path(folder) / 'cache'
            self.create_raw(root)
            kwargs = dict(num_classes=2, train_per_class=2, val_per_class=1)
            prepare_cache(root, cache, **kwargs)
            arrays, metadata = load_cache(cache, **kwargs)
            images, labels = arrays['train']
            self.assertIsInstance(images, np.memmap)
            self.assertEqual(images.dtype, np.uint8)
            self.assertEqual(labels.tolist(), [0, 0, 1, 1])
            self.assertEqual(images[0, 0, 0].tolist(), [255, 0, 0])
            self.assertEqual(images[2, 0, 0].tolist(), [127, 127, 127])
            self.assertEqual(arrays['val'][1].tolist(), [1, 0])
            self.assertEqual(arrays['val'][0][1, 0, 0].tolist(), [0, 0, 255])
            self.assertEqual(metadata['evaluation_split'], 'official_val')
            self.assertEqual(prepare_cache(Path(folder) / 'missing', cache, **kwargs), metadata)

    def test_incomplete_source_is_rejected_without_publishing_cache(self):
        with TemporaryDirectory() as folder:
            root, cache = Path(folder) / 'raw', Path(folder) / 'cache'
            self.create_raw(root)
            (root / 'train/n00000001/images/0.PNG').unlink()
            with self.assertRaisesRegex(ValueError, 'training images'):
                prepare_cache(root, cache, num_classes=2, train_per_class=2, val_per_class=1)
            self.assertFalse((cache / 'metadata.json').exists())

    def test_official_archive_checksum_and_extraction_validation(self):
        with TemporaryDirectory() as folder:
            archive, root = Path(folder) / 'data.zip', Path(folder) / 'raw'
            with zipfile.ZipFile(archive, 'w') as output:
                output.writestr('tiny-imagenet-200/wnids.txt', 'n00000001\n')
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                preparation.verified_archive(archive)
            with patch.object(preparation, 'MD5', hashlib.md5(archive.read_bytes()).hexdigest()):
                preparation.download_and_extract(root, archive)
            self.assertTrue((root / 'wnids.txt').exists())
            with zipfile.ZipFile(archive, 'w') as output:
                output.writestr('tiny-imagenet-200/../escaped.txt', 'invalid')
            with patch.object(preparation, 'MD5', hashlib.md5(archive.read_bytes()).hexdigest()):
                with self.assertRaisesRegex(ValueError, 'Unexpected archive'):
                    preparation.download_and_extract(root, archive)
            self.assertFalse((Path(folder) / 'escaped.txt').exists())

    def test_twenty_disjoint_tasks_and_dler_model_shapes(self):
        # Synthetic data tests the actual task/model pipeline, not dataset availability.
        from utils import name_match
        from continuum.dataset_scripts.TinyImageNet import TinyImageNet
        from continuum.data_utils import dataset_transform
        from utils.setup_elements import setup_architecture, transforms_match
        self.assertIs(name_match.data_objects['tiny_imagenet'], TinyImageNet)
        self.assertIs(name_match.data_objects['tinyimagenet'], TinyImageNet)
        params = SimpleNamespace(num_tasks=20, num_runs=1, fix_order=False,
                                 data='tinyimagenet', agent='DLER')
        def synthetic_load(dataset):
            dataset.train_data = np.full((400, 64, 64, 3), 255, dtype=np.uint8)
            dataset.train_label = np.repeat(np.arange(200), 2)
            dataset.test_data = np.full((200, 64, 64, 3), 127, dtype=np.uint8)
            dataset.test_label = np.arange(200)
        with patch.object(TinyImageNet, 'download_load', synthetic_load):
            dataset = TinyImageNet('nc', params)
        np.random.seed(2026)
        with contextlib.redirect_stdout(io.StringIO()):
            dataset.new_run()
        self.assertEqual(len(dataset.task_labels), 20)
        self.assertEqual(sorted(c for group in dataset.task_labels for c in group), list(range(200)))
        for task in range(20):
            x, y, labels = dataset.new_task(task)
            self.assertEqual(len(labels), 10)
            self.assertEqual(len(y), 20)
            self.assertEqual(len(dataset.test_set[task][1]), 10)
            self.assertEqual(set(y), set(labels))
        tensor, _ = dataset_transform(x, y, transform=transforms_match[params.data])[0]
        self.assertEqual(tuple(tensor.shape), (3, 64, 64))
        self.assertEqual(float(tensor.max()), 1)
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            model = setup_architecture(params).eval()
            with torch.no_grad():
                cos, dot, features = model.cheat_forward(tensor.unsqueeze(0))
            self.assertEqual(tuple(cos.shape), (1, 200))
            self.assertEqual(tuple(dot.shape), (1, 200))
            self.assertEqual(tuple(features.shape), (1, 640))
        finally:
            torch.set_num_threads(old_threads)


if __name__ == '__main__':
    unittest.main()
