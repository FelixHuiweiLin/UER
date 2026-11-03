#!/usr/bin/env python3
"""Download, verify and prepare Tiny ImageNet without starting training."""

import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from continuum.dataset_scripts.tiny_imagenet_data import (
    DEFAULT_RAW_ROOT, DEFAULT_CACHE_ROOT, prepare_cache, load_cache)

URL = 'https://cs231n.stanford.edu/tiny-imagenet-200.zip'
MD5 = '90528d7ca1a48142e341f4ef8d21d0de'


def verified_archive(archive):
    digest = hashlib.md5()
    with archive.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != MD5:
        raise ValueError(f'Checksum mismatch for {archive}; expected MD5 {MD5}')


def download_and_extract(raw_root, archive, url=URL):
    raw_root, archive = Path(raw_root).resolve(), Path(archive).resolve()
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(archive.suffix + '.part')
        print(f'Downloading {url}', flush=True)
        with urllib.request.urlopen(url, timeout=30) as source, partial.open('wb') as target:
            while block := source.read(1024 * 1024):
                target.write(block)
        verified_archive(partial)
        partial.replace(archive)
    verified_archive(archive)
    raw_root.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            parts = Path(member.filename).parts
            if not parts or parts[0] != 'tiny-imagenet-200' or '..' in parts:
                raise ValueError(f'Unexpected archive entry: {member.filename}')
            if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError('Symbolic links are not expected in this archive')
        for member in source.infolist():
            destination = raw_root.joinpath(*Path(member.filename).parts[1:])
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as src, destination.open('wb') as dst:
                    while block := src.read(1024 * 1024):
                        dst.write(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument('--cache-root', type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument('--archive', type=Path, default=DEFAULT_RAW_ROOT.parent / 'tiny-imagenet-200.zip')
    parser.add_argument('--url', default=URL, help='Source of the identical checksum-verified archive')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    try:
        _, metadata = load_cache(args.cache_root)
    except (OSError, ValueError):
        try:
            metadata = prepare_cache(args.raw_root, args.cache_root)
        except (OSError, ValueError):
            if not args.download:
                raise
            download_and_extract(args.raw_root, args.archive, args.url)
            metadata = prepare_cache(args.raw_root, args.cache_root)
    print(f'Cache ready: {args.cache_root.resolve()}')
    print(f'Classes: {len(metadata["classes"])}; train: {metadata["train_count"]}; '
          f'evaluation (official val): {metadata["val_count"]}')
    print('Protocol: 20 disjoint tasks; 10 classes, 5000 train and 500 evaluation images per task.')
    print('Run with --data tiny_imagenet --num_tasks 20 (tinyimagenet is also accepted).')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f'Tiny ImageNet preparation failed: {error}', file=sys.stderr)
        sys.exit(1)
