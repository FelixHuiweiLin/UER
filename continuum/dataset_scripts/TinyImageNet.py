"""Tiny ImageNet: official train/val split; 20 tasks of 10 classes."""

from pathlib import Path
from continuum.data_utils import create_task_composition, load_task_with_labels
from continuum.dataset_scripts.dataset_base import DatasetBase
from continuum.non_stationary import construct_ns_multiple_wrapper, test_ns
from .tiny_imagenet_data import (DEFAULT_RAW_ROOT, DEFAULT_CACHE_ROOT,
                                 prepare_cache, load_cache)


class TinyImageNet(DatasetBase):
    def __init__(self, scenario, params):
        tasks = len(params.ns_factor) if scenario == 'ni' else params.num_tasks
        if scenario == 'nc' and tasks != 20:
            raise ValueError('Tiny ImageNet NC requires 20 tasks, each with 10 classes')
        super().__init__('tinyimagenet', scenario, tasks, params.num_runs, params)

    def download_load(self):
        raw = Path(getattr(self.params, 'tiny_imagenet_root', None) or DEFAULT_RAW_ROOT)
        cache = Path(getattr(self.params, 'tiny_imagenet_cache', None) or DEFAULT_CACHE_ROOT)
        prepare_cache(raw, cache)
        arrays, self.cache_metadata = load_cache(cache)
        self.train_data, self.train_label = arrays['train']
        # Official test labels are unavailable; evaluate on labeled validation.
        self.test_data, self.test_label = arrays['val']

    def new_run(self, **kwargs):
        self.setup()
        return self.test_set

    def new_task(self, cur_task, **kwargs):
        if self.scenario == 'ni':
            x_train, y_train = self.train_set[cur_task]
            labels = set(y_train)
        elif self.scenario == 'nc':
            labels = self.task_labels[cur_task]
            x_train, y_train = load_task_with_labels(self.train_data, self.train_label, labels)
        else:
            raise ValueError(f'Unrecognized scenario: {self.scenario}')
        return x_train, y_train, labels

    def setup(self):
        if self.scenario == 'ni':
            self.train_set, self.val_set, self.test_set = construct_ns_multiple_wrapper(
                self.train_data, self.train_label, self.test_data, self.test_label,
                self.task_nums, 64, self.params.val_size, self.params.ns_type,
                self.params.ns_factor, plot=self.params.plot_sample)
        elif self.scenario == 'nc':
            self.task_labels = create_task_composition(
                class_nums=200, num_tasks=20, fixed_order=self.params.fix_order)
            self.test_set = [load_task_with_labels(self.test_data, self.test_label, labels)
                             for labels in self.task_labels]

    def test_plot(self):
        test_ns(self.train_data[:10], self.train_label[:10], self.params.ns_type,
                self.params.ns_factor)
