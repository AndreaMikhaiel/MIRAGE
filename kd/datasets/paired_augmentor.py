# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Builds on OpenPCDet (https://github.com/open-mmlab/OpenPCDet), Apache 2.0.
# No OpenPCDet source file is modified: DataAugmentor is subclassed and only
# forward() is overridden.

from functools import partial

import numpy as np

from pcdet.datasets.augmentor.data_augmentor import DataAugmentor
from pcdet.datasets.augmentor.database_sampler import DataBaseSampler
 
from .paired_db_sampler import PairedDataBaseSampler


POINTWISE_AUGMENTATIONS = {
    'random_world_flip',
    'random_world_rotation',
    'random_world_scaling',
    'random_world_translation',
}
TEACHER_ONLY_AUGMENTATIONS = {'random_box_subsample'}


def _augmentor_name(aug):
    if isinstance(aug, partial):
        return aug.func.__name__
    return getattr(aug, '__name__', type(aug).__name__)


class PairedDataAugmentor(DataAugmentor):
    """
    Applies one identical augmentation to both clouds of a paired sample.
    """

    def __init__(self, root_path, root_path_tea, augmentor_configs, class_names, logger=None):
        self.root_path_tea = root_path_tea
        super().__init__(root_path, augmentor_configs, class_names, logger)
        self._split_queue()

    def gt_sampling(self, config=None):
        return PairedDataBaseSampler(
            root_path=self.root_path,
            root_path_tea=self.root_path_tea,
            sampler_cfg=config,
            class_names=self.class_names,
            logger=self.logger,
        )
 
    def disable_augmentation(self, augmentor_configs):
        # Called by the last-epochs hook; it rebuilds the queue from scratch.
        super().disable_augmentation(augmentor_configs)
        self._split_queue()
 
    def _split_queue(self):
        self._sampler_queue, self._pointwise_queue, self._teacher_queue = [], [], []
        for aug in self.data_augmentor_queue:
            if isinstance(aug, PairedDataBaseSampler):
                self._sampler_queue.append(aug)
                continue
            if isinstance(aug, DataBaseSampler):
                raise AssertionError(
                    'a stock DataBaseSampler reached the paired queue; it would paste '
                    'objects into the student cloud only.'
                )
 
            name = _augmentor_name(aug)
            if name in TEACHER_ONLY_AUGMENTATIONS:
                self._teacher_queue.append(aug)
                continue
            if name not in POINTWISE_AUGMENTATIONS:
                raise NotImplementedError(
                    f"'{name}' is not a per-point transform, so stacking the two "
                    f"clouds would not keep them synchronised.\n"
                    f"Supported: gt_sampling and {sorted(POINTWISE_AUGMENTATIONS)}."
                )
            self._pointwise_queue.append(aug)
 
    def _run(self, queue, data_dict):
        """Runs one sub-queue through the parent forward, tail included."""
        saved = self.data_augmentor_queue
        self.data_augmentor_queue = queue
        try:
            return super().forward(data_dict)
        finally:
            self.data_augmentor_queue = saved

    def forward(self, data_dict):
        """
        Expects both 'points' (student) and 'points_tea' (teacher) and returns
        both, augmented identically. gt_boxes is transformed once, by the
        parent implementation.
        """
        if 'points_tea' not in data_dict:
            if self._sampler_queue:
                raise RuntimeError(
                    'the paired augmentor was handed a single cloud while gt_sampling '
                    'is active; the sampler needs both branches.'
                )
            return self._run(self._pointwise_queue, data_dict)

        if self._sampler_queue:
            data_dict = self._run(self._sampler_queue, data_dict)

        points = data_dict['points']
        points_tea = data_dict.pop('points_tea')

        assert points.shape[1] == points_tea.shape[1], (
            f"the two clouds must have the same number of features per point, "
            f"got {points.shape[1]} and {points_tea.shape[1]}"
        )

        n_student = points.shape[0]
        data_dict['points'] = np.concatenate([points, points_tea], axis=0)

        data_dict = self._run(self._pointwise_queue, data_dict)

        stacked = data_dict['points']
        assert stacked.shape[0] == n_student + points_tea.shape[0], (
            "an augmentation changed the point count; the split index is no longer "
            "valid. Check _split_queue()."
        )

        data_dict['points'] = stacked[:n_student]
        data_dict['points_tea'] = stacked[n_student:]

        for aug in self._teacher_queue:
            data_dict = aug(data_dict=data_dict)

        return data_dict