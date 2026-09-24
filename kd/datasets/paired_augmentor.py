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


POINTWISE_AUGMENTATIONS = {
    'random_world_flip',
    'random_world_rotation',
    'random_world_scaling',
    'random_world_translation',
}


def _augmentor_name(aug):
    if isinstance(aug, partial):
        return aug.func.__name__
    return getattr(aug, '__name__', type(aug).__name__)


class PairedDataAugmentor(DataAugmentor):
    """
    Applies one identical augmentation to both clouds of a paired sample.
    """

    def __init__(self, root_path, augmentor_configs, class_names, logger=None):
        super().__init__(root_path, augmentor_configs, class_names, logger)
        self._reject_unsupported()

    def _reject_unsupported(self):
        for aug in self.data_augmentor_queue:
            if isinstance(aug, DataBaseSampler):
                raise NotImplementedError(
                    "gt_sampling is not supported by PairedDataAugmentor yet.\n"
                )

            name = _augmentor_name(aug)
            if name not in POINTWISE_AUGMENTATIONS:
                raise NotImplementedError(
                    f"'{name}' is not a per-point transform\n"
                    f"Supported: {sorted(POINTWISE_AUGMENTATIONS)}."
                )

    def forward(self, data_dict):
        """
        Expects both 'points' (student) and 'points_tea' (teacher) and returns
        both, augmented identically. gt_boxes is transformed once, by the
        parent implementation.
        """
        if 'points_tea' not in data_dict:
            return super().forward(data_dict)

        points = data_dict['points']
        points_tea = data_dict.pop('points_tea')

        assert points.shape[1] == points_tea.shape[1], (
            f"the two clouds must have the same number of features per point, "
            f"got {points.shape[1]} and {points_tea.shape[1]}"
        )

        n_student = points.shape[0]
        data_dict['points'] = np.concatenate([points, points_tea], axis=0)

        data_dict = super().forward(data_dict)

        stacked = data_dict['points']
        assert stacked.shape[0] == n_student + points_tea.shape[0], (
            "an augmentation changed the point count; the split index is no longer "
            "valid. Check _reject_unsupported()."
        )

        data_dict['points'] = stacked[:n_student]
        data_dict['points_tea'] = stacked[n_student:]

        return data_dict