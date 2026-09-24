# Part of the MIRAGE framework.
# Author: Andrea Mikhaeil, 2026.
#
# Importing this package registers MIRAGE's classes in OpenPCDet's registries.
# Nothing in pcdet is modified; the registries are plain dicts meant to be
# extended.

from pcdet.datasets import __all__ as dataset_registry
from pcdet.models import detectors

from .datasets.paired_kitti_dataset import PairedKittiDataset
from .models.pointpillar_kd import PointPillarKD

dataset_registry['PairedKittiDataset'] = PairedKittiDataset
detectors.__all__['PointPillarKD'] = PointPillarKD

__all__ = ['PairedKittiDataset', 'PointPillarKD']