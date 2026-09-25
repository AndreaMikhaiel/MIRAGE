# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Importing this package registers MIRAGE's classes in OpenPCDet's registries.
# Nothing in pcdet is modified; the registries are plain dicts meant to be
# extended.

from pcdet.datasets import __all__ as dataset_registry
from pcdet.models import dense_heads, detectors
 
from .datasets.paired_kitti_dataset import PairedKittiDataset
from .models.anchor_head_kd import AnchorHeadSingleKD
from .models.pointpillar_kd import PointPillarKD
 
dataset_registry['PairedKittiDataset'] = PairedKittiDataset
detectors.__all__['PointPillarKD'] = PointPillarKD
dense_heads.__all__['AnchorHeadSingleKD'] = AnchorHeadSingleKD
 
__all__ = ['PairedKittiDataset', 'PointPillarKD', 'AnchorHeadSingleKD']