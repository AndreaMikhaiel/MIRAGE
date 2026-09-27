from .components import (
    COMPARISONS, ERROR_FNS, REGION_SELECTORS,
    register_comparison, register_error, register_region,
)
from . import dgcnn as _dgcnn
from .feature_kd import FeatureKDHead
from .label_kd import LabelKD

__all__ = [
    'FeatureKDHead', 'LabelKD',
    'COMPARISONS', 'ERROR_FNS', 'REGION_SELECTORS',
    'register_comparison', 'register_error', 'register_region',
]