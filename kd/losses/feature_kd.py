# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# The feature-KD head: composes the pluggable pieces in components.py into a
# loss the detector can add to its own.

import torch
import torch.nn as nn

from kd.datasets.density import density_weight, WEIGHT_MODES
from .components import COMPARISONS, ERROR_FNS, REGION_SELECTORS, resample_map


class FeatureKDHead(nn.Module):
    """
    Config (cfg.MODEL.KD_LOSS, injected from cfg.KD_LOSS by process_kd_config):

        KD_LOSS:
            ENABLED: True
            FEATURE_LOSS:
                -   NAME:                     # label for the logs
                    FEATURE:                  # or spatial_features (PFE)
                    REGION:                   # whole | gt
                    WEIGHT:                   # uniform | log | linear | bounded
                    COMPARISON:               # direct | (dgcnn)
                    ERROR:                    # MSELoss | SmoothL1Loss | L1Loss | CosineLoss
                    COEF:                     # hyperparameter - kd loss weight
                    MARGIN:                   # region gt only
                    DGCNN:                    # comparison dgcnn only, see dgcnn.py

    FEATURE_LOSS is a list, so several taps can run at once (PFE and BFE
    together). Each entry is one cell of the configuration space in the
    testing plan.
    """

    def __init__(self, model_cfg, dataset, feature_channels=None):
        super().__init__()
        self.model_cfg = model_cfg
        self.point_cloud_range = dataset.point_cloud_range
        self.feature_channels = dict(feature_channels or {})
 
        kd_loss_cfg = model_cfg.KD_LOSS
        self.entries = list(kd_loss_cfg.get('FEATURE_LOSS', []) or [])
        for entry in self.entries:
            self._validate(entry)
 
        self.comparisons = nn.ModuleDict()
        for i, entry in enumerate(self.entries):
            factory = COMPARISONS[entry.COMPARISON]
            if isinstance(factory, type) and issubclass(factory, nn.Module):
                self.comparisons[str(i)] = factory(
                    entry,
                    in_channels=self._in_channels(entry),
                    point_cloud_range=self.point_cloud_range,
                )
 
    def _in_channels(self, entry):
        """Channel count of the tensor this entry compares, or None if unknown."""
        explicit = (entry.get('DGCNN', None) or {}).get('IN_CHANNELS', None)
        if explicit is not None:
            return int(explicit)
        return self.feature_channels.get(entry.FEATURE, None)

    @staticmethod
    def _validate(entry):
        for key in ('FEATURE', 'REGION', 'WEIGHT', 'COMPARISON'):
            if key not in entry:
                raise ValueError(f"FEATURE_LOSS entry is missing '{key}': {dict(entry)}")

        checks = [
            ('REGION', entry.REGION, REGION_SELECTORS),
            ('COMPARISON', entry.COMPARISON, COMPARISONS),
            ('ERROR', entry.get('ERROR', 'MSELoss'), ERROR_FNS),
        ]
        for label, value, registry in checks:
            if value not in registry:
                raise ValueError(
                    f"unknown {label} '{value}'. Registered: {sorted(registry)}"
                )
        if entry.WEIGHT not in WEIGHT_MODES:
            raise ValueError(
                f"unknown WEIGHT '{entry.WEIGHT}'. Available: {sorted(WEIGHT_MODES)}"
            )

    def get_kd_loss(self, batch_dict, tb_dict, disp_dict):
        total = None
 
        for index, entry in enumerate(self.entries):
            loss = self._one_tap(batch_dict, entry, index)
            coef = float(entry.get('COEF', 1.0))
            contribution = coef * loss
 
            label = entry.get('NAME', entry.FEATURE)
            tb_dict[f'kd_{label}'] = float(loss.detach())
            total = contribution if total is None else total + contribution
 
        if total is None:
            device = batch_dict['gt_boxes'].device
            total = torch.zeros((), device=device)
 
        tb_dict['kd_loss'] = float(total.detach())
        disp_dict['kd'] = '{:.3f}'.format(float(total.detach()))
        return total, tb_dict, disp_dict
 
    def _one_tap(self, batch_dict, entry, index=None):
        name = entry.FEATURE
        feat_stu = batch_dict.get(name, None)
        feat_tea = batch_dict.get(name + '_tea', None)
 
        if feat_stu is None:
            raise KeyError(
                f"the student produced no '{name}'. Available BEV tensors: "
                f"{sorted(k for k, v in batch_dict.items() if torch.is_tensor(v) and v.dim() == 4)}"
            )
        if feat_tea is None:
            raise KeyError(
                f"the teacher's '{name}_tea' is missing. Add '{name}' to "
                f"KD.TEACHER_FEATURES so kd_forward harvests it."
            )
        if feat_stu.shape != feat_tea.shape:
            raise ValueError(
                f"'{name}': student {tuple(feat_stu.shape)} vs teacher "
                f"{tuple(feat_tea.shape)}. MIRAGE assumes identical "
                f"architectures, so no alignment step exists."
            )
 
        shape = tuple(feat_stu.shape[-2:])
 
        region = REGION_SELECTORS[entry.REGION](
            batch_dict, shape, entry, point_cloud_range=self.point_cloud_range
        )
        weight = self._density_weight(batch_dict, shape, entry.WEIGHT)
 
        comparison = self.comparison_for(entry, index)
        return comparison(feat_stu, feat_tea, region * weight, batch_dict, entry)

    def comparison_for(self, entry, index=None):
        if index is not None and str(index) in self.comparisons:
            return self.comparisons[str(index)]
 
        factory = COMPARISONS[entry.COMPARISON]
        if not (isinstance(factory, type) and issubclass(factory, nn.Module)):
            return factory
 
        for module in self.comparisons.values():
            if type(module) is factory:
                return module
        raise ValueError(
            f"COMPARISON '{entry.COMPARISON}' carries parameters and is not among "
            f"the configured FEATURE_LOSS entries, so there is no trained instance "
            f"to probe with."
        )

    def _density_weight(self, batch_dict, shape, mode):
        """
        Per-cell weight from the two point counts, brought to the feature map's
        resolution (The counts come from the raw clouds, not from voxel_num_points).
        """
        if mode == 'uniform':
            batch_size = batch_dict['gt_boxes'].shape[0]
            return torch.ones(batch_size, *shape, device=batch_dict['gt_boxes'].device)

        count_stu = batch_dict.get('bev_count', None)
        count_tea = batch_dict.get('bev_count_tea', None)
        if count_stu is None or count_tea is None:
            raise KeyError(
                f"WEIGHT '{mode}' needs the per-cell counts, which are absent. "
                f"Set DATA_CONFIG.DENSITY_MAP.ENABLED: True."
            )

        return density_weight(
            resample_map(count_stu, shape),
            resample_map(count_tea, shape),
            mode=mode,
        )
