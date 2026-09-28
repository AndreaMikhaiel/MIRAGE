# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# The feature-KD head: composes the pluggable pieces in components.py into a
# loss the detector can add to its own.

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import COMPARISONS, ERROR_FNS, REGION_SELECTORS, resample_map

WEIGHT_MODES = ('uniform', 'log', 'linear', 'bounded')
PILLAR_FEATURES = ('spatial_features',)
SUPPORT_KERNEL = 5

class FeatureKDHead(nn.Module):
    """
    Config (cfg.MODEL.KD, injected from cfg.KD by process_kd_config):

        KD:
            FEATURE_KD:
                -   NAME:                     # label for the logs
                    FEATURE:                  # or spatial_features (PFE)
                    REGION:                   # whole | gt
                    WEIGHT:                   # uniform | log | linear | bounded
                    COMPARISON:               # direct | (dgcnn)
                    ERROR:                    # MSELoss | SmoothL1Loss | L1Loss | CosineLoss
                    COEF:                     # hyperparameter - kd loss weight
                    MARGIN:                   # region gt only
                    DGCNN:                    # comparison dgcnn only, see dgcnn.py

    FEATURE_KD is a list, so several taps can run at once (PFE and BFE
    together). Each entry is one cell of the configuration space in the
    testing plan.
    """

    def __init__(self, model_cfg, dataset, feature_channels=None):
        super().__init__()
        self.model_cfg = model_cfg
        self.point_cloud_range = dataset.point_cloud_range
        self.feature_channels = dict(feature_channels or {})
 
        kd_cfg = model_cfg.KD
        self.entries = list(kd_cfg.get('FEATURE_KD', []) or [])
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
        self.grid_nx, self.grid_ny = int(dataset.grid_size[0]), int(dataset.grid_size[1])
        self._counts = None
 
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
                raise ValueError(f"FEATURE_KD entry is missing '{key}': {dict(entry)}")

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
        self._counts = None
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
                f"the teacher did not produce '{name}_tea'; check that the FEATURE name exists in the model"
            )
        if feat_stu.shape != feat_tea.shape:
            raise ValueError(
                f"'{name}': student {tuple(feat_stu.shape)} vs teacher "
                f"{tuple(feat_tea.shape)}. MIRAGE assumes identical "
                f"architectures, so no alignment step exists."
            )

        shape = tuple(feat_stu.shape[-2:])
        region = REGION_SELECTORS[entry.REGION](batch_dict, shape, entry, point_cloud_range=self.point_cloud_range)
        weight = self._density_weight(batch_dict, shape, entry.WEIGHT)

        count_stu, count_tea = self._get_counts(batch_dict)
        if name in PILLAR_FEATURES:
            weight = weight * ((count_stu > 0) & (count_tea > 0)).float()
        else:
            occupied = ((count_stu + count_tea) > 0).float()[:, None]
            near = F.max_pool2d(occupied, kernel_size=SUPPORT_KERNEL, stride=1, padding=SUPPORT_KERNEL // 2)[:, 0]
            weight = weight * (resample_map(near, shape) > 0).float()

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
            f"the configured FEATURE_KD entries, so there is no trained instance "
            f"to probe with."
        )

    def _density_weight(self, batch_dict, shape, mode, eps=1.0):
        """
          uniform  1 everywhere
          log      log(r)             r = (tea + eps) / (stu + eps)
          linear   r - 1
          bounded  (r - 1) / (r + 1)  saturates at 1
        """
        if mode == 'uniform':
            return torch.ones(batch_dict['batch_size'], *shape, device=batch_dict['voxel_num_points'].device)

        count_stu, count_tea = (resample_map(c, shape) for c in self._get_counts(batch_dict))
        r = (count_tea + eps) / (count_stu + eps)

        if mode == 'log':
            w = torch.log(r)
        elif mode == 'linear':
            w = r - 1.0
        elif mode == 'bounded':
            w = (r - 1.0) / (r + 1.0)
        else:
            raise ValueError(f"unknown WEIGHT '{mode}', expected one of {WEIGHT_MODES}")

        return w.clamp(min=0.0)

    def _get_counts(self, batch_dict):
        """Points per pillar of both branches, computed once per batch."""
        if self._counts is None:
            b = batch_dict['batch_size']
            self._counts = (
                self._pillar_counts(batch_dict['voxel_coords'], batch_dict['voxel_num_points'], b),
                self._pillar_counts(batch_dict['voxel_coords_tea'], batch_dict['voxel_num_points_tea'], b),
            )
        return self._counts

    def _pillar_counts(self, coords, num_points, batch_size):
        """(B, ny, nx) points per pillar; coords are [batch_idx, z, y, x]."""
        ny, nx = self.grid_ny, self.grid_nx
        flat = (coords[:, 0].long() * ny + coords[:, 2].long()) * nx + coords[:, 3].long()
        out = torch.zeros(batch_size * ny * nx, device=num_points.device)
        out.scatter_add_(0, flat, num_points.float())
        return out.view(batch_size, ny, nx)
