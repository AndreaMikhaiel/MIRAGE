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

    FEATURE_LOSS is a list, so several taps can run at once (PFE and BFE
    together). Each entry is one cell of the configuration space in the
    testing plan.
    """

    def __init__(self, model_cfg, dataset):
        super().__init__()
        self.model_cfg = model_cfg
        self.point_cloud_range = dataset.point_cloud_range

        kd_loss_cfg = model_cfg.KD_LOSS
        self.entries = list(kd_loss_cfg.get('FEATURE_LOSS', []) or [])
        for entry in self.entries:
            self._validate(entry)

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

        for entry in self.entries:
            loss = self._one_tap(batch_dict, entry)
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

    def _one_tap(self, batch_dict, entry):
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

        return COMPARISONS[entry.COMPARISON](
            feat_stu, feat_tea, region * weight, batch_dict, entry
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
