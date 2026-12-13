# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# KD losses for PointRCNN: stage 1 on the student's points, stage 2 on the
# student's sampled RoIs. Reuses the error registry of components.py.

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import ERROR_FNS, register_error


@register_error('SoftBCELoss')
def error_soft_bce(logit_stu, logit_tea):
    """BCE of the student's logits against the teacher's probabilities."""
    return F.binary_cross_entropy_with_logits(
        logit_stu, torch.sigmoid(logit_tea), reduction='none'
    ).mean(dim=1)


@register_error('QualityFocalLoss')
def error_qfl(logit_stu, logit_tea, beta=2.0):
    """Quality focal loss (Li et al., 2020): BCE against the teacher's
    probabilities scaled by |p_tea - p_stu|^beta; zero at a perfect match."""
    p_tea = torch.sigmoid(logit_tea)
    bce = F.binary_cross_entropy_with_logits(logit_stu, p_tea, reduction='none')
    return ((p_tea - torch.sigmoid(logit_stu)).abs().pow(beta) * bce).sum(dim=1)


# target -> (allowed regions, default region, default error)
POINT_TARGETS = {
    'feature': (('gt', 'fg', 'whole'), 'gt', 'MSELoss'),
    'cls': (('gt', 'fg', 'whole'), 'whole', 'SoftBCELoss'),
    'box': (('fg',), 'fg', 'SmoothL1Loss'),
}
ROI_TARGETS = {
    'feature': (('all', 'fg'), 'all', 'MSELoss'),
    'cls': (('all', 'fg'), 'all', 'SoftBCELoss'),
    'reg': (('fg',), 'fg', 'SmoothL1Loss'),
}


class PointRCNNKDHead(nn.Module):
    """
    Config (cfg.MODEL.KD, injected from cfg.KD by process_kd_config):

        KD:
            POINT_KD:                 # stage 1, teacher queried at the student's points
                -   NAME:             # label for the logs
                    TARGET:           # feature | cls | box
                    REGION:           # gt | fg | whole   (box: fg only)
                    ERROR:            # any ERROR_FNS entry (default per TARGET)
                    COEF:             # kd loss weight, default 1.0
                    MAX_DIST:         # drop student points with no teacher input point
                                      # within this distance (m); default 0.5, <= 0 off
                    TEMPERATURE:      # cls only, default 1.0
            ROI_KD:                   # stage 2, teacher run on the student's sampled RoIs
                -   NAME:
                    TARGET:           # feature | cls | reg
                    REGION:           # all | fg   (reg: fg only; fg = IoU > REG_FG_THRESH)
                    ERROR:
                    COEF:
                    TEMPERATURE:

    Regions on points come from the student's own point-head targets:
    fg = inside a GT box, gt = fg plus the GT_EXTRA_WIDTH band, whole = all.
    Errors are averaged over the region, except QualityFocalLoss (POINT_KD only),
    which is summed and divided by the student's fg points, as point_loss_cls.
    RoIs empty for either branch are always excluded.
    """

    def __init__(self, kd_cfg):
        super().__init__()
        self.point_entries = [self._validate(e, POINT_TARGETS, 'POINT_KD')
                              for e in (kd_cfg.get('POINT_KD', None) or [])]
        self.roi_entries = [self._validate(e, ROI_TARGETS, 'ROI_KD')
                            for e in (kd_cfg.get('ROI_KD', None) or [])]

    @staticmethod
    def _validate(entry, targets, block):
        entry = dict(entry)
        target = entry.get('TARGET', None)
        if target not in targets:
            raise ValueError(f"{block} entry needs TARGET in {sorted(targets)}: {entry}")
        regions, default_region, default_error = targets[target]

        entry.setdefault('REGION', default_region)
        entry.setdefault('ERROR', default_error)
        entry.setdefault('NAME', f'{block.lower()}_{target}')
        entry.setdefault('COEF', 1.0)
        entry.setdefault('TEMPERATURE', 1.0)
        if block == 'POINT_KD':
            entry.setdefault('MAX_DIST', 0.5)
        if entry['ERROR'] == 'QualityFocalLoss' and (block != 'POINT_KD' or float(entry['TEMPERATURE']) != 1.0):
            raise ValueError(f"{block} '{entry['NAME']}': QualityFocalLoss needs POINT_KD and TEMPERATURE 1")

        if entry['REGION'] not in regions:
            raise ValueError(
                f"{block} '{entry['NAME']}': REGION '{entry['REGION']}' is not valid for "
                f"TARGET {target}; allowed {list(regions)}"
            )
        if entry['ERROR'] not in ERROR_FNS:
            raise ValueError(f"unknown ERROR '{entry['ERROR']}'. Registered: {sorted(ERROR_FNS)}")
        return entry

    # ------------------------------------------------------------------ loss

    def get_kd_loss(self, batch_dict, tb_dict, disp_dict):
        stu = batch_dict['kd_student']
        total = None

        if self.point_entries:
            num_fg = (stu['point_cls_labels'].view(-1) > 0).sum().clamp(min=1).float()
        for entry in self.point_entries:
            stu_t, tea_t = self._point_tensors(batch_dict, stu, entry['TARGET'])
            mask = self._point_mask(batch_dict, stu, entry)
            total = self._add(total, entry, stu_t, tea_t, mask, tb_dict, num_fg)

        if self.roi_entries:
            tea_roi = self._teacher_rois(batch_dict, stu)
            valid = ~(stu['roi_empty'] | tea_roi['roi_empty'])
            fg = stu['reg_valid_mask'].view(-1) > 0
            for entry in self.roi_entries:
                key = {'feature': 'shared_features', 'cls': 'rcnn_cls', 'reg': 'rcnn_reg'}[entry['TARGET']]
                mask = valid & fg if entry['REGION'] == 'fg' else valid
                total = self._add(total, entry, stu[key], tea_roi[key], mask, tb_dict)

        if total is None:
            total = batch_dict['point_features'].sum() * 0.0

        tb_dict['kd_loss'] = float(total.detach())
        disp_dict['kd'] = '{:.3f}'.format(float(total.detach()))
        return total, tb_dict, disp_dict

    def _add(self, total, entry, stu_t, tea_t, mask, tb_dict, num_fg=None):
        loss = self.masked_error(stu_t, tea_t, mask, entry, num_fg)
        tb_dict[f"kd_{entry['NAME']}"] = float(loss.detach())
        tb_dict[f"kd_{entry['NAME']}_n"] = int(mask.sum())
        contribution = float(entry['COEF']) * loss
        return contribution if total is None else total + contribution

    @staticmethod
    def masked_error(stu_t, tea_t, mask, entry, num_fg=None):
        """Mean error over the selected rows (QFL: sum / num_fg); zero (graph kept) when none is."""
        if stu_t.shape != tea_t.shape:
            raise ValueError(f"'{entry['NAME']}': student {tuple(stu_t.shape)} vs teacher {tuple(tea_t.shape)}")
        if not bool(mask.any()):
            return stu_t.sum() * 0.0

        s, t = stu_t[mask].float(), tea_t[mask].float()
        scale = 1.0
        if entry['TARGET'] == 'cls' and float(entry['TEMPERATURE']) != 1.0:
            temp = float(entry['TEMPERATURE'])
            s, t, scale = s / temp, t / temp, temp ** 2
        err = ERROR_FNS[entry['ERROR']](s, t)
        if entry['ERROR'] == 'QualityFocalLoss':
            return err.sum() / num_fg * scale
        return err.mean() * scale

    # ------------------------------------------------------------------ stage 1

    @staticmethod
    def _point_tensors(batch_dict, stu, target):
        if target == 'feature':
            return batch_dict['point_features'], batch_dict['point_features_tea']
        if target == 'cls':
            return stu['point_cls_preds'], batch_dict['point_cls_preds_tea']
        return stu['point_box_preds'], batch_dict['point_box_preds_tea']

    @staticmethod
    def _point_mask(batch_dict, stu, entry):
        labels = stu['point_cls_labels'].view(-1)
        region = entry['REGION']
        if region == 'fg':
            mask = labels > 0
        elif region == 'gt':
            mask = labels != 0                      # fg + GT_EXTRA_WIDTH band (-1)
        else:
            mask = torch.ones_like(labels, dtype=torch.bool)

        max_dist = entry.get('MAX_DIST', None)
        if max_dist is not None and float(max_dist) > 0:
            mask = mask & (batch_dict['point_query_dist_tea'] <= float(max_dist))
        return mask

    # ------------------------------------------------------------------ stage 2

    @staticmethod
    def _teacher_rois(batch_dict, stu):
        run = batch_dict.get('roi_kd_teacher', None)
        if run is None:
            raise KeyError("ROI_KD needs 'roi_kd_teacher' in the batch; the teacher did not harvest it.")
        if stu['shared_features'] is None:
            raise KeyError('the student RoI head stored no shared_features; use ROI_HEAD.NAME: PointRCNNHeadKD')
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            return run(stu['rois'].detach())