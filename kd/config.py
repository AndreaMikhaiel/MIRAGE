# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Prepares the global config for a KD run.

import copy

from pcdet.config import cfg
from pcdet.config import merge_new_config


def process_kd_config():
    _validate()

    # Only post-processing features can be overridden
    overrides = cfg.get('MODEL_TEACHER', None)
    teacher = copy.deepcopy(cfg.MODEL)
    if overrides:
        extra = set(overrides) - {'POST_PROCESSING'}
        if extra: raise ValueError(f"MODEL_TEACHER may only override POST_PROCESSING, got {sorted(extra)}")
        merge_new_config(teacher, overrides)
    cfg.MODEL_TEACHER = teacher

    cfg.MODEL_TEACHER.IS_TEACHER = True
    cfg.MODEL.IS_TEACHER = False
    cfg.MODEL.KD = copy.deepcopy(cfg.KD)

    # Additional KD infos
    feature_kd = cfg.KD.get('FEATURE_KD', None) or []
    label_kd = cfg.KD.get('LABEL_KD', None)
    teacher_features = [e.FEATURE for e in feature_kd]
    # Point-based KD: the teacher must reach these keys before it can stop
    # (backbone for the point query, point head for the RoI pooling scores).
    if cfg.KD.get('POINT_KD', None):
        teacher_features.append('point_features')
    if cfg.KD.get('ROI_KD', None):
        teacher_features.append('point_cls_scores')
    cfg.KD.TEACHER_FEATURES = list(dict.fromkeys(teacher_features))
    cfg.KD.TEACHER_BOXES = bool(label_kd)
    if not cfg.KD.TEACHER_FEATURES and not cfg.KD.TEACHER_BOXES:
        print('[MIRAGE] WARNING: KD has no FEATURE_KD, POINT_KD, ROI_KD or LABEL_KD; the teacher will run for nothing.')

    _check_blocks_against_model()
    _wire_label_assign_kd()
    _report_per_branch_features()


# KD blocks each detector implements
SUPPORTED_KD_BLOCKS = {
    'PointPillarKD': {'FEATURE_KD', 'LABEL_KD'},
    'PointRCNNKD': {'POINT_KD', 'ROI_KD'},
}


def _check_blocks_against_model():
    name = cfg.MODEL.NAME
    if name not in SUPPORTED_KD_BLOCKS:
        raise ValueError(
            f"MODEL.NAME '{name}' is not a MIRAGE KD detector. "
            f"Available: {sorted(SUPPORTED_KD_BLOCKS)}"
        )
    used = {k for k in ('FEATURE_KD', 'POINT_KD', 'ROI_KD', 'LABEL_KD') if cfg.KD.get(k, None)}
    unsupported = used - SUPPORTED_KD_BLOCKS[name]
    if unsupported:
        raise ValueError(
            f"KD block(s) {sorted(unsupported)} are not implemented for {name}, "
            f"which supports {sorted(SUPPORTED_KD_BLOCKS[name])}."
        )


def _wire_label_assign_kd():
    block = cfg.KD.get('LABEL_KD', None)
    if not block:
        return
 
    head = cfg.MODEL.get('DENSE_HEAD', None)
    if head is None:
        raise ValueError(
            'KD.LABEL_KD is enabled but MODEL has no DENSE_HEAD. '
            'Label-assignment KD needs an anchor head to hook into.'
        )
 
    if head.NAME != 'AnchorHeadSingleKD':
        raise ValueError(
            f"KD.LABEL_KD is enabled but MODEL.DENSE_HEAD.NAME is "
            f"'{head.NAME}', which has no hook for it and would ignore the "
            f"block entirely."
        )
 
    cfg.MODEL.DENSE_HEAD.LABEL_KD = copy.deepcopy(block)
 

def _validate():
    if not cfg.get('KD', None):
        raise ValueError("no 'KD' block in the config.")
    if not cfg.get('MODEL', None):
        raise ValueError("no 'MODEL' block.")

    if cfg.DATA_CONFIG.get('DATASET', None) != 'PairedKittiDataset':
        raise ValueError(
            f"DATA_CONFIG.DATASET is '{cfg.DATA_CONFIG.get('DATASET', None)}'; a KD run "
            f"needs 'PairedKittiDataset', otherwise the teacher gets no '_tea' inputs."
        )
    if not cfg.DATA_CONFIG.get('POINT_FEATURE_ENCODING_TEA', None):
        raise ValueError("DATA_CONFIG.POINT_FEATURE_ENCODING_TEA is missing.")
    if not cfg.DATA_CONFIG.get('DATA_PATH_TEA', None):
        raise ValueError("DATA_CONFIG.DATA_PATH_TEA is missing.")

def _report_per_branch_features():
    """
    Per-branch point features are legitimate but they make teacher and student
    differ in the first layer that reads them, so the difference is stated.
    """
    stu_feats = list(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list)
    tea_feats = list(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING_TEA.used_feature_list)
    if stu_feats == tea_feats:
        return

    if 'VFE' not in cfg.MODEL:
        # Point-based backbone (PointNet++): the extra channels reach the first
        # SA layer and the skip connection of the last FP layer.
        print(
            f"[MIRAGE] per-branch point features:\n"
            f"  student {stu_feats}, teacher {tea_feats}\n"
            f"  The first SA layer and the last FP layer differ in input channels."
        )
        return

    extra = 6 if cfg.MODEL.VFE.get('USE_ABSLOTE_XYZ', True) else 3
    extra += 1 if cfg.MODEL.VFE.get('WITH_DISTANCE', False) else 0
 
    print(
        f"[MIRAGE] per-branch point features:\n"
        f"  student {stu_feats} -> vfe in {len(stu_feats) + extra}\n"
        f"  teacher {tea_feats} -> vfe in {len(tea_feats) + extra}\n"
        f"  Only the VFE's first layer differs."
    )