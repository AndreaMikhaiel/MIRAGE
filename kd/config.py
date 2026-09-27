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
    cfg.KD.TEACHER_FEATURES = list(dict.fromkeys(e.FEATURE for e in feature_kd))
    cfg.KD.TEACHER_BOXES = bool(label_kd)
    if not cfg.KD.TEACHER_FEATURES and not cfg.KD.TEACHER_BOXES:
        print('[MIRAGE] WARNING: KD has neither FEATURE_KD nor LABEL_KD; the teacher will run for nothing.')
    density_map = False
    for fkd in feature_kd:
        if fkd.WEIGHT != 'uniform': density_map = True
    cfg.DATA_CONFIG.DENSITY_MAP = density_map    

    _wire_label_assign_kd()
    _report_per_branch_features()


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

    if not cfg.DATA_CONFIG.get('POINT_FEATURE_ENCODING_TEA', None):
        raise ValueError("DATA_CONFIG.POINT_FEATURE_ENCODING_TEA is missing.")
    if not cfg.DATA_CONFIG.get('DATA_PATH_TEA', None):
        raise ValueError("DATA_CONFIG.DATA_PATH_TEA is missing.")

def _report_per_branch_features():
    """
    Per-branch point features are legitimate but they make teacher and student
    differ in the VFE's first layer, so the difference is stated.
    """
    stu_feats = list(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list)
    tea_feats = list(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING_TEA.used_feature_list)
    if stu_feats == tea_feats:
        return
 
    extra = 6 if cfg.MODEL.VFE.get('USE_ABSLOTE_XYZ', True) else 3
    extra += 1 if cfg.MODEL.VFE.get('WITH_DISTANCE', False) else 0
 
    print(
        f"[MIRAGE] per-branch point features:\n"
        f"  student {stu_feats} -> vfe in {len(stu_feats) + extra}\n"
        f"  teacher {tea_feats} -> vfe in {len(tea_feats) + extra}\n"
        f"  Only the VFE's first layer differs."
    )