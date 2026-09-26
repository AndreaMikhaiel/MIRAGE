# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Prepares the global config for a KD run.

import copy

from pcdet.config import cfg
from pcdet.config import merge_new_config


def process_kd_config():
    _validate()

    overrides = cfg.get('MODEL_TEACHER', None)
    teacher = copy.deepcopy(cfg.MODEL)
    if overrides: merge_new_config(teacher, overrides)
    cfg.MODEL_TEACHER = teacher

    _warn_on_architecture_mismatch()

    cfg.MODEL_TEACHER.IS_TEACHER = True
    cfg.MODEL.IS_TEACHER = False

    if cfg.get('KD_LOSS', None) and cfg.KD_LOSS.get('ENABLED', False):
        cfg.MODEL.KD_LOSS = copy.deepcopy(cfg.KD_LOSS)

    _wire_label_assign_kd()
    _report_per_branch_features()


def _wire_label_assign_kd():
    block = cfg.KD.get('LABEL_ASSIGN_KD', None)
    if not (block and block.get('ENABLED', False)):
        return
 
    head = cfg.MODEL.get('DENSE_HEAD', None)
    if head is None:
        raise ValueError(
            'KD.LABEL_ASSIGN_KD is enabled but MODEL has no DENSE_HEAD. '
            'Label-assignment KD needs an anchor head to hook into.'
        )
 
    if head.NAME != 'AnchorHeadSingleKD':
        raise ValueError(
            f"KD.LABEL_ASSIGN_KD is enabled but MODEL.DENSE_HEAD.NAME is "
            f"'{head.NAME}', which has no hook for it and would ignore the "
            f"block entirely."
        )
 
    cfg.MODEL.DENSE_HEAD.LABEL_ASSIGN_KD = copy.deepcopy(block)
 
    if not cfg.KD.get('TEACHER_BOXES', False):
        cfg.KD.TEACHER_BOXES = True
        print('[MIRAGE] KD.TEACHER_BOXES enabled: label-assignment KD needs '
              "the teacher's decoded boxes.")


def _validate():
    if not cfg.get('KD', None):
        raise ValueError("no 'KD' block in the config.")
    if not cfg.KD.get('ENABLED', False):
        raise ValueError("KD.ENABLED is not True; use the stock train.py for a baseline.")
    if not cfg.get('MODEL', None):
        raise ValueError("no 'MODEL' block.")

    mode = cfg.KD.get('TEACHER_MODE', 'eval')
    if mode not in ('eval', 'train'):
        raise ValueError(f"KD.TEACHER_MODE must be 'eval' or 'train', got '{mode}'")

    if cfg.KD.get('TEACHER_BOXES', False) and mode != 'eval':
        raise ValueError(
            "KD.TEACHER_BOXES needs decoded boxes, which the anchor head only "
            "produces outside training mode. Set KD.TEACHER_MODE: eval."
        )

    if not cfg.DATA_CONFIG.get('DATA_PATH_TEA', None):
        raise ValueError(
            "DATA_CONFIG.DATA_PATH_TEA is missing: without it the teacher has "
            "no dense cloud to read."
        )

def _report_per_branch_features():
    """
    Per-branch point features are legitimate but they make teacher and student
    differ in the VFE's first layer, so the difference is stated.
    """
    tea = cfg.DATA_CONFIG.get('POINT_FEATURE_ENCODING_TEA', None)
    if tea is None:
        return
 
    stu_feats = list(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list)
    tea_feats = list(tea.used_feature_list)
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

def _warn_on_architecture_mismatch():
    """
    MIRAGE assumes teacher and student share an architecture and differ only
    in input density. 
    """
    stu, tea = cfg.MODEL, cfg.MODEL_TEACHER
    problems = []

    if stu.NAME != tea.NAME:
        problems.append(f"NAME: student={stu.NAME}, teacher={tea.NAME}")

    for section in ['VFE', 'MAP_TO_BEV', 'BACKBONE_2D', 'DENSE_HEAD']:
        s, t = stu.get(section, None), tea.get(section, None)
        if (s is None) != (t is None):
            problems.append(f"{section} present on one side only")
        elif s is not None and _strip(s) != _strip(t):
            problems.append(f"{section} differs between student and teacher")

    if problems:
        raise ValueError("MODEL and MODEL_TEACHER describe different architectures.\n ")


def _strip(section):
    """Compares architecture only, ignoring the KD bookkeeping keys."""
    return {k: v for k, v in section.items() if k not in ('IS_TEACHER', 'KD', 'KD_LOSS', 'LABEL_ASSIGN_KD')}
