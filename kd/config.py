# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Prepares the global config for a KD run.

import copy

from pcdet.config import cfg


def process_kd_config():
    _validate()

    cfg.MODEL_TEACHER.IS_TEACHER = True
    cfg.MODEL.IS_TEACHER = False

    if cfg.get('KD_LOSS', None) and cfg.KD_LOSS.get('ENABLED', False):
        cfg.MODEL.KD_LOSS = copy.deepcopy(cfg.KD_LOSS)

    _warn_on_architecture_mismatch()


def _validate():
    if not cfg.get('KD', None):
        raise ValueError("no 'KD' block in the config.")
    if not cfg.KD.get('ENABLED', False):
        raise ValueError("KD.ENABLED is not True; use the stock train.py for a baseline.")
    if not cfg.get('MODEL_TEACHER', None):
        raise ValueError("no 'MODEL_TEACHER' block: the teacher needs its own model config.")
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
    return {k: v for k, v in section.items() if k not in ('IS_TEACHER', 'KD', 'KD_LOSS')}
