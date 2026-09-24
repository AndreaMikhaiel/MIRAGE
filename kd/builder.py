# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.

import torch

from pcdet.models import build_network


def build_teacher_network(cfg, teacher_ckpt, dataset, dist=False, logger=None):
    """
    Builds the teacher, loads its weights and freezes it.
    """
    model = build_network(
        model_cfg=cfg.MODEL_TEACHER, num_class=len(cfg.CLASS_NAMES), dataset=dataset
    )

    _load_and_verify(model, teacher_ckpt, dist=dist, logger=logger)

    model.cuda()
    for param in model.parameters():
        param.requires_grad_(False)

    mode = cfg.KD.get('TEACHER_MODE', 'eval')
    if mode == 'eval':
        model.eval()
    elif mode == 'train':
        model.train()
        if logger is not None:
            logger.warning(
                'TEACHER_MODE=train: BatchNorm running statistics will keep '
                'updating. requires_grad=False does not freeze buffers, so the '
                'teacher is not fully frozen.'
            )
    else:
        raise ValueError(f"TEACHER_MODE must be 'eval' or 'train', got '{mode}'")

    model.is_teacher = True
    return model


def _load_and_verify(model, ckpt_path, dist=False, logger=None):
    """
    load_params_from_file matches state_dict entries by exact key name and
    calls _load_state_dict(strict=False), so a key that does not line up is
    skipped with a log line and no exception. Get the name scheme wrong and
    training proceeds against a randomly initialised 'teacher'.
    """
    loc = torch.device('cpu') if dist else None
    checkpoint = torch.load(ckpt_path, map_location=loc)
    if 'model_state' not in checkpoint:
        raise ValueError(f"{ckpt_path} carries no 'model_state'; is it an OpenPCDet checkpoint?")
 
    disk_state = checkpoint['model_state']
    model_state = model.state_dict()
 
    disk_keys, model_keys = set(disk_state.keys()), set(model_state.keys())
    shared = disk_keys & model_keys
 
    if not shared:
        raise RuntimeError(f"the teacher checkpoint shares no parameter name with the model.\n")
 
    # _load_state_dict requires the NAME to match AND the SHAPE to match
    mismatched = [
        (k, tuple(model_state[k].shape), tuple(disk_state[k].shape))
        for k in sorted(shared)
        if model_state[k].shape != disk_state[k].shape
    ]
    loadable = len(shared) - len(mismatched)
    coverage = loadable / max(len(model_keys), 1)
 
    if coverage < 0.99:
        lines = [
            f"the teacher checkpoint covers only {100 * coverage:.1f}% of the model "
            f"({loadable}/{len(model_keys)} parameters). Training would run against "
            f"a partly random teacher.",
            f"  checkpoint: {ckpt_path}",
        ]
        if mismatched:
            lines.append(f"  {len(mismatched)} parameters match by name but not by shape:")
            for k, ms, ds in mismatched[:8]:
                lines.append(f"    {k}\n        model {ms}   checkpoint {ds}")
            lines.append(
                "  A shape mismatch on dense_head.conv_* means a different number of "
                "classes: conv_cls is num_anchors x num_classes. On vfe.pfn_layers.* "
                "it means different point features (POINT_FEATURE_ENCODING) or a "
                "different USE_ABSLOTE_XYZ."
            )
        absent = sorted(model_keys - disk_keys)
        if absent:
            lines.append(f"  {len(absent)} parameters absent from the checkpoint, "
                         f"first few: {absent[:5]}")
        raise RuntimeError("\n".join(lines))
 
    model.load_params_from_file(filename=ckpt_path, to_cpu=dist, logger=logger)
 
    if logger is not None:
        logger.info(f'Teacher weights loaded: {loadable}/{len(model_keys)} parameters '
                    f'(name and shape both matching)')
