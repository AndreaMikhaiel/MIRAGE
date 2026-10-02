# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# One training step with a teacher and a student.

import torch
from torch.nn.utils import clip_grad_norm_

from pcdet.models import load_data_to_gpu


# Inputs handed to the teacher under their canonical names.
TEACHER_INPUT_KEYS = ['points', 'voxels', 'voxel_coords', 'voxel_num_points']


def make_teacher_view(batch):
    view = dict(batch)
    for key in TEACHER_INPUT_KEYS:
        tea_key = key + '_tea'
        if tea_key in batch:
            view[key] = batch[tea_key]
    return view


def harvest_teacher_outputs(teacher_model, teacher_batch, batch, kd_cfg):
    """
    Copies what the student needs out of the teacher's dict, detached, under
    '<name>_tea'. Everything else in the teacher's dict is dropped with it.
    """
    for name in kd_cfg.get('TEACHER_FEATURES', []) or []:
        if name not in teacher_batch:
            raise KeyError(
                f"the teacher produced no '{name}'. Keys available: "
                f"{sorted(k for k, v in teacher_batch.items() if torch.is_tensor(v))}"
            )
        batch[name + '_tea'] = teacher_batch[name].detach()

    if kd_cfg.get('TEACHER_BOXES', False):
        if 'batch_box_preds' not in teacher_batch:
            raise KeyError("TEACHER_BOXES is set but the teacher decoded no boxes. ")
        pred_dicts, _ = teacher_model.post_processing(teacher_batch)
        batch['decoded_pred_tea'] = [
            {k: v.detach() for k, v in d.items() if torch.is_tensor(v)}
            for d in pred_dicts
        ]

def run_teacher(teacher_model, teacher_batch, kd_cfg):
    if kd_cfg.get('TEACHER_BOXES', False):
        return teacher_model(teacher_batch)

    needed = kd_cfg.get('TEACHER_FEATURES', []) or []
    for cur_module in teacher_model.module_list:
        teacher_batch = cur_module(teacher_batch)
        if all(name in teacher_batch for name in needed):
            break
    return teacher_batch

def kd_forward(model, teacher_model, batch, optimizer, optim_cfg, kd_cfg,
               scaler=None, use_amp=False):
    """
    Teacher first under no_grad, then the student on the untouched batch.

    Returns (loss, tb_dict, disp_dict), matching what train_one_epoch expects.
    """
    optimizer.zero_grad()
    load_data_to_gpu(batch)

    assert not teacher_model.training, 'the teacher must stay in eval mode'

    with torch.no_grad():
        teacher_batch = make_teacher_view(batch)
        teacher_batch = run_teacher(teacher_model, teacher_batch, kd_cfg)

        if not isinstance(teacher_batch, dict):
            raise TypeError(f"the teacher returned {type(teacher_batch).__name__}, not the batch_dict.")

        # A detector whose KD needs computed teacher outputs 
        # provides its own harvest, e.g. PointRCNNKD.
        harvest = getattr(teacher_model, 'kd_harvest', None)
        if harvest is not None:
            harvest(teacher_batch, batch, kd_cfg)
        else:
            harvest_teacher_outputs(teacher_model, teacher_batch, batch, kd_cfg)
        del teacher_batch

    with torch.cuda.amp.autocast(enabled=use_amp):
        ret_dict, tb_dict, disp_dict = model(batch)
        loss = ret_dict['loss'].mean()

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
    scaler.step(optimizer)
    scaler.update()

    if hasattr(model, 'update_global_step'):
        model.update_global_step()
    else:
        model.module.update_global_step()

    return loss, tb_dict, disp_dict
