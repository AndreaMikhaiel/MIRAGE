# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# The pluggable pieces of the feature-KD loss, held in registries so a new
# variant is a function plus a decorator, with nothing else to change.

import numpy as np
import torch
import torch.nn.functional as F

REGION_SELECTORS = {}
COMPARISONS = {}
ERROR_FNS = {}

_CENTRE_CACHE = {}


def _register(registry, name):
    def deco(fn):
        registry[name] = fn
        return fn
    return deco


def register_region(name):
    return _register(REGION_SELECTORS, name)


def register_comparison(name):
    return _register(COMPARISONS, name)


def register_error(name):
    return _register(ERROR_FNS, name)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def bev_cell_centres(shape, point_cloud_range, device):
    """
    (H, W, 2) centre of every cell, derived from the feature map's own shape,
    so it is correct at any resolution without being told the stride.
    """
    key = (shape, device)
    if key in _CENTRE_CACHE:
        return _CENTRE_CACHE[key]

    height, width = shape
    pc = torch.as_tensor(point_cloud_range, dtype=torch.float32, device=device)
    xs = pc[0] + (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * (pc[3] - pc[0]) / width
    ys = pc[1] + (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (pc[4] - pc[1]) / height

    try:
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    except TypeError:                     # torch < 1.10 has no indexing kwarg
        grid_y, grid_x = torch.meshgrid(ys, xs)
    centres = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)

    _CENTRE_CACHE[key] = centres
    return centres


def boxes_to_bev_mask(gt_boxes, shape, point_cloud_range, margin=0.0):
    """
    Rasterises box footprints onto a BEV grid.
    gt_boxes: [B, N, 7+] (x, y, z, dx, dy, dz, heading, ...); rows padded with
              zeros are skipped.
    returns:  [B, H, W] float, 1 inside any box
    """
    batch_size = gt_boxes.shape[0]
    height, width = shape
    device = gt_boxes.device

    centres = bev_cell_centres(shape, point_cloud_range, device).view(-1, 2)  # (HW, 2)
    mask = torch.zeros(batch_size, height * width, device=device)

    for b in range(batch_size):
        boxes = gt_boxes[b]
        valid = boxes[:, 3] > 0
        if not valid.any():
            continue
        boxes = boxes[valid]

        # cell centres into each box's frame: (n_boxes, HW)
        shifted_x = centres[None, :, 0] - boxes[:, None, 0]
        shifted_y = centres[None, :, 1] - boxes[:, None, 1]
        cos_a = torch.cos(-boxes[:, None, 6])
        sin_a = torch.sin(-boxes[:, None, 6])

        local_x = shifted_x * cos_a - shifted_y * sin_a
        local_y = shifted_x * sin_a + shifted_y * cos_a

        inside = (
            (local_x.abs() <= boxes[:, None, 3] / 2 + margin)
            & (local_y.abs() <= boxes[:, None, 4] / 2 + margin)
        )
        mask[b] = inside.any(dim=0).float()

    return mask.view(batch_size, height, width)


def resample_map(cell_map, shape):
    """
    Brings a [B, H, W] cell map to a feature map's resolution.
    Counts are SUMMED, not averaged: a coarser cell holds the points of the
    region it covers. 
    """
    if cell_map.shape[-2:] == tuple(shape):
        return cell_map

    src_h, src_w = cell_map.shape[-2:]
    dst_h, dst_w = shape

    if src_h % dst_h or src_w % dst_w:
        raise ValueError(
            f'cannot resample a {src_h}x{src_w} map to {dst_h}x{dst_w}: the '
            f'ratio is not integral. Check VOXEL_SIZE against feature_map_stride.'
        )
    stride_h, stride_w = src_h // dst_h, src_w // dst_w

    pooled = F.avg_pool2d(
        cell_map[:, None], kernel_size=(stride_h, stride_w), stride=(stride_h, stride_w)
    )
    return pooled[:, 0] * (stride_h * stride_w)


# ---------------------------------------------------------------------------
# region selection
# ---------------------------------------------------------------------------

@register_region('whole')
def region_whole(batch_dict, shape, cfg, **kwargs):
    """Every cell. With density weighting this is equivalent to 'gt' up to a
    one-cell ring, since the ratio is exactly 1 on background."""
    batch_size = batch_dict['gt_boxes'].shape[0]
    return torch.ones(batch_size, *shape, device=batch_dict['gt_boxes'].device)


@register_region('gt')
def region_gt(batch_dict, shape, cfg, point_cloud_range=None, **kwargs):
    """Cells whose centre falls inside a ground-truth footprint."""
    return boxes_to_bev_mask(
        batch_dict['gt_boxes'], shape, point_cloud_range,
        margin=cfg.get('MARGIN', 0.2)
    )


@register_region('roi')
def region_roi(batch_dict, shape, cfg, point_cloud_range=None, **kwargs):
    raise NotImplementedError("region 'roi' is not implemented yet.")


# ---------------------------------------------------------------------------
# pointwise error
# ---------------------------------------------------------------------------

@register_error('MSELoss')
def error_mse(feat_stu, feat_tea):
    return ((feat_stu - feat_tea) ** 2).mean(dim=1)


@register_error('SmoothL1Loss')
def error_smooth_l1(feat_stu, feat_tea):
    return F.smooth_l1_loss(feat_stu, feat_tea, reduction='none').mean(dim=1)


@register_error('L1Loss')
def error_l1(feat_stu, feat_tea):
    return (feat_stu - feat_tea).abs().mean(dim=1)


@register_error('CosineLoss')
def error_cosine(feat_stu, feat_tea):
    """1 - cosine similarity per cell: compares direction, ignores magnitude."""
    return 1.0 - F.cosine_similarity(feat_stu, feat_tea, dim=1, eps=1e-8)


# ---------------------------------------------------------------------------
# comparison mechanism
# ---------------------------------------------------------------------------

@register_comparison('direct')
def compare_direct(feat_stu, feat_tea, weight, batch_dict, cfg):
    """
    Cell-for-cell comparison, weighted and normalised.

    Valid here because teacher and student share an architecture: the two
    feature maps have the same shape and the same meaning per cell. This is
    what makes SparseKD's interpolation and 1x1 channel projection unnecessary.
    """
    error_fn = ERROR_FNS[cfg.get('ERROR', 'MSELoss')]
    error = error_fn(feat_stu.float(), feat_tea.float())     # [B, H, W]

    weight = weight.float()
    total = weight.sum()
    if total <= 0:
        return error.sum() * 0.0          # keeps the graph, contributes nothing

    return (error * weight).sum() / total


@register_comparison('dgcnn')
def compare_dgcnn(feat_stu, feat_tea, weight, batch_dict, cfg):
    raise NotImplementedError(
        "comparison 'dgcnn' (PointDistiller's local aggregation) is not "
        "implemented yet.\n"
    )
