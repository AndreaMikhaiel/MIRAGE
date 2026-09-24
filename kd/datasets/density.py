# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.

import numpy as np
import torch

WEIGHT_MODES = ('uniform', 'log', 'linear', 'bounded')


def bev_point_count(points, point_cloud_range, voxel_size, grid_size):
    """
    Number of points falling in each BEV cell.
    returns: (ny, nx) float32
    """
    nx, ny = int(grid_size[0]), int(grid_size[1])

    if points.shape[0] == 0:
        return np.zeros((ny, nx), dtype=np.float32)

    ix = ((points[:, 0] - point_cloud_range[0]) / voxel_size[0]).astype(np.int64)
    iy = ((points[:, 1] - point_cloud_range[1]) / voxel_size[1]).astype(np.int64)

    np.clip(ix, 0, nx - 1, out=ix)
    np.clip(iy, 0, ny - 1, out=iy)

    flat = np.bincount(iy * nx + ix, minlength=ny * nx)
    return flat.reshape(ny, nx).astype(np.float32)


def pool_count_map(count_map, stride):
    """
    Sum-pool a count map to a coarser BEV resolution.
    count_map: torch tensor [B, H, W] or [H, W]
    returns:   the same, with H and W divided by stride
    """
    import torch.nn.functional as F

    squeeze = count_map.dim() == 2
    x = count_map[None, None] if squeeze else count_map[:, None]

    pooled = F.avg_pool2d(x, kernel_size=stride, stride=stride) * (stride * stride)

    return pooled[0, 0] if squeeze else pooled[:, 0]


def density_ratio(count_stu, count_tea, eps=1.0):
    """Per-cell density ratio, teacher over student."""
    return (count_tea + eps) / (count_stu + eps)

 
def density_weight(count_stu, count_tea, mode='log', eps=1.0, clamp=None):
    """
    Per-cell weight for a density-weighted KD loss.
 
    modes:
      uniform  1 everywhere; the ablation baseline, ignores the counts
      log      log(r); the default. Zero on background, and it compresses a
               tail that reaches r ~ 460, which linear weighting would let
               dominate the whole loss from a handful of cells
      linear   r - 1; zero on background, heavy-tailed
      bounded  (r - 1) / (r + 1); zero on background, saturates at 1
 
    """
 
    if mode == 'uniform':
        return torch.ones_like(count_stu)
 
    if mode not in WEIGHT_MODES:
        raise ValueError(f"unknown weight mode '{mode}', expected one of {WEIGHT_MODES}")
 
    r = (count_tea + eps) / (count_stu + eps)
 
    if mode == 'log':
        w = torch.log(r)
    elif mode == 'linear':
        w = r - 1.0
    else:  # bounded
        w = (r - 1.0) / (r + 1.0)
 
    # The teacher only ever adds points, so r >= 1 and w >= 0; clamp guards
    # against a negative slipping through if that ever stops holding.
    w = w.clamp(min=0.0)
    if clamp is not None:
        w = w.clamp(max=clamp)
    return w
 