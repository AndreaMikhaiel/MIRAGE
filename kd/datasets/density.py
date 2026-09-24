# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.

import numpy as np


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
