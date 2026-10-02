# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Random per-box subsampling of the dense cloud, as a data augmentation.

from functools import partial
import numpy as np

from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils


def _owner(points, boxes):
    """Index of the box holding each point, -1 outside every box."""
    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    inside = roiaware_pool3d_utils.points_in_boxes_cpu(points[:, :3], boxes).astype(bool)
    return np.where(inside.any(0), inside.argmax(0), -1)


def _pillar_ids(points, pc_range, voxel_size):
    ix = np.floor((points[:, 0] - pc_range[0]) / voxel_size[0]).astype(np.int64)
    iy = np.floor((points[:, 1] - pc_range[1]) / voxel_size[1]).astype(np.int64)
    return iy * 100000 + ix


def _keep_in_box(pid, ref_pid, drop, min_points):
    """Indices kept among the n = len(pid) points of one box."""
    n = len(pid)
    target = max(int(round((1.0 - drop) * n)), min(min_points, n))
    keep = []
    if ref_pid is not None and len(ref_pid):
        target = max(target, len(ref_pid))
        for p, c in zip(*np.unique(ref_pid, return_counts=True)):
            idx = np.flatnonzero(pid == p)
            if len(idx):
                keep.append(np.random.choice(idx, min(c, len(idx)), replace=False))
    keep = np.concatenate(keep) if keep else np.zeros(0, dtype=np.int64)
    rest = np.setdiff1d(np.arange(n), keep)
    extra = min(max(target - len(keep), 0), len(rest))
    return np.concatenate([keep, np.random.choice(rest, extra, replace=False)]).astype(np.int64)


def subsample_boxes(points, gt_boxes, config, ref_points=None, grid=None):
    """
    Keeps a random fraction in [1 - DROP_RANGE[1], 1 - DROP_RANGE[0]] of the
    points of each box. With ref_points, every pillar of a box (grid =
    (point_cloud_range, voxel_size)) keeps at least as many points as
    ref_points has there (when available).
    """
    if len(gt_boxes) == 0 or len(points) == 0:
        return points
    boxes = gt_boxes[:, :7].copy()
    boxes[:, 3:5] += 2 * config.get('MARGIN', 0.0)
    owner = _owner(points, boxes)
    keep = owner < 0

    pid = ref_pid = ref_owner = None
    if ref_points is not None:
        pc_range, voxel_size = grid
        pid = _pillar_ids(points, pc_range, voxel_size)
        ref_pid = _pillar_ids(ref_points, pc_range, voxel_size)
        ref_owner = _owner(ref_points, boxes)

    lo, hi = config.DROP_RANGE
    for b in range(len(boxes)):
        idx = np.flatnonzero(owner == b)
        if len(idx) == 0:
            continue
        box_pid = pid[idx] if pid is not None else np.zeros(len(idx), dtype=np.int64)
        box_ref = ref_pid[ref_owner == b] if ref_points is not None else None
        sel = _keep_in_box(box_pid, box_ref, np.random.uniform(lo, hi), config.get('MIN_POINTS', 5))
        keep[idx[sel]] = True
    return points[keep]


def random_box_subsample(self, data_dict=None, config=None):
    """DataAugmentor op: subsamples 'points_tea' (paired, constrained by 'points') or 'points'."""
    if data_dict is None:
        return partial(self.random_box_subsample, config=config)
    if 'points_tea' in data_dict:
        data_dict['points_tea'] = subsample_boxes(
            data_dict['points_tea'], data_dict['gt_boxes'], config,
            ref_points=data_dict['points'], grid=self.pillar_grid)
    else:
        data_dict['points'] = subsample_boxes(data_dict['points'], data_dict['gt_boxes'], config)
    return data_dict