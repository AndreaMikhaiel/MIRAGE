# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Local-graph feature KD, in the spirit of PointDistiller (Zhang et al., 2023,
# MIT licence) whose voxel-level version lives in mmdet3d/models/detectors/voxelnet.py. 

import torch
import torch.nn as nn

from .components import ERROR_FNS, bev_cell_centres, register_comparison

GRAPHS = ('feature', 'spatial')
FUSE_MODES = ('sub', 'identity', 'diff')
ADAPT_MODES = ('none', 'shared', 'separate')
SAMPLE_MODES = ('top', 'rand')
POOL_MODES = ('none', 'max', 'avg')


def _pairwise_dist(a, b):
    """(N, D), (M, D) -> (N, M) euclidean distance."""
    return torch.cdist(a[None], b[None]).squeeze(0)


def _adapter(in_channels, out_channels):
    return nn.Sequential(
        nn.Linear(in_channels, out_channels, bias=False),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
    )


@register_comparison('dgcnn')
class DGCNNComparison(nn.Module):
    """
    Relational feature distillation loss based on DGCNN (EdgeConv).
    Matches neighbourhood relationships (spatial or feature k-NN) instead of isolated cells.

    Config (under FEATURE_LOSS):
        COMPARISON: dgcnn
        ERROR: MSELoss
        DGCNN:
            GRAPH:               # feature (semantic) | spatial (BEV geometry)
            K: 
            MAX_CELLS:           # Cap on graph nodes per sample
            SAMPLE:              # top | rand
            FUSE:                # sub | identity | diff (purely relational)
            ADAPT:               # none | shared | separate
            ADAPT_CHANNELS:      # Only when ADAPT is not none
            POOL:                # none | max | avg (over K axis)
    """

    def __init__(self, cfg, in_channels=None, point_cloud_range=None):
        super().__init__()
        self.point_cloud_range = point_cloud_range
        d = cfg.get('DGCNN', None) or {}

        self.graph = d.get('GRAPH', 'feature')
        self.k = int(d.get('K', 8))
        self.max_cells = int(d.get('MAX_CELLS', 1024))
        self.sample = d.get('SAMPLE', 'top')
        self.fuse = d.get('FUSE', 'sub')
        self.adapt = d.get('ADAPT', 'none')
        self.pool = d.get('POOL', 'none')
        self.error_name = cfg.get('ERROR', 'MSELoss')

        self._check()

        self.adapt_stu = self.adapt_tea = None
        if self.adapt != 'none':
            if in_channels is None:
                raise ValueError(
                    "DGCNN.ADAPT needs the channel count of the feature being "
                    "compared. It is taken from the detector; pass IN_CHANNELS in "
                    "the DGCNN block if the FEATURE is not one the detector reports."
                )
            out_channels = int(d.get('ADAPT_CHANNELS', 64))
            edge_channels = in_channels if self.fuse == 'diff' else 2 * in_channels
            self.adapt_stu = _adapter(edge_channels, out_channels)
            self.adapt_tea = self.adapt_stu if self.adapt == 'shared' \
                else _adapter(edge_channels, out_channels)

    def _check(self):
        for label, value, allowed in (
            ('GRAPH', self.graph, GRAPHS),
            ('FUSE', self.fuse, FUSE_MODES),
            ('ADAPT', self.adapt, ADAPT_MODES),
            ('SAMPLE', self.sample, SAMPLE_MODES),
            ('POOL', self.pool, POOL_MODES),
        ):
            if value not in allowed:
                raise ValueError(f"unknown DGCNN.{label} '{value}'. Available: {list(allowed)}")
        if self.k < 1:
            raise ValueError('DGCNN.K must be >= 1')
        if self.error_name not in ERROR_FNS:
            raise ValueError(f"unknown ERROR '{self.error_name}'. Registered: {sorted(ERROR_FNS)}")

    def _select(self, weight_row, device):
        """Indices of the cells that take part, capped at MAX_CELLS."""
        idx = torch.nonzero(weight_row > 0, as_tuple=False).squeeze(1)
        if idx.numel() <= self.max_cells:
            return idx
        if self.sample == 'top':
            _, order = torch.topk(weight_row[idx], self.max_cells, sorted=False)
        else:
            order = torch.randperm(idx.numel(), device=device)[:self.max_cells]
        return idx[order]

    def _neighbours(self, feat_tea_sel, idx, shape, device):
        """(M, K) neighbour indices into the selected set, decided on the teacher."""
        if self.graph == 'feature':
            anchor = feat_tea_sel
        else:
            if self.point_cloud_range is None:
                raise ValueError("DGCNN.GRAPH 'spatial' needs the point cloud range, "
                                 'which FeatureKDHead passes at construction.')
            centres = bev_cell_centres(shape, self.point_cloud_range, device).view(-1, 2)
            anchor = centres[idx]

        dist = _pairwise_dist(anchor, anchor)
        k = min(self.k, anchor.shape[0])
        _, nbr = torch.topk(dist, k, dim=-1, largest=False, sorted=False)
        return nbr

    def _edges(self, feat_sel, nbr):
        """(M, K, 2C), or (M, K, C) for 'diff'."""
        centre = feat_sel[:, None, :].expand(-1, nbr.shape[1], -1)
        neigh = feat_sel[nbr]
        if self.fuse == 'diff':
            return centre - neigh
        if self.fuse == 'sub':
            return torch.cat([centre - neigh, centre], dim=-1)
        return torch.cat([neigh, centre], dim=-1)

    @staticmethod
    def _apply_adapter(module, edges):
        m, k, c = edges.shape
        return module(edges.reshape(m * k, c)).view(m, k, -1)

    def _reduce(self, edges):
        """(M, K, C) -> the tensor the error is computed on, channels on dim 1."""
        if self.pool == 'max':
            return edges.max(dim=1)[0]            # (M, C)
        if self.pool == 'avg':
            return edges.mean(dim=1)              # (M, C)
        return edges.permute(0, 2, 1)             # (M, C, K)

    def forward(self, feat_stu, feat_tea, weight, batch_dict, cfg):
        error_fn = ERROR_FNS[self.error_name]
        batch_size, channels = feat_stu.shape[0], feat_stu.shape[1]
        shape = tuple(feat_stu.shape[-2:])
        device = feat_stu.device

        flat_stu = feat_stu.float().view(batch_size, channels, -1).transpose(1, 2)
        flat_tea = feat_tea.float().view(batch_size, channels, -1).transpose(1, 2)
        flat_w = weight.float().view(batch_size, -1)

        numerator = feat_stu.sum() * 0.0          # keeps the graph if nothing is selected
        denominator = 0.0

        for b in range(batch_size):
            idx = self._select(flat_w[b], device)
            if idx.numel() < 2:
                continue

            sel_stu, sel_tea = flat_stu[b][idx], flat_tea[b][idx]
            nbr = self._neighbours(sel_tea, idx, shape, device)

            edges_stu = self._edges(sel_stu, nbr)
            edges_tea = self._edges(sel_tea, nbr)

            if self.adapt != 'none':
                edges_stu = self._apply_adapter(self.adapt_stu, edges_stu)
                edges_tea = self._apply_adapter(self.adapt_tea, edges_tea)

            err = error_fn(self._reduce(edges_stu), self._reduce(edges_tea))
            if err.dim() > 1:                     # POOL none leaves the K axis
                err = err.mean(dim=1)

            w = flat_w[b][idx]
            numerator = numerator + (err * w).sum()
            denominator = denominator + float(w.sum())

        if denominator <= 0:
            return numerator
        return numerator / denominator