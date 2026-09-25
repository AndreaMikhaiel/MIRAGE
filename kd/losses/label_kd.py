# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Label-assignment KD: the teacher's confident detections are added to the
# ground-truth set before the student assigns its anchors.

import torch


class LabelAssignKD(object):
    """
    Config (cfg.MODEL.DENSE_HEAD.LABEL_ASSIGN_KD, injected from
    cfg.KD.LABEL_ASSIGN_KD by process_kd_config):

        LABEL_ASSIGN_KD:
            ENABLED: True
            SCORE_THRESH: [0.6]           # per class, or a single number
            USE_GT: True                  # keep the real ground truth too
            GT_FIRST: False               # order in the merged tensor
            MAX_TEACHER_BOXES: 50         # cap per sample, highest score first
            REMOVE_OVERLAP_WITH_GT: -1    # <=0 off; >0 = BEV IoU above which a teacher
                                          # box duplicating a real one is dropped
    """

    def __init__(self, cfg, num_class):
        self.cfg = cfg
        self.num_class = num_class

        thresh = cfg.get('SCORE_THRESH', 0.6)
        if not isinstance(thresh, (list, tuple)):
            thresh = [thresh] * num_class
        if len(thresh) != num_class:
            raise ValueError(
                f'SCORE_THRESH has {len(thresh)} entries for {num_class} classes'
            )
        self.score_thresh = list(thresh)

        self.use_gt = bool(cfg.get('USE_GT', True))
        self.gt_first = bool(cfg.get('GT_FIRST', False))
        self.max_boxes = int(cfg.get('MAX_TEACHER_BOXES', 50))
        self.overlap_thresh = float(cfg.get('REMOVE_OVERLAP_WITH_GT', -1))

        self.last_stats = {}

    def build_targets(self, batch_dict):
        """
        gt_boxes [B, N, 8] -> enriched [B, M, 8], the last column being the
        1-based class index, exactly as the assigner expects.
        """
        gt_boxes = batch_dict['gt_boxes']
        preds = batch_dict.get('decoded_pred_tea', None)
        if preds is None:
            raise KeyError(
                "label-assignment KD needs the teacher's decoded boxes."
            )

        batch_size = gt_boxes.shape[0]
        device, dtype = gt_boxes.device, gt_boxes.dtype
        thresh = torch.tensor(self.score_thresh, device=device, dtype=dtype)

        merged, n_teacher_kept = [], 0

        for b in range(batch_size):
            valid_gt = gt_boxes[b][gt_boxes[b, :, 3] > 0]
            tea = self._select(preds[b], valid_gt, thresh, dtype)
            n_teacher_kept += tea.shape[0]

            parts = [valid_gt, tea] if self.gt_first else [tea, valid_gt]
            if not self.use_gt:
                parts = [tea]
            merged.append(torch.cat([p for p in parts if p.shape[0] > 0], dim=0)
                          if any(p.shape[0] for p in parts)
                          else torch.zeros((0, gt_boxes.shape[-1]), device=device, dtype=dtype))

        max_obj = max(1, max(m.shape[0] for m in merged))
        out = torch.zeros((batch_size, max_obj, gt_boxes.shape[-1]), device=device, dtype=dtype)
        for b, m in enumerate(merged):
            out[b, :m.shape[0]] = m

        self.last_stats = {
            'kd_label_boxes': n_teacher_kept / max(batch_size, 1),
            'kd_label_gt': float((gt_boxes[:, :, 3] > 0).sum()) / max(batch_size, 1),
        }
        return out

    def _select(self, pred, valid_gt, thresh, dtype):
        """Filters one sample's teacher predictions down to the ones to keep."""
        boxes = pred['pred_boxes']
        scores = pred['pred_scores']
        labels = pred['pred_labels']            # 1-based

        empty = torch.zeros((0, valid_gt.shape[-1]), device=boxes.device, dtype=dtype)
        if boxes.shape[0] == 0:
            return empty

        keep = scores > thresh[(labels - 1).clamp(min=0, max=self.num_class - 1)]
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if boxes.shape[0] == 0:
            return empty

        if self.overlap_thresh > 0 and valid_gt.shape[0] > 0:
            keep = self._not_duplicate(boxes, valid_gt)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if boxes.shape[0] == 0:
                return empty

        if boxes.shape[0] > self.max_boxes:
            order = scores.argsort(descending=True)[:self.max_boxes]
            boxes, labels = boxes[order], labels[order]

        return torch.cat([boxes[:, :7].to(dtype), labels[:, None].to(dtype)], dim=-1)

    def _not_duplicate(self, boxes, valid_gt):
        """
        True for the teacher boxes that do NOT essentially repeat a
        ground-truth one, by BEV IoU.
        """
        from pcdet.ops.iou3d_nms import iou3d_nms_utils

        iou = iou3d_nms_utils.boxes_bev_iou_cpu(
            boxes[:, :7].cpu().float().contiguous(),
            valid_gt[:, :7].cpu().float().contiguous(),
        )
        return (iou.max(dim=1)[0] < self.overlap_thresh).to(boxes.device)
