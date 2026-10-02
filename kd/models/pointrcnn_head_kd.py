# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# PointRCNNHead with the RoI-level computation exposed. Subclasses the stock
# head; nothing in pcdet is modified and the parameter names are unchanged,
# so checkpoints load into the stock PointRCNNHead and back.

import torch

from pcdet.models.roi_heads.pointrcnn_head import PointRCNNHead


class PointRCNNHeadKD(PointRCNNHead):
    """
    forward_rois(batch_dict) runs pooling -> SA layers -> heads on the RoIs in
    batch_dict['rois']. The student uses it inside its own forward; the teacher
    calls it directly on the student's sampled RoIs. One code path for both, so
    teacher and student compute the RoI features in exactly the same way.

    In training, forward_ret_dict also carries
        shared_features  (total_rois, C)  output of the last SA layer
        roi_empty        (total_rois,)    True where the RoI pooled no point
    """

    def __init__(self, input_channels, model_cfg, num_class=1, **kwargs):
        super().__init__(input_channels=input_channels, model_cfg=model_cfg,
                         num_class=num_class, **kwargs)
        self._last_empty_flag = None
        # The pooling layer returns (pooled_features, pooled_empty_flag) but
        # roipool3d_gpu only passes the first one on; the hook keeps the flag.
        self.roipoint_pool3d_layer.register_forward_hook(self._stash_empty_flag)

    def _stash_empty_flag(self, module, inputs, outputs):
        self._last_empty_flag = outputs[1]

    def forward_rois(self, batch_dict):
        """
        Args:
            batch_dict: batch_size, rois (B, num_rois, 7 + C), point_coords,
                        point_features, point_cls_scores
        Returns:
            dict with shared_features (total_rois, C), rcnn_cls, rcnn_reg,
            roi_empty (total_rois,) bool
        """
        pooled_features = self.roipool3d_gpu(batch_dict)  # (total_rois, num_sampled_points, 3 + C)
        roi_empty = self._last_empty_flag.view(-1) > 0

        # From here on, identical to PointRCNNHead.forward (OpenPCDet master).
        xyz_input = pooled_features[..., 0:self.num_prefix_channels].transpose(1, 2).unsqueeze(dim=3).contiguous()
        xyz_features = self.xyz_up_layer(xyz_input)
        point_features = pooled_features[..., self.num_prefix_channels:].transpose(1, 2).unsqueeze(dim=3)
        merged_features = torch.cat((xyz_features, point_features), dim=1)
        merged_features = self.merge_down_layer(merged_features)

        l_xyz, l_features = [pooled_features[..., 0:3].contiguous()], [merged_features.squeeze(dim=3).contiguous()]

        for i in range(len(self.SA_modules)):
            li_xyz, li_features = self.SA_modules[i](l_xyz[i], l_features[i])
            l_xyz.append(li_xyz)
            l_features.append(li_features)

        shared_features = l_features[-1]  # (total_rois, num_features, 1)
        rcnn_cls = self.cls_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)  # (B, 1 or 2)
        rcnn_reg = self.reg_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)  # (B, C)

        return {
            'shared_features': shared_features.squeeze(dim=-1),
            'rcnn_cls': rcnn_cls,
            'rcnn_reg': rcnn_reg,
            'roi_empty': roi_empty,
        }

    def forward(self, batch_dict):
        """Same as PointRCNNHead.forward, with the middle part in forward_rois."""
        targets_dict = self.proposal_layer(
            batch_dict, nms_config=self.model_cfg.NMS_CONFIG['TRAIN' if self.training else 'TEST']
        )
        if self.training:
            targets_dict = self.assign_targets(batch_dict)
            batch_dict['rois'] = targets_dict['rois']
            batch_dict['roi_labels'] = targets_dict['roi_labels']

        out = self.forward_rois(batch_dict)
        rcnn_cls, rcnn_reg = out['rcnn_cls'], out['rcnn_reg']

        if not self.training:
            batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=batch_dict['batch_size'], rois=batch_dict['rois'], cls_preds=rcnn_cls, box_preds=rcnn_reg
            )
            batch_dict['batch_cls_preds'] = batch_cls_preds
            batch_dict['batch_box_preds'] = batch_box_preds
            batch_dict['cls_preds_normalized'] = False
        else:
            targets_dict['rcnn_cls'] = rcnn_cls
            targets_dict['rcnn_reg'] = rcnn_reg
            targets_dict['shared_features'] = out['shared_features']
            targets_dict['roi_empty'] = out['roi_empty']

            self.forward_ret_dict = targets_dict
        return batch_dict
