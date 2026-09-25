# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# AnchorHeadSingle with a hook for label-assignment KD. Subclasses the stock
# head; nothing in pcdet is modified.

from pcdet.models.dense_heads.anchor_head_single import AnchorHeadSingle

from kd.losses.label_kd import LabelAssignKD


class AnchorHeadSingleKD(AnchorHeadSingle):
    """
    Substitutes the target set just before assign_targets, so the student also
    learns from the teacher's confident detections.
    """

    def __init__(self, model_cfg, input_channels, num_class, class_names,
                 grid_size, point_cloud_range, predict_boxes_when_training=True, **kwargs):
        super().__init__(
            model_cfg=model_cfg, input_channels=input_channels, num_class=num_class,
            class_names=class_names, grid_size=grid_size,
            point_cloud_range=point_cloud_range,
            predict_boxes_when_training=predict_boxes_when_training, **kwargs
        )

        self.label_kd = None
        cfg = model_cfg.get('LABEL_ASSIGN_KD', None)
        if cfg is not None and cfg.get('ENABLED', False):
            self.label_kd = LabelAssignKD(cfg, num_class)

    def forward(self, data_dict):
        if not (self.training and self.label_kd is not None):
            return super().forward(data_dict)

        original = data_dict['gt_boxes']
        enriched = self.label_kd.build_targets(data_dict)

        data_dict['gt_boxes_kd'] = enriched
        data_dict['gt_boxes'] = enriched
        try:
            data_dict = super().forward(data_dict)
        finally:
            data_dict['gt_boxes'] = original

        return data_dict
