# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# PointPillar with the two hooks a teacher-student setup needs. Subclasses the
# stock detector; nothing in pcdet is modified.

from pcdet.models.detectors.pointpillar import PointPillar


class PointPillarKD(PointPillar):
    """
    Two additions over PointPillar:

      is_teacher  the forward returns the batch_dict instead of a loss or a
                  prediction, so the caller can read the intermediate tensors.

      kd_head     optional module computing the distillation loss, which is
                  added to the detection loss. Absent until a loss is wired
                  in, so this class alone reproduces the plain baseline.
    """

    def __init__(self, model_cfg, num_class, dataset):
        self.is_teacher = bool(model_cfg.get('IS_TEACHER', False))
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
 
        self.kd_head = None
        kd_loss_cfg = model_cfg.get('KD_LOSS', None)
        if (not self.is_teacher) and kd_loss_cfg and kd_loss_cfg.get('ENABLED', False):
            from kd.losses import FeatureKDHead
            self.kd_head = FeatureKDHead(model_cfg, dataset, self._feature_channels())

    def _feature_channels(self):
        channels = {}
        for attr, key in (('map_to_bev_module', 'spatial_features'),
                          ('backbone_2d', 'spatial_features_2d')):
            module = getattr(self, attr, None)
            if module is not None and hasattr(module, 'num_bev_features'):
                channels[key] = module.num_bev_features
        return channels

    def build_networks(self):
        """
        Builds the teacher against ITS OWN point-feature count when the
        dataset defines one.
        """
        tea_encoder = getattr(self.dataset, 'point_feature_encoder_tea', None)
        student_encoder = self.dataset.point_feature_encoder
 
        if not self.is_teacher or tea_encoder is None or tea_encoder is student_encoder:
            return super().build_networks()
 
        self.dataset.point_feature_encoder = tea_encoder
        try:
            return super().build_networks()
        finally:
            self.dataset.point_feature_encoder = student_encoder

    def get_training_loss(self):
        """Adds the label-KD bookkeeping to the logged quantities."""
        loss, tb_dict, disp_dict = super().get_training_loss()
        label_kd = getattr(self.dense_head, 'label_kd', None)
        if label_kd is not None:
            tb_dict.update(label_kd.last_stats)
        return loss, tb_dict, disp_dict

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        # Checked before the training/eval split, so it holds in both modes.
        if self.is_teacher:
            return batch_dict

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            if self.kd_head is not None:
                kd_loss, tb_dict, disp_dict = self.kd_head.get_kd_loss(
                    batch_dict, tb_dict, disp_dict
                )
                loss = loss + kd_loss

            return {'loss': loss}, tb_dict, disp_dict

        return self.post_processing(batch_dict)
