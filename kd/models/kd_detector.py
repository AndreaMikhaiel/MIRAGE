# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Teacher/student behaviour shared by the MIRAGE detectors.


class KDDetectorMixin:
    """
    Goes BEFORE the stock detector in the bases, e.g.
        class PointRCNNKD(KDDetectorMixin, PointRCNN)

      is_teacher  the forward returns the batch_dict instead of a loss or a
                  prediction, so the caller can read the intermediate tensors.
                  The network is built against the teacher's own point-feature
                  count when the dataset defines one.

      kd_head     built by build_kd_head() for the student only; its loss is
                  added to the detection loss in training. Without it the
                  class reproduces the plain detector.

    Subclasses override build_kd_head() and, when the KD head needs tensors
    that are not in the batch_dict, collect_kd_inputs().
    """

    def __init__(self, model_cfg, num_class, dataset):
        self.is_teacher = bool(model_cfg.get('IS_TEACHER', False))
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        self.kd_head = None
        if not self.is_teacher:
            self.kd_head = self.build_kd_head(model_cfg.get('KD', None), dataset)

    def build_kd_head(self, kd_cfg, dataset):
        return None

    def collect_kd_inputs(self, batch_dict):
        """Hook: copy into batch_dict what the KD head reads from the modules."""
        pass

    def build_networks(self):
        tea_encoder = getattr(self.dataset, 'point_feature_encoder_tea', None)
        student_encoder = self.dataset.point_feature_encoder

        if not self.is_teacher or tea_encoder is None or tea_encoder is student_encoder:
            return super().build_networks()

        self.dataset.point_feature_encoder = tea_encoder
        try:
            return super().build_networks()
        finally:
            self.dataset.point_feature_encoder = student_encoder

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        # Checked before the training/eval split, so it holds in both modes.
        if self.is_teacher:
            return batch_dict

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            if self.kd_head is not None:
                self.collect_kd_inputs(batch_dict)
                kd_loss, tb_dict, disp_dict = self.kd_head.get_kd_loss(
                    batch_dict, tb_dict, disp_dict
                )
                loss = loss + kd_loss

            return {'loss': loss}, tb_dict, disp_dict

        return self.post_processing(batch_dict)
