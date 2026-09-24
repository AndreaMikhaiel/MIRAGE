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
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.is_teacher = bool(model_cfg.get('IS_TEACHER', False))
        self.kd_head = None          # set from outside once a KD loss exists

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
