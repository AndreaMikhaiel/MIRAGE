# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# PointRCNN as teacher or student. Subclasses the stock detector; nothing in
# pcdet is modified.

from functools import partial

from pcdet.models.detectors.point_rcnn import PointRCNN
from pcdet.ops.pointnet2.pointnet2_batch import pointnet2_utils

from .pointrcnn_head_kd import PointRCNNHeadKD


class PointRCNNKD(PointRCNN):
    """
    Same two hooks as PointPillarKD:

      is_teacher  the forward returns the batch_dict instead of a loss or a
                  prediction; the network is built against the teacher's own
                  point-feature count.

      kd_head     PointRCNNKDHead, built only when KD.POINT_KD or KD.ROI_KD has
                  entries, so this class alone reproduces the plain baseline.

    No grid is shared between the two clouds, so the correspondence is built:

      stage 1 (KD.POINT_KD)  the teacher is queried at the student's points:
          its last FP layer interpolates from its own SA1 level to the student
          coordinates, then its point-head layers run on those features.
          A point the two clouds share gets exactly the teacher's own feature.

      stage 2 (KD.ROI_KD)    the teacher's RoI head runs on the RoIs the
          student sampled, pooling the teacher's own points and features.

    Teacher side: kd_harvest(), called by kd_forward after the teacher ran.
    Student side: _student_kd_inputs() + PointRCNNKDHead, in forward().
    """

    def __init__(self, model_cfg, num_class, dataset):
        self.is_teacher = bool(model_cfg.get('IS_TEACHER', False))
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        self.kd_head = None
        self._fp0_inputs = None
        if not self.is_teacher:
            self.kd_head = self._build_kd_head(model_cfg.get('KD', None))
        else:
            fp_modules = getattr(self.backbone_3d, 'FP_modules', None)
            if not fp_modules:
                raise ValueError(
                    'PointRCNNKD needs a PointNet++ backbone with FP layers '
                    f'(PointNet2MSG); got {type(self.backbone_3d).__name__}.'
                )
            # FP_modules[0] is the last one called: SA1 level -> input points.
            # Its inputs are what the point query needs.
            fp_modules[0].register_forward_pre_hook(self._stash_fp0_inputs)

    def _build_kd_head(self, kd_cfg):
        if not kd_cfg or not (kd_cfg.get('POINT_KD', None) or kd_cfg.get('ROI_KD', None)):
            return None
        if kd_cfg.get('ROI_KD', None) and not isinstance(self.roi_head, PointRCNNHeadKD):
            raise ValueError(
                f"KD.ROI_KD needs MODEL.ROI_HEAD.NAME: PointRCNNHeadKD, got "
                f"{type(self.roi_head).__name__}."
            )
        from kd.losses.point_kd import PointRCNNKDHead
        return PointRCNNKDHead(kd_cfg)

    def build_networks(self):
        """Builds the teacher against ITS OWN point-feature count (as PointPillarKD)."""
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
                batch_dict['kd_student'] = self._student_kd_inputs()
                kd_loss, tb_dict, disp_dict = self.kd_head.get_kd_loss(
                    batch_dict, tb_dict, disp_dict
                )
                loss = loss + kd_loss

            return {'loss': loss}, tb_dict, disp_dict

        return self.post_processing(batch_dict)

    # ------------------------------------------------------------------ teacher

    def _stash_fp0_inputs(self, module, args):
        # args = (unknown, known, unknow_feats, known_feats):
        # teacher input points, SA1 centres, (no) skip features, SA1 features
        self._fp0_inputs = (args[0], args[1], args[3])

    def kd_harvest(self, teacher_batch, batch, kd_cfg):
        """Called on the teacher, under no_grad, with the student's batch."""
        if kd_cfg.get('POINT_KD', None):
            batch.update(self._query_student_points(batch))

        if kd_cfg.get('ROI_KD', None):
            missing = [k for k in ('point_coords', 'point_features', 'point_cls_scores')
                       if k not in teacher_batch]
            if missing:
                raise KeyError(f'ROI_KD needs the teacher point head outputs; missing {missing}')
            state = {
                'batch_size': teacher_batch['batch_size'],
                'point_coords': teacher_batch['point_coords'],
                'point_features': teacher_batch['point_features'],
                'point_cls_scores': teacher_batch['point_cls_scores'],
            }
            # Stage 2 of the teacher is deferred until the student has sampled
            # its RoIs; the KD head calls this with them.
            batch['roi_kd_teacher'] = partial(self._teacher_rois, state)

    def _query_student_points(self, batch):
        if self._fp0_inputs is None:
            raise RuntimeError('the teacher backbone did not run its last FP layer')
        tea_xyz, known_xyz, known_feats = self._fp0_inputs  # (B, Nt, 3), (B, M, 3), (B, C, M)
        self._fp0_inputs = None

        fp0 = self.backbone_3d.FP_modules[0]
        expected = fp0.mlp[0].in_channels
        if expected != known_feats.shape[1]:
            raise NotImplementedError(
                f'the teacher FP0 expects {expected - known_feats.shape[1]} per-point '
                f'input channels (e.g. intensity) besides the propagated features; '
                f'the point query needs a teacher on x, y, z only.'
            )

        batch_size = batch['batch_size']
        xyz = batch['points'][:, 1:4].reshape(batch_size, -1, 3).contiguous()   # student points

        feats = fp0(xyz, known_xyz, None, known_feats)                            # (B, C, N)
        feats = feats.permute(0, 2, 1).reshape(-1, feats.shape[1]).contiguous()  # (B*N, C)

        # Distance to the nearest teacher INPUT point: a student point with no
        # teacher point nearby lies outside the teacher's cloud, where its
        # queried feature is an extrapolation. (The distance to the SA1 centres
        # is not a criterion: the teacher's own points are just as far from them.)
        dist, _ = pointnet2_utils.three_nn(xyz, tea_xyz.contiguous())            # (B, N, 3)

        return {
            'point_features_tea': feats,
            'point_cls_preds_tea': self.point_head.cls_layers(feats),
            'point_box_preds_tea': self.point_head.box_layers(feats),
            'point_query_dist_tea': dist[..., 0].reshape(-1),
        }

    def _teacher_rois(self, state, rois):
        view = dict(state)
        view['rois'] = rois
        return self.roi_head.forward_rois(view)

    # ------------------------------------------------------------------ student

    def _student_kd_inputs(self):
        """What the KD head needs from the heads' forward_ret_dict."""
        point_ret = self.point_head.forward_ret_dict
        roi_ret = self.roi_head.forward_ret_dict
        return {
            'point_cls_preds': point_ret['point_cls_preds'],
            'point_box_preds': point_ret['point_box_preds'],
            'point_cls_labels': point_ret['point_cls_labels'],
            'rois': roi_ret['rois'],
            'shared_features': roi_ret.get('shared_features', None),
            'rcnn_cls': roi_ret['rcnn_cls'],
            'rcnn_reg': roi_ret['rcnn_reg'],
            'roi_empty': roi_ret.get('roi_empty', None),
            'reg_valid_mask': roi_ret['reg_valid_mask'],
        }
