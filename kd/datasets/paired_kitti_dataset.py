# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Builds on OpenPCDet (https://github.com/open-mmlab/OpenPCDet), Apache 2.0.
# No OpenPCDet source file is modified: KittiDataset is subclassed and only
# the methods below are overridden.

from contextlib import contextmanager
from pathlib import Path
import numpy as np

from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.datasets.processor.data_processor import DataProcessor
from pcdet.datasets.processor.point_feature_encoder import PointFeatureEncoder

from .paired_augmentor import PairedDataAugmentor

# Keys produced per branch that the teacher needs under its own names.
TEACHER_KEYS = ['points', 'voxels', 'voxel_coords', 'voxel_num_points']

class PairedKittiDataset(KittiDataset):
    """
    Serves one sample as two aligned point clouds of the same frame.
    'points'     -> sparse cloud   (student)
    'points_tea' -> dense cloud    (teacher)
    """

    @staticmethod
    @contextmanager
    def _stock_augmentor_suppressed(dataset_cfg):
        aug_cfg = dataset_cfg.get('DATA_AUGMENTOR', None)
        if aug_cfg is None:
            yield
            return
 
        saved = aug_cfg.AUG_CONFIG_LIST
        aug_cfg.AUG_CONFIG_LIST = []
        try:
            yield
        finally:
            aug_cfg.AUG_CONFIG_LIST = saved

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        tea_path = dataset_cfg.get('DATA_PATH_TEA', None)
        self.root_path_tea = Path(tea_path).resolve()
        if not self.root_path_tea.exists():
            raise FileNotFoundError(f"DATA_PATH_TEA does not exist: {self.root_path_tea}")
 
        with self._stock_augmentor_suppressed(dataset_cfg):
            super().__init__(
                dataset_cfg=dataset_cfg, class_names=class_names,
                training=training, root_path=root_path, logger=logger
            )
 
        self.root_split_path_tea = self.root_path_tea / (
            'training' if self.split != 'test' else 'testing'
        )
 
        self._build_teacher_pipeline(dataset_cfg)

        if self.training and self.data_augmentor is not None:
            self.data_augmentor = PairedDataAugmentor(
                root_path=self.root_path,
                root_path_tea=self.root_path_tea,
                augmentor_configs=dataset_cfg.DATA_AUGMENTOR,
                class_names=class_names,
                logger=logger,
            )
            self.data_augmentor.pillar_grid = (self.point_cloud_range, self.voxel_size)

    def _build_teacher_pipeline(self, dataset_cfg):
        """
        The teacher may need a different feature set from the student: with a
        densified cloud the synthetic points carry no real intensity, so a
        teacher trained on geometry alone (x, y, z) avoids learning from a
        placeholder value, while the student still uses the real intensity it has.
        """
        tea_encoding = dataset_cfg.get('POINT_FEATURE_ENCODING_TEA', None)
 
        self.point_feature_encoder_tea = PointFeatureEncoder(
            tea_encoding, point_cloud_range=self.point_cloud_range
        )
        self.num_point_features_tea = self.point_feature_encoder_tea.num_point_features
 
        # DATA_PROCESSOR_TEA (optional) lets the teacher branch differ, e.g. a
        # larger NUM_POINTS in sample_points for a point-based detector.
        self.data_processor_tea = DataProcessor(
            dataset_cfg.get('DATA_PROCESSOR_TEA', None) or dataset_cfg.DATA_PROCESSOR,
            point_cloud_range=self.point_cloud_range,
            training=self.training, num_point_features=self.num_point_features_tea
        )

        # Point-based processors (sample_points) resolve no grid: grid_size is None.
        grid_tea = self.data_processor_tea.grid_size
        assert (grid_tea is None) == (self.grid_size is None) and (
            grid_tea is None or (grid_tea == self.grid_size).all()), (
            'the teacher branch resolved a different BEV grid; the two must share '
            'VOXEL_SIZE and POINT_CLOUD_RANGE'
        )
 
        if self.logger is not None:
            self.logger.info(
                f'Per-branch point features: student '
                f'{self.point_feature_encoder.num_point_features} '
                f'{list(self.point_feature_encoder.used_feature_list)}, teacher '
                f'{self.num_point_features_tea} '
                f'{list(self.point_feature_encoder_tea.used_feature_list)}'
            )

    def get_lidar_tea(self, idx):
        lidar_file = self.root_split_path_tea / 'velodyne' / ('%s.bin' % idx)
        if not lidar_file.exists():
            raise FileNotFoundError(
                f"teacher cloud missing for frame {idx}: {lidar_file}\n"
                "The two roots must contain the same frame ids."
            )
        return np.fromfile(str(lidar_file), dtype=np.float32).reshape(-1, 4)

    def prepare_data(self, data_dict):
        """
        Loads the teacher cloud, hands both to the paired pipeline, then runs
        the per-branch stages (feature encoding + processing) twice.
        """
        if not self.training or data_dict.get('points', None) is None:
            return super().prepare_data(data_dict)

        data_dict['points_tea'] = self._load_teacher_points(data_dict)

        # --- student branch ----------------------
        data_dict = super().prepare_data(data_dict)

        if 'voxels_tea' in data_dict:
            return data_dict

        # --- teacher branch ----------------------
        tea_view = dict(data_dict)
        tea_view['points'] = data_dict.pop('points_tea')

        tea_view = self.point_feature_encoder_tea.forward(tea_view)
        tea_view = self.data_processor_tea.forward(tea_view)

        for key in TEACHER_KEYS:
            if key in tea_view:
                data_dict[key + '_tea'] = tea_view[key]

        return data_dict

    def _load_teacher_points(self, data_dict):
        """Loads the dense cloud and applies the same FOV crop as the parent."""
        frame_id = data_dict['frame_id']
        points_tea = self.get_lidar_tea(frame_id)

        if self.dataset_cfg.FOV_POINTS_ONLY:
            calib = data_dict['calib']
            img_shape = self.get_image_shape(frame_id)
            pts_rect = calib.lidar_to_rect(points_tea[:, 0:3])
            points_tea = points_tea[self.get_fov_flag(pts_rect, img_shape, calib)]

        return points_tea

    @staticmethod
    def collate_batch(batch_list, _unused=False):
        """
        Reuses the parent's collation by renaming the teacher keys to the
        canonical ones, collating a second time, and renaming back.
        """
        tea_keys = [k + '_tea' for k in TEACHER_KEYS]
 
        student_list = [
            {k: v for k, v in sample.items() if k not in tea_keys}
            for sample in batch_list
        ]
        ret = KittiDataset.collate_batch(student_list, _unused)
 
        if not any(k in batch_list[0] for k in tea_keys):
            return ret

        tea_list = [
            {key: sample[key + '_tea'] for key in TEACHER_KEYS if key + '_tea' in sample}
            for sample in batch_list
        ]
        tea_ret = KittiDataset.collate_batch(tea_list, _unused)
        for key in tea_ret:
            if key in tea_ret:
                ret[key + '_tea'] = tea_ret[key]

        return ret