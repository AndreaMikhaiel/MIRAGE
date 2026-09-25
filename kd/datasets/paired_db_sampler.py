# Part of the MIRAGE framework.
# Author: Andrea Mikhaiel, 2026.
#
# Builds on OpenPCDet (https://github.com/open-mmlab/OpenPCDet), Apache 2.0.
# No OpenPCDet source file is modified: DataBaseSampler is subclassed and only
# __init__ and add_sampled_boxes_to_scene are overridden.

import pickle
from pathlib import Path

import numpy as np

from pcdet.datasets.augmentor.database_sampler import DataBaseSampler
from pcdet.utils import box_utils


class PairedDataBaseSampler(DataBaseSampler):
    """gt_sampling that pastes the same objects into both clouds of a pair."""

    def __init__(self, root_path, root_path_tea, sampler_cfg, class_names, logger=None):
        self.use_shared_memory = False
 
        if sampler_cfg.get('USE_SHARED_MEMORY', False):
            raise NotImplementedError(
                'USE_SHARED_MEMORY is not supported: one shared array holds one '
                'database, and here two are needed.'
            )
        if sampler_cfg.get('IMG_AUG_TYPE', None) is not None:
            raise NotImplementedError(
                'IMG_AUG_TYPE is not supported: the paired pipeline carries no images.'
            )
 
        self.root_path_tea = Path(root_path_tea).resolve()
        self.last_sampled = []
        self._check_teacher_db(sampler_cfg)
 
        super().__init__(root_path, sampler_cfg, class_names, logger)
 
        self._pair_with_teacher_db()
        self._rebuild_sample_groups()

    def _check_teacher_db(self, sampler_cfg):
        """Fails before the student database is loaded, so the message is not buried."""
        for rel in sampler_cfg.DB_INFO_PATH:
            if not (self.root_path_tea / rel).exists():
                raise FileNotFoundError(
                    f'missing {self.root_path_tea / rel}\n'
                    'Shared gt_sampling needs the object database on the teacher root '
                    'too. Run create_kitti_infos on the dense dataset.'
                )

    def _load_teacher_db_infos(self):
        infos_by_class = {c: [] for c in self.class_names}
        for rel in self.sampler_cfg.DB_INFO_PATH:
            with open(str(self.root_path_tea / rel), 'rb') as f:
                infos = pickle.load(f)
            for c in self.class_names:
                infos_by_class[c].extend(infos[c])

        for func_name, val in self.sampler_cfg.PREPARE.items():
            infos_by_class = getattr(self, func_name)(infos_by_class, val)
        return infos_by_class

    def _pair_with_teacher_db(self):
        """
        Keeps only objects present in both databases and records the teacher's
        point count, which add_sampled_boxes_to_scene needs to read the file.
        """
        tea_infos = self._load_teacher_db_infos()

        for c in self.class_names:
            lookup = {info['path']: info for info in tea_infos[c]}
            paired = []
            for info in self.db_infos[c]:
                match = lookup.get(info['path'])
                if match is None:
                    continue
                if not np.allclose(info['box3d_lidar'][:7], match['box3d_lidar'][:7], atol=1e-4):
                    raise ValueError(
                        f"{info['path']} has different geometry in the two databases; "
                        'the two roots must share the KITTI label files.'
                    )
                info = dict(info)
                info['num_points_in_gt_tea'] = match['num_points_in_gt']
                paired.append(info)

            if self.logger is not None:
                self.logger.info(
                    'Paired gt_database %s: %d => %d (present in both roots)'
                    % (c, len(self.db_infos[c]), len(paired))
                )
            if len(paired) == 0:
                raise ValueError(
                    f'no {c} object survives the intersection of the two databases'
                )
            self.db_infos[c] = paired

    def _rebuild_sample_groups(self):
        """super().__init__ sized the shuffling state before the intersection."""
        for class_name, group in self.sample_groups.items():
            n = len(self.db_infos[class_name])
            group['pointer'] = n
            group['indices'] = np.arange(n)

    def _read_object(self, root_path, info, num_points_in_gt):
        file_path = root_path / info['path']
        num_features = self.sampler_cfg.NUM_POINT_FEATURES
        obj_points = np.fromfile(str(file_path), dtype=np.float32).reshape([-1, num_features])
        if obj_points.shape[0] != num_points_in_gt:
            obj_points = np.fromfile(str(file_path), dtype=np.float64).reshape(-1, num_features)
        assert obj_points.shape[0] == num_points_in_gt, (
            f'{file_path}: {obj_points.shape[0]} points, database says {num_points_in_gt}'
        )
        return obj_points

    def add_sampled_boxes_to_scene(self, data_dict, sampled_gt_boxes, total_valid_sampled_dict,
                                   mv_height=None, sampled_gt_boxes2d=None):
        if 'points_tea' not in data_dict:
            return super().add_sampled_boxes_to_scene(
                data_dict, sampled_gt_boxes, total_valid_sampled_dict, mv_height, sampled_gt_boxes2d
            )

        gt_boxes_mask = data_dict['gt_boxes_mask']
        gt_boxes = data_dict['gt_boxes'][gt_boxes_mask]
        gt_names = data_dict['gt_names'][gt_boxes_mask]
        points = data_dict['points']
        points_tea = data_dict['points_tea']

        use_road_plane = self.sampler_cfg.get('USE_ROAD_PLANE', False)
        if use_road_plane and mv_height is None:
            # One shift, computed once, applied to both branches.
            sampled_gt_boxes, mv_height = self.put_boxes_on_road_planes(
                sampled_gt_boxes, data_dict['road_plane'], data_dict['calib']
            )
            data_dict.pop('calib')
            data_dict.pop('road_plane')

        obj_list, obj_list_tea = [], []
        for idx, info in enumerate(total_valid_sampled_dict):
            shift = info['box3d_lidar'][:3].astype(np.float32)
            dz = mv_height[idx] if use_road_plane else 0.0

            for root, count, out in (
                (self.root_path, info['num_points_in_gt'], obj_list),
                (self.root_path_tea, info['num_points_in_gt_tea'], obj_list_tea),
            ):
                obj_points = self._read_object(root, info, count)
                obj_points[:, :3] += shift
                obj_points[:, 2] -= dz
                out.append(obj_points)

        obj_points = np.concatenate(obj_list, axis=0)
        obj_points_tea = np.concatenate(obj_list_tea, axis=0)
        sampled_gt_names = np.array([x['name'] for x in total_valid_sampled_dict])

        # Same enlarged boxes carve the same hole in both clouds.
        large_sampled_gt_boxes = box_utils.enlarge_box3d(
            sampled_gt_boxes[:, 0:7], extra_width=self.sampler_cfg.REMOVE_EXTRA_WIDTH
        )
        points = np.concatenate([
            obj_points[:, :points.shape[-1]],
            box_utils.remove_points_in_boxes3d(points, large_sampled_gt_boxes),
        ], axis=0)
        points_tea = np.concatenate([
            obj_points_tea[:, :points_tea.shape[-1]],
            box_utils.remove_points_in_boxes3d(points_tea, large_sampled_gt_boxes),
        ], axis=0)

        data_dict['gt_boxes'] = np.concatenate([gt_boxes, sampled_gt_boxes], axis=0)
        data_dict['gt_names'] = np.concatenate([gt_names, sampled_gt_names], axis=0)
        data_dict['points'] = points
        data_dict['points_tea'] = points_tea

        # Record of the last paste, for the checks. Kept on the instance and not
        # in data_dict, which is collated and must stay free of ragged extras.
        self.last_sampled = [x['path'] for x in total_valid_sampled_dict]

        return data_dict
