import argparse
from pathlib import Path

import yaml
from easydict import EasyDict

from pcdet.datasets.kitti import kitti_dataset as kitti_dataset_module
from pcdet.datasets.kitti.kitti_dataset import create_kitti_infos
kitti_dataset_module.Path = Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--cfg_file', type=str,
        default='kitti_dataset.yaml'
    )
    parser.add_argument(
        '--data_path', type=str,
        default='kitti'
    )
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    cfg_file = str(Path(__file__).resolve().parent.parent / 'cfgs' / 'dataset_configs' / args.cfg_file)
    data_path = 'data/' + args.data_path
    dataset_cfg = EasyDict(yaml.safe_load(open(cfg_file)))
    data_path = Path(data_path).resolve()

    create_kitti_infos(
        dataset_cfg=dataset_cfg,
        class_names=['Car'],
        data_path=data_path,
        save_path=data_path,
        workers=args.workers,
    )