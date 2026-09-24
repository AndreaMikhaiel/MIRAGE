# This file is adapted from OpenPCDet's tools/train.py
#   https://github.com/open-mmlab/OpenPCDet  (master, v0.6.0)
# Licensed under the Apache License, Version 2.0.
#
# Changes: --teacher_ckpt, the KD config pass, the frozen teacher, and the KD
# training loop. The trailing evaluation of the original is dropped: run
# test.py separately, which keeps this entry point to one job.

import _init_path
import argparse
import datetime
import glob
import os
from pathlib import Path

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils

import kd
from kd.builder import build_teacher_network
from kd.config import process_kd_config

from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_kd_utils import train_model_kd


def parse_config():
    parser = argparse.ArgumentParser(description='MIRAGE teacher-student training')
    parser.add_argument('--cfg_file', type=str, default=None, required=True)
    parser.add_argument('--teacher_ckpt', type=str, default=None,
                        help='checkpoint of the trained teacher (dense branch)')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--extra_tag', type=str, default='default')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to resume from')
    parser.add_argument('--pretrained_model', type=str, default=None)
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888)
    parser.add_argument('--sync_bn', action='store_true', default=False)
    parser.add_argument('--fix_random_seed', action='store_true', default=False)
    parser.add_argument('--ckpt_save_interval', type=int, default=1)
    parser.add_argument('--local_rank', type=int, default=None)
    parser.add_argument('--max_ckpt_save_num', type=int, default=30)
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False)
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--use_tqdm_to_record', action='store_true', default=False)
    parser.add_argument('--logger_iter_interval', type=int, default=50)
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300)
    parser.add_argument('--show_gpu_stat', action='store_true', default=False)
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER)

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    # ROOT_DIR points at the installed pcdet clone, so output/ would land there.
    cfg.ROOT_DIR = Path(__file__).resolve().parent.parent

    if not (cfg.get('KD', None) and cfg.KD.get('ENABLED', False)):
        raise ValueError(
            "this entry point is for KD runs: set KD.ENABLED: True, or use "
            "the stock train.py for a baseline."
        )

    # after cfg_from_list, so a --set override on KD.* is propagated too
    process_kd_config()

    if args.teacher_ckpt is None:
        args.teacher_ckpt = cfg.get('TEACHER_CKPT', None)
    if args.teacher_ckpt is None:
        raise ValueError('--teacher_ckpt (or TEACHER_CKPT in the config) is required')

    if args.pretrained_model is None:
        args.pretrained_model = cfg.get('PRETRAINED_MODEL', None)

    return args, cfg


def main():
    args, cfg = parse_config()

    if args.launcher == 'none':
        dist_train, total_gpus = False, 1
    else:
        if args.local_rank is None:
            args.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl')
        dist_train = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0
        args.batch_size = args.batch_size // total_gpus

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    if args.fix_random_seed:
        common_utils.set_random_seed(666 + cfg.LOCAL_RANK)

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / ('log_train_kd_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    logger.info('**********************Start logging**********************')
    logger.info('CUDA_VISIBLE_DEVICES=%s' % os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL'))
    for key, val in vars(args).items():
        logger.info('{:20} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    tb_log = SummaryWriter(log_dir=str(output_dir / 'tensorboard')) if cfg.LOCAL_RANK == 0 else None

    train_set, train_loader, train_sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size, dist=dist_train, workers=args.workers,
        logger=logger, training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)

    logger.info('Building the teacher >>>>>>')
    teacher_model = build_teacher_network(
        cfg, args.teacher_ckpt, train_set, dist=dist_train, logger=logger
    )

    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    start_epoch = it = 0
    last_epoch = -1
    if args.pretrained_model is not None:
        logger.info('Loading pretrained parameters >>>>>>')
        model.load_params_from_file(args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        it, start_epoch = model.load_params_with_optimizer(
            args.ckpt, to_cpu=dist_train, optimizer=optimizer, logger=logger)
        last_epoch = start_epoch + 1
    else:
        ckpt_list = glob.glob(str(ckpt_dir / '*checkpoint_epoch_*.pth'))
        if len(ckpt_list) > 0:
            ckpt_list.sort(key=os.path.getmtime)
            it, start_epoch = model.load_params_with_optimizer(
                ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger)
            last_epoch = start_epoch + 1

    model.train()
    if dist_train:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()],
            find_unused_parameters=False)
    logger.info(f'Trainable parameters: '
                f'{sum(p.numel() for p in model.parameters() if p.requires_grad)}')
    logger.info(f'Teacher parameters (frozen): '
                f'{sum(p.numel() for p in teacher_model.parameters())}')

    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=len(train_loader), total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION)

    logger.info('**********************Start KD training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    train_model_kd(
        model, teacher_model, optimizer, train_loader,
        lr_scheduler=lr_scheduler, optim_cfg=cfg.OPTIMIZATION, kd_cfg=cfg.KD,
        start_epoch=start_epoch, total_epochs=args.epochs, start_iter=it,
        rank=cfg.LOCAL_RANK, tb_log=tb_log, ckpt_save_dir=ckpt_dir,
        train_sampler=train_sampler, lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval, max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        use_amp=args.use_amp,
        use_logger_to_record=not args.use_tqdm_to_record,
        logger=logger, logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval,
        show_gpu_stat=args.show_gpu_stat, cfg=cfg,
    )

    if hasattr(train_set, 'use_shared_memory') and train_set.use_shared_memory:
        train_set.clean_shared_memory()

    logger.info('**********************End KD training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()
