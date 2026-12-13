# MIRAGE

[![Thesis](https://img.shields.io/badge/Thesis-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](https://andreamikhaiel.github.io/portfolio-andrea-mikhaiel/assets/docs/2026_12_Mikhaiel_Thesis.pdf)
[![Executive Summary](https://img.shields.io/badge/Executive%20Summary-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](https://andreamikhaiel.github.io/portfolio-andrea-mikhaiel/assets/docs/2026_12_Mikhaiel_Executive%20Summary.pdf)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Andrea%20Mikhaiel-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/andrea-mikhaiel/)
[![Portfolio](https://img.shields.io/badge/Portfolio-visit-222222?logo=githubpages&logoColor=white)](https://andreamikhaiel.github.io/portfolio-andrea-mikhaiel/)
[![Built on OpenPCDet](https://img.shields.io/badge/built%20on-OpenPCDet-orange)](https://github.com/open-mmlab/OpenPCDet)

**Dense-to-sparse knowledge distillation for LiDAR 3D object detection.**

MIRAGE trains a 3D detector on *sparse* LiDAR scans (fewer beams, so lower inference cost) and uses a teacher trained on the *dense* scans of the same scenes to recover part of the accuracy the removed points carry. Teacher and student share the same architecture: only their input differs.

This repository contains the code of my Master's thesis, [*Efficient LiDAR 3D Object Detection via Dense-to-Sparse Knowledge Distillation*](https://andreamikhaiel.github.io/portfolio-andrea-mikhaiel/assets/docs/2026_12_Mikhaiel_Thesis.pdf) (Politecnico di Milano, 2026). It is built as an extension of [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).

## Pipeline

<p align="center">
  <img src="docs/pipeline.png" alt="MIRAGE pipeline" width="100%">
</p>

1. The dense scans are subsampled by removing whole lasers, so the result is still a valid LiDAR scan from a sensor with fewer beams (e.g. 64 → 32 → 16).
2. A teacher is trained on the dense scans and then frozen.
3. The student sees only the sparse scans and is trained with the detection loss plus a distillation loss towards the teacher. Data augmentation, including ground-truth sampling, is applied identically to both scans.
4. At inference time the teacher is discarded: the student is a plain OpenPCDet detector.

## Distillation strategies

| Detector | Strategy | What is distilled |
|---|---|---|
| **PointPillars** | Feature KD | BEV feature maps, compared cell by cell on the shared grid. Configurable region (`whole`, `gt`), per-cell weight (`uniform`, `log` density gap) and loss (`CosineLoss`, `NormMSELoss`, `MSELoss`, …) |
| | Label KD | Confident teacher detections added to the ground truth before anchor assignment |
| **PointRCNN** | Stage 1 (`POINT_KD`) | Point features and segmentation logits, with the teacher queried at the student's points |
| | Stage 2 (`ROI_KD`) | RoI features and confidence logits, with the teacher's RoI head run on the student's RoIs |

Each strategy is a list of entries in the `KD` block of the config, so several can be combined in one run. Annotated examples: [`pointpillar_kd.yaml`](tools/cfgs/kitti_models/pointpillar_kd.yaml), [`pointrcnn_kd.yaml`](tools/cfgs/kitti_models/pointrcnn_kd.yaml).

## Repository structure

```
MIRAGE/
├── kd/                      # the framework, registered into OpenPCDet at import
│   ├── datasets/            # paired dataset, synchronised augmentation and GT sampling
│   ├── losses/              # feature, label, point and RoI distillation losses
│   ├── models/              # PointPillarKD, PointRCNNKD and their heads
│   ├── builder.py           # frozen teacher construction and checkpoint checks
│   ├── config.py            # KD config validation
│   └── forward.py           # one teacher-student training step
└── tools/
    ├── cfgs/                # dataset and model configs
    ├── train.py             # baseline / teacher training
    ├── train_kd.py          # teacher-student training
    └── test.py              # evaluation
```

No OpenPCDet source file is modified: MIRAGE subclasses its datasets, detectors and heads, and adds them to its registries.

## Getting started

### Requirements

A working [OpenPCDet installation](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/INSTALL.md) (`pcdet` importable, CUDA ops compiled). Then clone this repository; nothing else needs to be installed.

### Data

MIRAGE reads two KITTI-format roots with the same frame ids: the sparse one for the student and the dense one for the teacher.

```
data/
├── kitti/           # sparse scans (student)
└── kitti_dense/     # dense scans (teacher)
```

Both need their own infos and ground-truth database, since GT sampling pastes the same objects into the two scans:

```bash
python tools/data_utils/create_kitti_infos.py --data_path kitti
python tools/data_utils/create_kitti_infos.py --data_path kitti_dense
```

The two roots are set by `DATA_PATH` and `DATA_PATH_TEA` in [`pairedkitti_dataset.yaml`](tools/cfgs/dataset_configs/pairedkitti_dataset.yaml). Teacher and student may also use different point features (`POINT_FEATURE_ENCODING_TEA`), e.g. a geometry-only teacher.

### Training and evaluation

All commands are run from `tools/`.

```bash
cd tools

# 1. Teacher, on the dense scans
python train.py --cfg_file cfgs/kitti_models/pointpillar.yaml --extra_tag teacher

# 2. Student, distilled from the frozen teacher
python train_kd.py --cfg_file cfgs/kitti_models/pointpillar_kd.yaml \
    --teacher_ckpt ../output/kitti_models/pointpillar/teacher/ckpt/checkpoint_epoch_80.pth

# 3. Evaluation of the student, with the plain detector config
python test.py --cfg_file cfgs/kitti_models/pointpillar.yaml \
    --ckpt ../output/kitti_models/pointpillar_kd/default/ckpt/checkpoint_epoch_20.pth
```

For the teacher, point `DATA_PATH` of the dataset config to the dense root. The student checkpoint loads into the stock detector, so evaluation needs no MIRAGE-specific code: use the plain config with the same point features and classes as the student. PointRCNN works the same way with `pointrcnn.yaml` and `pointrcnn_kd.yaml`.

## Acknowledgements

MIRAGE is built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet). The files in `tools/` are adapted from it, and the framework relies on its datasets, detectors and CUDA operations. I thank its authors and contributors for making it openly available.

```bibtex
@misc{openpcdet2020,
    title        = {OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds},
    author       = {OpenPCDet Development Team},
    howpublished = {\url{https://github.com/open-mmlab/OpenPCDet}},
    year         = {2020}
}
```

I also thank my advisor, Prof. Giacomo Boracchi, and my co-advisor, Carlo Sgaravatti, for their guidance throughout the thesis.

## License

Released under the [Apache License 2.0](LICENSE), the same license as OpenPCDet.
