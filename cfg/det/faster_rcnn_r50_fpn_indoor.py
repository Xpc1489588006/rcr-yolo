"""Faster R-CNN (R50-FPN) on COCO-indoor -- unified 300-epoch comparison arm.

Self-contained mmdetection 3.x config (no _base_ into the mmdet repo, which
is not installed with pip). Protocol alignment with the RCR-YOLO 300-epoch
recipe:

* data / splits     : datasets/coco_indoor (identical to the YOLO comparison)
* epochs            : 300, early stop patience 50 on val mAP (EarlyStoppingHook,
                      mirroring Ultralytics patience=50)
* batch / input     : 64 images at 640x640 letterbox (keep-ratio resize +
                      Pad 114-gray, matching Ultralytics letterbox)
* optimizer         : framework-official SGD, lr linearly rescaled from the
                      stock batch-16 calibration (0.02) to batch 64 -> 0.08,
                      cosine decay to 0.01*lr (mirroring Ultralytics lrf=0.01);
                      mixed precision (AmpOptimWrapper) like the YOLO/RT-DETR arms
* checkpoint        : best-val-mAP checkpoint kept, mirroring best.pt
* seeds             : injected via CLI (--cfg-options randomness.seed=N)

Usage (det_cmp env):
    mmdet train cfg/det/faster_rcnn_r50_fpn_indoor.py \
        --work-dir runs/det/frcnn-s0 --cfg-options randomness.seed=0
Generate annotations first: tools/build_coco_ann_from_yolo.py
"""
default_scope = 'mmdet'

import os

import yaml

# Class list and dataset root come from the SAME yaml the YOLO arm trains on
# ($DATA, exported by slurm/det_train.sh), so the non-YOLO arms can never drift
# from it. COCO-indoor is the paper's 45 indoor categories (person, dining
# items, food, furniture, electronics, appliances, ...) on a 94,451 train /
# 3,970 val image subset (25,982 val boxes = the Hard-protocol buckets); the
# 8-class CUI vocabulary is a DIFFERENT dataset (indoor_coco_fitted) and must
# not be assumed here.
_DATA_YAML = os.environ.get('DATA', 'datasets/coco_indoor/coco_indoor.yaml')
with open(_DATA_YAML) as _f:
    _d = yaml.safe_load(_f)
data_root = _d['path']
if not os.path.isdir(data_root):  # yaml 'path' may be stale relative to cwd
    data_root = os.path.join(os.path.dirname(os.path.abspath(_DATA_YAML)), data_root)
data_root = data_root.rstrip('/') + '/'
classes = tuple(_d['names'])
num_classes = len(classes)
img_size = (640, 640)

model = dict(
    type='FasterRCNN',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5),
    rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[8],
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=1.0)),
    roi_head=dict(
        type='StandardRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            finest_scale=56),
        bbox_head=dict(
            type='Shared2FCBBoxHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=num_classes,
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2]),
            reg_class_agnostic=False,
            loss_cls=dict(
                type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            loss_bbox=dict(type='L1Loss', loss_weight=1.0))),
    train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.7,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                match_low_quality=True,
                ignore_iof_thr=-1),
            sampler=dict(
                type='RandomSampler',
                num=256,
                pos_fraction=0.5,
                neg_pos_ub=-1,
                add_gt_as_proposals=False),
            allowed_border=-1,
            pos_weight=-1,
            debug=False),
        rpn_proposal=dict(
            nms_pre=2000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=False,
                ignore_iof_thr=-1),
            sampler=dict(
                type='RandomSampler',
                num=512,
                pos_fraction=0.25,
                neg_pos_ub=-1,
                add_gt_as_proposals=True),
            pos_weight=-1,
            debug=False)),
    test_cfg=dict(
        rpn=dict(
            nms_pre=1000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        rcnn=dict(
            score_thr=0.05,
            nms=dict(type='nms', iou_threshold=0.5),
            max_per_img=100)))

# ---------------------------------------------------------------------------
# data: 640x640 letterbox, flip 0.5 (framework-default augmentation)
# ---------------------------------------------------------------------------
metainfo = dict(classes=classes)  # palette: mmdet's default palette for 45 classes

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=img_size, keep_ratio=True),
    dict(type='Pad', size=img_size,
         pad_val=dict(img=(114.0, 114.0, 114.0))),  # Ultralytics letterbox gray
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_size, keep_ratio=True),
    dict(type='Pad', size=img_size,
         pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor')),
]

train_dataloader = dict(
    batch_size=64,
    num_workers=8,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/train.json',
        data_prefix=dict(img_path=''),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        metainfo=metainfo))

val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img_path=''),
        test_mode=True,
        pipeline=test_pipeline,
        metainfo=metainfo))

test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric='bbox',
    format_only=False)
test_evaluator = val_evaluator

# ---------------------------------------------------------------------------
# schedule: 300 epochs, SGD lr=0.02*64/16=0.08 cosine->1% (lrf=0.01),
# 500-iter linear warmup (stock), early stop patience 50 on val mAP
# ---------------------------------------------------------------------------
max_epochs = 300
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1)  # every-epoch validation: Ultralytics-parity patience basis

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    type='AmpOptimWrapper',  # AMP: matches ultralytics default amp=True and the
    loss_scale='dynamic',     # RT-DETR --use-amp arm; batch-64 R50 fits an A40
    optimizer=dict(type='SGD', lr=0.08, momentum=0.9, weight_decay=0.0001),
    clip_grad=None)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False,
         begin=0, end=500),
    dict(type='CosineAnnealingLR', T_max=max_epochs, eta_min=0.0008,
         by_epoch=True, begin=0, end=max_epochs),
]

custom_hooks = [
    dict(type='EarlyStoppingHook',
         monitor='coco/bbox_mAP', patience=50, min_delta=0.00),
]

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=10,
        max_keep_ckpts=2,
        save_best='coco/bbox_mAP',
        rule='greater'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', num_workers_per_gpu=8),
    dist_cfg=dict(backend='nccl'))

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')

log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
# lr is already hand-rescaled to batch 64; keep auto scaling off
auto_scale_lr = dict(enable=False, base_batch_size=16)
randomness = dict(seed=None, deterministic=False)
