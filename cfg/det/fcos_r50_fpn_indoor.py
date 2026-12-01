"""FCOS (R50-FPN, anchor-free) on COCO-indoor -- unified 300-epoch comparison arm.

Self-contained mmdetection 3.x config; identical protocol skeleton to
faster_rcnn_r50_fpn_indoor.py (300 epochs / patience 50 / batch 64 /
640x640 letterbox / best-mAP checkpoint / SGD lr 0.08 cosine). The head is
FCOS head with centerness on the regression branch, focal loss and GIoU.
The class count comes from the dataset YAML. Classification loss runs in
FP32 inside AMP to avoid saturation in MMCV 2.1's FP16 focal-loss kernel.

Usage (det_cmp env):
    mmdet train cfg/det/fcos_r50_fpn_indoor.py \
        --work-dir runs/det/fcos-s0 --cfg-options randomness.seed=0
"""
# Pure-Python configs resolve imported classes when the type field is read.
# A string plus legacy custom_imports does not trigger that import here.
from tools.det_amp_losses import FP32FocalLoss

default_scope = 'mmdet'

# Same source of truth as faster_rcnn_r50_fpn_indoor.py: classes and dataset
# root are generated from the YOLO arm's yaml into .base_indoor.py (mmengine
# forbids plain `import` in configs) and read via read_base(). COCO-indoor is
# the paper's 45 indoor categories; never hardcode the class count (the 8-class
# indoor_coco_fitted vocabulary is a different dataset).
with read_base():
    from .base_indoor import data_root, classes, num_classes

img_size = (640, 640)

model = dict(
    type='FCOS',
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
        num_outs=5,
        relu_before_extra_convs=True),
    bbox_head=dict(
        type='FCOSHead',
        num_classes=num_classes,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        strides=[4, 8, 16, 32, 64],
        norm_on_bbox=True,
        centerness_on_reg=True,
        loss_cls=dict(
            type=FP32FocalLoss,
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='GIoULoss', loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)),
    train_cfg=dict(
        assigner=dict(type='ATSSAssigner', topk=9),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type='nms', iou_threshold=0.6),
        max_per_img=100))

# ---------------------------------------------------------------------------
# data: identical protocol skeleton to faster_rcnn_r50_fpn_indoor.py
# ---------------------------------------------------------------------------
metainfo = dict(classes=classes)  # palette: mmdet's default palette for 45 classes

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=img_size, keep_ratio=True),
    dict(type='Pad', size=img_size,
         pad_val=dict(img=(114.0, 114.0, 114.0))),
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
        data_prefix=dict(img=''),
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
        data_prefix=dict(img=''),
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
# schedule: same 300-epoch unified protocol as the Faster R-CNN arm
# ---------------------------------------------------------------------------
max_epochs = 300
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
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
    dict(type='CheckInvalidLossHook', interval=1),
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
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')

log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
auto_scale_lr = dict(enable=False, base_batch_size=16)
randomness = dict(seed=None, deterministic=False)
