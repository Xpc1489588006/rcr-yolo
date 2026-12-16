"""Faster R-CNN arm under mmdetection's native "1x" recipe.

12 epochs with the step LR schedule (x0.1 at epochs 8 and 11) -- the canonical
published baseline protocol (R50-FPN 1x = 37.4 AP on COCO). It is the
native-length reference for the unified 300-epoch cosine run (the default
config), whose val mAP peaked at epoch 31 and then declined monotonically to
0.187 by epoch 300: Faster R-CNN's default RandomResize + RandomFlip
augmentation does not carry a 300-epoch schedule at lr >= 0.04 the way the
YOLO (mosaic/mixup) and RT-DETR (denoising) recipes do.

Selected via SCHED=step1x in slurm/det_train.sh; MAX_EPOCHS=12 there gives the
run its own work dir (runs/det/frcnn-s0-e12), so the formal 300-epoch run is
untouched.
"""

# Same read_base() block as the base config. mmengine classifies a config that
# uses read_base() (or non-builtin imports) as a "lazy import" config and
# rejects inheritance chains of mixed types ("The configuration file type in
# the inheritance chain must match ..." -- job 25184 died on exactly this),
# so the 1x sub-config has to be lazy too. The names re-exported here are the
# very same values the base already inherits.
with read_base():
    from .base_indoor import data_root, classes, num_classes

_base_ = ['./faster_rcnn_r50_fpn_indoor.py']

# also enforced through --cfg-options (MAX_EPOCHS); kept here so the file is
# self-describing
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=12, val_interval=1)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False,
         begin=0, end=500),
    dict(type='MultiStepLR', begin=0, end=12, milestones=[8, 11], gamma=0.1),
]
