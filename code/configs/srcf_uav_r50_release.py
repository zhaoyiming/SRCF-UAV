"""Configuration used for the released 36-epoch R50 checkpoints."""

_base_ = './srcf_uav_r50.py'

custom_imports = dict(imports=['models.torch_focal_loss'], allow_failed_imports=False)
model = dict(pts_bbox_head=dict(loss_cls=dict(type='TorchFocalLoss')))
data = dict(workers_per_gpu=4)
