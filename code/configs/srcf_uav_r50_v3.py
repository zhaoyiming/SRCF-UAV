"""R50 v3.0 with fixed four-frame inputs and disjoint RGB and radar files."""

_base_ = './srcf_uav_r50_release.py'

gpu_num = 1
speed_mode = 'resident'
keep_best = True
optimizer = dict(type='GroupedAdamW')
data = dict(
    workers_per_gpu=8,
    train=dict(strict_timegrid=True),
    val=dict(strict_timegrid=True),
    test=dict(strict_timegrid=True),
)
