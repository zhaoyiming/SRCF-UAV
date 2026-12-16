"""R50 v2.0 with updated camera extrinsics and velocity-v2 annotations."""

_base_ = './srcf_uav_r50_release.py'

gpu_num = 1
camera_extrinsics = '{{ fileDirname }}/camera_extrinsics.json'
data = dict(
    workers_per_gpu=8,
    train=dict(camera_extrinsics=camera_extrinsics),
    val=dict(camera_extrinsics=camera_extrinsics),
    test=dict(camera_extrinsics=camera_extrinsics),
)
