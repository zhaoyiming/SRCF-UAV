import os


seed = 42


dataset_type = 'CustomNuScenesDataset'
dataset_root = os.environ.get('SRCF_DATA_ROOT', 'data/nuscenes')
info_dir = os.environ.get('SRCF_INFO_DIR', os.path.join(dataset_root, 'full', 'sparseonly'))

input_modality = dict(use_lidar=False, use_camera=True, use_radar=True, use_map=False, use_external=True)

class_names = ['uav.drone']

# If point cloud range is changed, the models should also change their point
point_cloud_range = [-25.6, -25.6, 0.0, 25.6, 25.6, 10]
voxel_size = [0.2, 0.2, 10]
post_center_range = [-30, -30, -5.0, 30, 30, 15.0]  # nms阶段粗过滤
grid_size = [256, 256, 1]  # 可按实际需求取整
code_weight = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
radar_point_num = 64

embed_dims = 256
num_layers = 5
num_query = 900
num_frames = 4
num_levels = 4
num_points = 8

img_backbone = dict(
    type='ResNet',
    depth=50,
    num_stages=4,
    out_indices=(0, 1, 2, 3),
    frozen_stages=1,
    norm_cfg=dict(type='BN2d', requires_grad=True),
    norm_eval=True,
    style='pytorch',
    with_cp=False,
)

img_neck = dict(type='FPN', in_channels=[256, 512, 1024, 2048], out_channels=embed_dims, num_outs=num_levels)
img_norm_cfg = dict(mean=[123.675, 116.280, 103.530], std=[58.395, 57.120, 57.375], to_rgb=True)


radar_backbone = dict(type='PointWiseMLP', in_dim=6, embed_dim=256, hidden_dims=(64, 128))

model = dict(
    type='SRCFUAV',
    data_aug=dict(
        img_color_aug=True,  # Move some augmentations to GPU
        img_norm_cfg=img_norm_cfg,
        img_pad_cfg=dict(size_divisor=32),
    ),
    stop_prev_grad=0,
    img_backbone=img_backbone,
    img_neck=img_neck,
    pts_backbone=radar_backbone,
    pts_bbox_head=dict(
        type='SparseBEVHead_radarquery',
        num_classes=1,
        in_channels=embed_dims,
        num_query=num_query,
        query_denoising=True,
        query_denoising_groups=10,
        code_size=10,
        code_weights=code_weight,
        sync_cls_avg_factor=True,
        transformer=dict(
            type='SparseBEVTransformer_radarquery',
            embed_dims=embed_dims,
            num_frames=num_frames,
            num_points=num_points,
            num_layers=num_layers,
            num_levels=num_levels,
            num_classes=1,
            code_size=10,
            pc_range=point_cloud_range,
            num_cams=1,
        ),
        bbox_coder=dict(
            type='NMSFreeCoder',
            post_center_range=post_center_range,
            pc_range=point_cloud_range,
            max_num=300,
            voxel_size=voxel_size,
            score_threshold=0.05,
            num_classes=1,
        ),
        positional_encoding=dict(
            type='SinePositionalEncoding', num_feats=embed_dims // 2, normalize=True, offset=-0.5
        ),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0),
    ),
    train_cfg=dict(
        pts=dict(
            grid_size=grid_size,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            out_size_factor=4,
            assigner=dict(
                type='HungarianAssigner3D',
                cls_cost=dict(type='FocalLossCost', weight=2.0),
                reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
                iou_cost=dict(type='IoUCost', weight=0.0),
            ),
        )
    ),
)
ida_aug_conf = {
    'resize_lim': (0.38, 0.55),
    'final_dim': (320, 832),
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 1080,
    'W': 1920,
    'rand_flip': True,
}

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='SampleRadarPoints', num_points=radar_point_num, pts_dim=6),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames - 1),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=True),
    dict(type='GlobalRotScaleTransImage', rot_range=[-0.3925, 0.3925], scale_ratio_range=[0.95, 1.05]),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect3D',
        keys=['gt_bboxes_3d', 'gt_labels_3d', 'img', 'points'],
        meta_keys=(
            'filename',
            'ori_shape',
            'img_shape',
            'pad_shape',
            'lidar2img',
            'img_timestamp',
            'valid_height',
        ),
    ),
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='SampleRadarPoints', num_points=radar_point_num, pts_dim=6),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames - 1, test_mode=True),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=False),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1920, 1080),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
            dict(
                type='Collect3D',
                keys=['img', 'points'],
                meta_keys=(
                    'filename',
                    'box_type_3d',
                    'ori_shape',
                    'img_shape',
                    'pad_shape',
                    'lidar2img',
                    'img_timestamp',
                    'valid_height',
                ),
            ),
        ],
    ),
]

data = dict(
    workers_per_gpu=8,
    train=dict(
        type=dataset_type,
        legacy_box_convention=True,
        data_root=dataset_root,
        ann_file=info_dir + '/nuscenes_infos_train_mingfusion_sweep.pkl',
        pipeline=train_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=False,
        use_valid_flag=True,
        box_type_3d='LiDAR',
    ),
    val=dict(
        type=dataset_type,
        legacy_box_convention=True,
        data_root=dataset_root,
        ann_file=info_dir + '/nuscenes_infos_val_mingfusion_sweep.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR',
    ),
    test=dict(
        type=dataset_type,
        legacy_box_convention=True,
        data_root=dataset_root,
        ann_file=info_dir + '/nuscenes_infos_val_mingfusion_sweep.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR',
    ),
)


gpu_num = 2
total_epochs = 36
batch_size = 16
sample_per_epoch = 1000

optimizer = dict(
    type='AdamW',
    lr=2e-4,
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.1),
            'sampling_offset': dict(lr_mult=0.1),
        }
    ),
    weight_decay=0.01,
)
optimizer_config = dict(
    type='Fp16OptimizerHook',
    loss_scale=512.0,
    grad_clip=dict(max_norm=35, norm_type=2),
)

lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=sample_per_epoch,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
)


load_from = os.environ.get('SRCF_PRETRAIN')


revise_keys = [('backbone', 'img_backbone')]

resume_from = None
checkpoint_config = dict(interval=2, max_keep_ckpts=5)
eval_config = dict(interval=2)
debug = False

log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
