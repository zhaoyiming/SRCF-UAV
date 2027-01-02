import numpy as np
from mmdet.datasets import DATASETS
from mmdet3d.datasets import NuScenesDataset
from pyquaternion import Quaternion

from pathlib import Path

from .camera_extrinsics import apply_camera_extrinsics


@DATASETS.register_module()
class CustomNuScenesDataset(NuScenesDataset):
    strict_timegrid = False

    def __init__(self, *args, legacy_box_convention=False, camera_extrinsics=None,
                 strict_timegrid=False, **kwargs):
        if strict_timegrid and camera_extrinsics is not None:
            raise ValueError('R50 v3.0 indexes already include calibrated camera poses')
        self.strict_timegrid = strict_timegrid
        self.legacy_box_convention = legacy_box_convention
        super().__init__(*args, **kwargs)
        if camera_extrinsics is not None:
            if self.metadata.get('velocity_convention') != 'utm_grid_xy_mps_v2':
                raise ValueError('R50 v2.0 requires the velocity-v2 annotation indexes')
            apply_camera_extrinsics(self.data_infos, self.data_root, camera_extrinsics)

    def load_annotations(self, ann_file):
        infos = super().load_annotations(ann_file)
        metadata = getattr(self, 'metadata', {})
        if self.strict_timegrid != (metadata.get('history_policy') == 'strict_timegrid_v1'):
            raise ValueError('Index and configuration disagree about strict_timegrid')
        if self.strict_timegrid and (metadata.get('sweeps_num') != 3 or
                                     metadata.get('velocity_convention') != 'utm_grid_xy_mps_v2'):
            raise ValueError('R50 v3.0 requires three camera sweeps and velocity-v2 targets')
        for info in infos:
            for view in [info.get('cams', {})] + info.get('sweeps', []):
                for camera in view.values():
                    path = Path(camera['data_path'])
                    for folder in ('samples', 'sweeps'):
                        if folder in path.parts:
                            rel = Path(*path.parts[path.parts.index(folder) :])
                            camera['data_path'] = str(Path(self.data_root) / rel)
                            break
        if self.legacy_box_convention:
            for info in infos:
                boxes = info.get('gt_boxes')
                if boxes is None or not len(boxes):
                    continue
                # Archived PKLs store w,l,h and legacy yaw. Convert in the
                # LiDAR frame before the parent constructs its 1.x box object.
                boxes = boxes.copy()
                boxes[:, [3, 4]] = boxes[:, [4, 3]]
                boxes[:, 6] = -boxes[:, 6] - np.pi / 2
                info['gt_boxes'] = boxes
        return infos

    def collect_sweeps(self, index, into_past=60):
        if self.strict_timegrid:
            # Each v3 row contains the entire history selected for this sample.
            return self.data_infos[index]['sweeps']
        all_sweeps_prev = []
        curr_index = index
        while curr_index >= 0 and len(all_sweeps_prev) < into_past:
            curr_sweeps = self.data_infos[curr_index]['sweeps']
            if len(curr_sweeps) == 0:
                break
            all_sweeps_prev.extend(curr_sweeps)
            if curr_index == 0:
                break
            all_sweeps_prev.append(self.data_infos[curr_index - 1]['cams'])
            curr_index = curr_index - 1

        return all_sweeps_prev

    def get_data_info(self, index):
        info = self.data_infos[index]
        sweeps_prev = self.collect_sweeps(index)

        ego2global_translation = info['ego2global_translation']
        ego2global_rotation = info['ego2global_rotation']
        lidar2ego_translation = info['lidar2ego_translation']
        lidar2ego_rotation = info['lidar2ego_rotation']
        ego2global_rotation = Quaternion(ego2global_rotation).rotation_matrix
        lidar2ego_rotation = Quaternion(lidar2ego_rotation).rotation_matrix

        input_dict = dict(
            sample_idx=info['token'],
            sweeps={'prev': sweeps_prev, 'strict_timegrid': self.strict_timegrid},
            timestamp=info['timestamp'] / 1e6,
            ego2global_translation=ego2global_translation,
            ego2global_rotation=ego2global_rotation,
            lidar2ego_translation=lidar2ego_translation,
            lidar2ego_rotation=lidar2ego_rotation,
        )

        if self.modality['use_camera']:
            img_paths = []
            img_timestamps = []
            lidar2img_rts = []

            for _, cam_info in info['cams'].items():
                img_paths.append(cam_info['data_path'])
                img_timestamps.append(cam_info['timestamp'] / 1e6)

                # obtain lidar to image transformation matrix
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T

                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t

                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
                lidar2img_rt = viewpad @ lidar2cam_rt.T
                lidar2img_rts.append(lidar2img_rt)

            input_dict.update(
                dict(
                    img_filename=img_paths,
                    img_timestamp=img_timestamps,
                    lidar2img=lidar2img_rts,
                )
            )
        if self.modality['use_radar']:
            pts = info['radar_sweeps']['radar_ms_pts']

            input_dict.update(
                dict(
                    points=pts,
                )
            )
            input_dict.update(
                dict(
                    valid_height=info['radar_sweeps']['valid_height'],
                )
            )

        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos

        return input_dict

    def evaluate(self, results, metric='bbox', logger=None, jsonfile_prefix=None, **kwargs):
        from .evaluation import evaluate

        return evaluate(self, results, jsonfile_prefix)
