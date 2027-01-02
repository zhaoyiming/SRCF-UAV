import os
import mmcv
import numpy as np
from mmdet.datasets.builder import PIPELINES
from numpy.linalg import inv
from mmcv.runner import get_dist_info


def compose_lidar2img(
    ego2global_translation_curr,
    ego2global_rotation_curr,
    lidar2ego_translation_curr,
    lidar2ego_rotation_curr,
    sensor2global_translation_past,
    sensor2global_rotation_past,
    cam_intrinsic_past,
):

    R = sensor2global_rotation_past @ (inv(ego2global_rotation_curr).T @ inv(lidar2ego_rotation_curr).T)
    T = sensor2global_translation_past @ (inv(ego2global_rotation_curr).T @ inv(lidar2ego_rotation_curr).T)
    T -= (
        ego2global_translation_curr @ (inv(ego2global_rotation_curr).T @ inv(lidar2ego_rotation_curr).T)
        + lidar2ego_translation_curr @ inv(lidar2ego_rotation_curr).T
    )

    lidar2cam_r = inv(R.T)
    lidar2cam_t = T @ lidar2cam_r.T

    lidar2cam_rt = np.eye(4)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t

    viewpad = np.eye(4)
    viewpad[: cam_intrinsic_past.shape[0], : cam_intrinsic_past.shape[1]] = cam_intrinsic_past
    lidar2img = (viewpad @ lidar2cam_rt.T).astype(np.float32)

    return lidar2img


@PIPELINES.register_module()
class LoadMultiViewImageFromMultiSweeps(object):
    def __init__(self, sweeps_num=5, color_type='color', test_mode=False):
        self.sweeps_num = sweeps_num
        self.color_type = color_type
        self.test_mode = test_mode

        self.train_interval = [4, 8]
        self.test_interval = 6

        try:
            mmcv.use_backend('turbojpeg')
        except (ImportError, RuntimeError, OSError):
            # The Python binding may be installed without libturbojpeg.
            mmcv.use_backend('cv2')

    def load_offline(self, results):
        timestamp = results['img_timestamp'][0]
        frozen = results['sweeps'].get('strict_timegrid', False)
        previous = results['sweeps']['prev']
        if frozen:
            if self.sweeps_num != 3 or len(previous) != 3 or any('CAM_FRONT' not in v for v in previous):
                raise ValueError('Missing selected history')
            stamps = [round(timestamp * 1e6)] + [v['CAM_FRONT']['timestamp'] for v in previous]
            names = [os.path.basename(results['filename'][0])] + [
                os.path.basename(v['CAM_FRONT']['data_path']) for v in previous
            ]
            if (any(a <= b for a, b in zip(stamps, stamps[1:]))
                    or stamps[0] - stamps[-1] > 600_000 or len(set(names)) != len(names)):
                raise ValueError('Invalid strict history: duplicate, future, or out of window')
        else:
            results['sweeps']['prev'] = [
                sweep for sweep in previous if 'CAM_FRONT' in sweep
                and 0 <= timestamp - sweep['CAM_FRONT']['timestamp'] / 1e6 <= 0.5
            ]

        cam_types = ['CAM_FRONT']

        if len(results['sweeps']['prev']) == 0:
            for _ in range(self.sweeps_num):
                for j in range(len(cam_types)):
                    results['img'].append(results['img'][j])
                    results['img_timestamp'].append(results['img_timestamp'][j])
                    results['filename'].append(results['filename'][j])
                    results['lidar2img'].append(np.copy(results['lidar2img'][j]))
        else:
            if frozen:
                choices = range(self.sweeps_num)
            elif self.test_mode:
                interval = self.test_interval
                choices = [(k + 1) * interval - 1 for k in range(self.sweeps_num)]
            elif len(results['sweeps']['prev']) <= self.sweeps_num:
                pad_len = self.sweeps_num - len(results['sweeps']['prev'])
                choices = (
                    list(range(len(results['sweeps']['prev'])))
                    + [len(results['sweeps']['prev']) - 1] * pad_len
                )
            else:
                max_interval = len(results['sweeps']['prev']) // self.sweeps_num
                max_interval = min(max_interval, self.train_interval[1])
                min_interval = min(max_interval, self.train_interval[0])
                interval = np.random.randint(min_interval, max_interval + 1)
                choices = [(k + 1) * interval - 1 for k in range(self.sweeps_num)]

            for idx in sorted(list(choices)):
                sweep_idx = min(idx, len(results['sweeps']['prev']) - 1)
                sweep = results['sweeps']['prev'][sweep_idx]

                if len(sweep.keys()) < len(cam_types):
                    sweep = results['sweeps']['prev'][sweep_idx - 1]

                for sensor in cam_types:
                    results['img'].append(mmcv.imread(sweep[sensor]['data_path'], self.color_type))
                    results['img_timestamp'].append(sweep[sensor]['timestamp'] / 1e6)
                    results['filename'].append(os.path.relpath(sweep[sensor]['data_path']))
                    results['lidar2img'].append(
                        compose_lidar2img(
                            results['ego2global_translation'],
                            results['ego2global_rotation'],
                            results['lidar2ego_translation'],
                            results['lidar2ego_rotation'],
                            sweep[sensor]['sensor2global_translation'],
                            sweep[sensor]['sensor2global_rotation'],
                            sweep[sensor]['cam_intrinsic'],
                        )
                    )

        return results

    def __call__(self, results):
        if self.sweeps_num or results.get('sweeps', {}).get('strict_timegrid', False):
            return self.load_offline(results)
        return results
