"""Apply the fixed SRCF-UAV camera poses to keyframes and their camera sweeps."""
import json
from pathlib import Path

import numpy as np


def apply_camera_extrinsics(infos, data_root, calibration):
    """Update the camera fields in memory. SRCF-UAV uses identity ego poses."""
    params = json.loads(Path(calibration).read_text())
    # In these indexes, local, LiDAR and global coordinates share the same axes and origin.
    camera_to_local = {
        name: np.linalg.inv(np.asarray(matrix, dtype=np.float64))
        for name, matrix in params['T_camera_from_local'].items()
    }
    tables = Path(data_root) / 'full'
    scenes = {row['token']: row['name'] for row in json.loads((tables / 'scene.json').read_text())}
    samples = {row['token']: row['scene_token'] for row in json.loads((tables / 'sample.json').read_text())}
    for info in infos:
        scene = scenes[samples[info['token']]]
        pose = camera_to_local[params['recordings'][scene]]
        rotation, translation = pose[:3, :3], pose[:3, 3]
        # Keyframes use column vectors for LiDAR. The sweep loader uses row
        # vectors for global rotation, including earlier keyframes it reuses.
        front = info['cams']['CAM_FRONT']
        front['sensor2lidar_rotation'] = rotation.astype(np.float32)
        front['sensor2lidar_translation'] = translation.astype(np.float32)
        for view in [info['cams'], *info['sweeps']]:
            cam = view['CAM_FRONT']
            cam['sensor2global_rotation'] = rotation.T.copy()
            cam['sensor2global_translation'] = translation.copy()
