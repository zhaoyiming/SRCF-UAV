"""Check keyframe and sweep projections with the R50 v2.0 calibration."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from loaders.camera_extrinsics import apply_camera_extrinsics
from loaders.pipelines.loading import compose_lidar2img


class TestCameraExtrinsics(unittest.TestCase):
    def test_keyframe_and_sweep_directions(self):
        calibration = Path(__file__).resolve().parents[1] / 'configs' / 'camera_extrinsics.json'
        poses = json.loads(calibration.read_text())['T_camera_from_local']
        names = ['active_playground_test1', 'active_playground_uav2_1']
        scenes = [dict(token=str(i), name=name) for i, name in enumerate(names)]
        samples = [dict(token='frame' + str(i), scene_token=str(i)) for i in range(len(names))]
        infos = [
            dict(token=row['token'], cams={'CAM_FRONT': {}}, sweeps=[{'CAM_FRONT': {}}])
            for row in samples
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tables = Path(tmp) / 'full'
            tables.mkdir()
            (tables / 'scene.json').write_text(json.dumps(scenes))
            (tables / 'sample.json').write_text(json.dumps(samples))
            apply_camera_extrinsics(infos, tmp, calibration)

        # These two camera poses share a rotation but have different translations.
        for info, pose in zip(infos, ('S2', 'S3')):
            expected = np.asarray(poses[pose])
            key = info['cams']['CAM_FRONT']
            camera_to_local = np.eye(4)
            camera_to_local[:3, :3] = key['sensor2lidar_rotation']
            camera_to_local[:3, 3] = key['sensor2lidar_translation']
            np.testing.assert_allclose(np.linalg.inv(camera_to_local), expected, atol=1e-6)
            for view in [info['cams'], *info['sweeps']]:
                cam = view['CAM_FRONT']
                actual = compose_lidar2img(
                    np.zeros(3), np.eye(3), np.zeros(3), np.eye(3),
                    cam['sensor2global_translation'], cam['sensor2global_rotation'], np.eye(3),
                )
                np.testing.assert_allclose(actual, expected, atol=1e-6)
