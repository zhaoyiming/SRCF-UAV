"""The v3 loader uses the same three selected images for training and evaluation."""
import unittest
from unittest.mock import patch

import numpy as np
from mmdet3d.datasets import NuScenesDataset

from loaders.nuscenes_dataset import CustomNuScenesDataset
from loaders.pipelines.loading import LoadMultiViewImageFromMultiSweeps


def sample():
    previous = [
        dict(CAM_FRONT=dict(timestamp=t, data_path=f'{t}.jpg', cam_intrinsic=np.eye(3),
                            sensor2global_rotation=np.eye(3), sensor2global_translation=np.zeros(3)))
        for t in (820000, 640000, 466067)
    ]
    return dict(sweeps=dict(prev=previous, strict_timegrid=True), img_timestamp=[1.0],
                filename=['current.jpg'], img=['current.jpg'], lidar2img=[np.eye(4)],
                ego2global_translation=np.zeros(3), ego2global_rotation=np.eye(3),
                lidar2ego_translation=np.zeros(3), lidar2ego_rotation=np.eye(3))


class TestTimeGrid(unittest.TestCase):
    def test_config_and_index_must_match(self):
        reader = object.__new__(CustomNuScenesDataset)
        reader.legacy_box_convention = True
        with patch.object(NuScenesDataset, 'load_annotations', return_value=[]):
            reader.metadata = dict(history_policy='strict_timegrid_v1', sweeps_num=3,
                                   velocity_convention='utm_grid_xy_mps_v2')
            with self.assertRaises(ValueError):
                reader.load_annotations('v3.pkl')
            reader.strict_timegrid = True
            self.assertEqual(reader.load_annotations('v3.pkl'), [])
            reader.metadata = {}
            with self.assertRaises(ValueError):
                reader.load_annotations('v2.pkl')

    def test_self_contained_history(self):
        reader = object.__new__(CustomNuScenesDataset)
        reader.strict_timegrid = True
        previous = sample()['sweeps']['prev']
        reader.data_infos = [{}, dict(sweeps=previous)]
        self.assertEqual(reader.collect_sweeps(1), previous)

    @patch('mmcv.imread', side_effect=lambda path, color: path)
    def test_frozen_frames(self, read):
        for test_mode in (False, True):
            load = LoadMultiViewImageFromMultiSweeps(sweeps_num=3, test_mode=test_mode)
            result = load(sample())
            self.assertEqual(result['img'], ['current.jpg', '820000.jpg', '640000.jpg', '466067.jpg'])
            self.assertEqual(result['img_timestamp'], [1.0, .82, .64, .466067])
            self.assertEqual(len(result['lidar2img']), 4)
        self.assertEqual(read.call_count, 6)

    @patch('mmcv.imread')
    def test_reject_malformed_history_before_reading(self, read):
        load = LoadMultiViewImageFromMultiSweeps(sweeps_num=3)
        for edit in (lambda seq: seq.pop(), lambda seq: seq.reverse(),
                     lambda seq: seq[0]['CAM_FRONT'].update(timestamp=1000001),
                     lambda seq: seq[1]['CAM_FRONT'].update(data_path='820000.jpg'),
                     lambda seq: seq[2]['CAM_FRONT'].update(timestamp=399999)):
            results = sample()
            edit(results['sweeps']['prev'])
            with self.assertRaises(ValueError):
                load(results)
        read.assert_not_called()
