import math
import unittest

import numpy as np
import torch
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.core.points import BasePoints

from loaders.pipelines.transforms import GlobalRotScaleTransImage


class RadarAugmentationTest(unittest.TestCase):
    def test_boxes_radar_and_seed_velocities_share_a_frame(self):
        raw = torch.tensor([[1.0, 2.0, 3.0, 0.8, 0.4, 0.2, 0.0, -3.0, 2.0]])
        data = {
            'gt_bboxes_3d': LiDARInstance3DBoxes(raw.clone(), box_dim=9),
            'points': BasePoints(torch.tensor([[1.0, 2.0, 3.0, 19.0, -3.0, 2.0]]), points_dim=6),
            'valid_height': np.array([[1.0, 2.0, 3.0, -3.0, 2.0]], dtype=np.float32),
            'lidar2img': [np.eye(4)],
        }
        augment = GlobalRotScaleTransImage(rot_range=(math.pi / 2, math.pi / 2), scale_ratio_range=(2.0, 2.0))
        out = augment(data)
        expected = torch.tensor([[-4.0, -6.0]])
        torch.testing.assert_close(out['gt_bboxes_3d'].tensor[:, 7:9], expected)
        torch.testing.assert_close(out['points'].tensor[:, -2:], expected)
        np.testing.assert_allclose(out['valid_height'][:, -2:], expected.numpy(), atol=1e-6)
        self.assertEqual(out['points'].tensor[0, 3], 19.0)
