"""CPU regressions for reading SRCF-UAV's archived MMDet3D 0.x box layout."""
import unittest
from unittest.mock import patch

import numpy as np
from mmdet3d.datasets import NuScenesDataset

from loaders.nuscenes_dataset import CustomNuScenesDataset


class TestAnnotationBoxes(unittest.TestCase):
    def read_boxes(self, info, legacy):
        reader = object.__new__(CustomNuScenesDataset)
        reader.legacy_box_convention = legacy
        with patch.object(NuScenesDataset, 'load_annotations', return_value=[info.copy()]):
            return reader.load_annotations('fixture.pkl')[0]

    def test_legacy_dimensions_and_signed_annotation_velocity(self):
        boxes = np.array([[1.0, 2.0, 3.0, 0.81, 0.67, 0.43, -1.2]], dtype=np.float32)
        original = boxes.copy()
        velocity = np.array([[-3.5, 2.25]], dtype=np.float32)
        ann = self.read_boxes({'gt_boxes': boxes, 'gt_velocity': velocity}, True)
        np.testing.assert_array_equal(ann['gt_boxes'][:, :3], boxes[:, :3])
        np.testing.assert_array_equal(ann['gt_boxes'][:, 3:6], boxes[:, [4, 3, 5]])
        np.testing.assert_allclose(ann['gt_boxes'][:, 6], -boxes[:, 6] - np.pi / 2)
        np.testing.assert_array_equal(ann['gt_velocity'], [[-3.5, 2.25]])
        np.testing.assert_array_equal(boxes, original)

    def test_modern_empty_and_unlabelled_inputs(self):
        boxes = np.array([[0.0, 0.0, 0.0, 0.67, 0.81, 0.43, 0.2]], dtype=np.float32)
        np.testing.assert_array_equal(self.read_boxes({'gt_boxes': boxes}, False)['gt_boxes'], boxes)
        self.assertEqual(self.read_boxes({'gt_boxes': boxes[:0]}, True)['gt_boxes'].shape, (0, 7))
        self.assertNotIn('gt_boxes', self.read_boxes({}, True))


if __name__ == '__main__':
    unittest.main()
