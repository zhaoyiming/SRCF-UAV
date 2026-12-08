import unittest

import torch

from models.radar_init import seed_boxes


class RadarQueriesTest(unittest.TestCase):
    def test_both_archive_layouts_and_multiple_samples(self):
        boxes = torch.zeros(2, 3, 10)
        rows = torch.tensor([[[2.0, 3.0, 4.0, -3.0, 2.0]], [[4.0, -1.0, 20.0, 6.0, -2.0]]])
        intensity = torch.full_like(rows[..., :1], 19)
        six = torch.cat((rows[..., :3], intensity, rows[..., 3:]), -1)
        for points in (rows, six):
            original = points.clone()
            out = seed_boxes(boxes, points, [0, 0, 0, 10, 10, 10], 1)
            torch.testing.assert_close(out[:, 1, 8:10], rows[:, 0, -2:])
            torch.testing.assert_close(out[0, 1, :3], torch.tensor([0.2, 0.3, 0.4]))
            self.assertTrue((out[:, 1, :3] > 0).all() and (out[:, 1, :3] < 1).all())
            self.assertTrue(torch.equal(points, original) and not boxes.any())
            self.assertFalse(out[:, [0, 2]].any())

    def test_empty_and_capacity(self):
        boxes = torch.zeros(3, 10)
        self.assertIs(seed_boxes(boxes, torch.empty(0, 5), [0] * 3 + [1] * 3), boxes)
        points = torch.ones(4, 5)
        self.assertEqual(seed_boxes(boxes, points, [0] * 3 + [1] * 3, 2).shape, boxes.shape)
