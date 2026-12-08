import numpy as np
from mmdet.datasets.builder import PIPELINES
from mmdet3d.core.points import BasePoints


@PIPELINES.register_module()
class SampleRadarPoints:
    """Read the fixed-size radar sample already prepared in the info file."""

    def __init__(self, num_points=64, pts_dim=6):
        self.shape = (num_points, pts_dim)

    def __call__(self, results):
        points = results['points']
        if isinstance(points, dict):
            points = points['points']
        points = np.array(points, dtype=np.float32, copy=True)
        if points.shape != self.shape:
            raise ValueError(f"Expected radar points of shape {self.shape}, got {points.shape}")
        results['points'] = BasePoints(points, points_dim=self.shape[1])
        return results
