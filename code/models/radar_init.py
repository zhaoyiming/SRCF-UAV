"""Map radar feature rows into the normalized query-box representation."""


def seed_boxes(boxes, points, pc_range, start=0):
    """Seed xyz and signed vx, vy. Both archived layouts end in vx, vy."""
    n = min(points.shape[-2], max(0, boxes.shape[-2] - start))
    if n == 0:
        return boxes
    if points.shape[-1] not in (5, 6):
        raise ValueError("Expected xyz, optional intensity, and planar velocity")
    rows = points[..., :n, :]
    limits = rows.new_tensor(pc_range)
    xyz = (rows[..., :3] - limits[:3]) / (limits[3:] - limits[:3])
    result = boxes.clone()
    result[..., start : start + n, :3] = xyz.clamp(1e-4, 1 - 1e-4)
    result[..., start : start + n, 8:10] = rows[..., -2:]
    return result
