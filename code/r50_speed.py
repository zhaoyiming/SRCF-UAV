"""Optional R50 execution changes. The default reproduces the release config."""
import torch
from mmcv.runner import OPTIMIZERS


@OPTIMIZERS.register_module()
class GroupedAdamW(torch.optim.AdamW):
    """Batch equivalent AdamW groups only inside step. Keep the checkpoint format."""
    def step(self, closure=None):
        if closure is not None:
            return super().step(closure)
        original = self.param_groups
        groups = {}
        for group in original:
            key = tuple((k, v) for k, v in group.items() if k != 'params')
            if key not in groups:
                groups[key] = dict(group, params=[])
            groups[key]['params'].extend(group['params'])
        self.param_groups = list(groups.values())
        try:
            return super().step()
        finally:
            self.param_groups = original


def configure(model, mode):
    """Keep all weights, model operations and training inputs intact."""
    assert mode in ('release', 'compact', 'resident')
    fast = mode != 'release'
    head = model.pts_bbox_head
    layer = head.transformer.decoder.decoder_layer
    head.fast_single_gt = fast
    layer.self_attn.fast_path = fast
    for block in (layer.self_attn, layer.sampling, layer.mixing):
        block.use_checkpoint = mode != 'resident'
