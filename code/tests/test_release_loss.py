import unittest
from pathlib import Path

import torch
from mmcv import Config
from mmdet.models import build_loss


class ReleaseLossTest(unittest.TestCase):
    def test_loss_and_gradients_match_mmdetection(self):
        configs = Path(__file__).resolve().parents[1] / 'configs'
        base = Config.fromfile(configs / 'srcf_uav_r50.py')
        release = Config.fromfile(configs / 'srcf_uav_r50_release.py')
        self.assertEqual(release.model.pts_bbox_head.loss_cls.type, 'TorchFocalLoss')

        def evaluate(cfg, device):
            loss_fn = build_loss(cfg.model.pts_bbox_head.loss_cls).to(device)
            logits = torch.tensor([[-1.5], [0.7], [-4.3], [2.3]], device=device, requires_grad=True)
            labels = torch.tensor([0, 1, 0, 1], device=device)
            weights = torch.tensor([1.0, 0.75, 0.0, 1.0], device=device)
            loss = loss_fn(logits, labels, weights, avg_factor=2)
            (grad,) = torch.autograd.grad(loss, logits)
            return loss.detach().cpu(), grad.cpu()

        reference = evaluate(base, 'cpu')
        actual = evaluate(release, 'cuda' if torch.cuda.is_available() else 'cpu')
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
