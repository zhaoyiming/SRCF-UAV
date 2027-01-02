"""Equivalence checks for the SRCF R50 training shortcuts."""
import unittest
from pathlib import Path

import torch
from mmcv import Config
from mmdet3d.models import build_model

import models
from models.sparsebev_transformer_radarquery import SparseBEVSelfAttention


def make_head(device):
    cfg = Config.fromfile(str(Path(__file__).resolve().parents[1] / 'configs/srcf_uav_r50_v3.py'))
    return build_model(cfg.model).pts_bbox_head.to(device)


def targets(head, scores, boxes, gt_boxes, gt_labels, fast):
    if fast:
        return head.single_gt_targets(scores, boxes, gt_boxes, gt_labels)
    old = head.get_targets(list(scores), list(boxes), gt_boxes, gt_labels)
    return tuple(torch.cat(t) for t in old[:4]) + old[4:]


def compare_loss(head, scores, boxes, gt_boxes, gt_labels, fast):
    head.fast_single_gt = fast
    scores = scores.detach().requires_grad_()
    boxes = boxes.detach().requires_grad_()
    losses = head.loss_single(scores, boxes, gt_boxes, gt_labels)
    grads = torch.autograd.grad(sum(losses).sum(), (scores, boxes))
    return tuple(x.detach() for x in losses) + grads


class TestSpeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(422)
        cls.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        cls.head = make_head(cls.device)

    def test_matching(self):
        device = self.device
        boxes = torch.randn(8, 900, 10, device=device)
        scores = torch.randn(8, 900, 1, device=device)
        labels = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(8)]
        gt = [torch.rand(1, 9, device=device) + 0.25 for _ in range(8)]
        for case in ('normal', 'tie', 'nonfinite', 'empty', 'multi'):
            if case == 'tie':
                boxes[0].fill_(0.)
                scores[0].fill_(0.)
            if case == 'nonfinite':
                boxes[1, 0, 0] = torch.inf
                scores[2, 3, 0] = torch.nan
            if case in ('empty', 'multi'):
                boxes.nan_to_num_(posinf=0.)
                scores.nan_to_num_()
                n = 0 if case == 'empty' else 2
                gt[2] = gt[1].repeat(n, 1)
                labels[2] = labels[1].repeat(n)
            args = (self.head, scores, boxes, gt, labels)
            if case not in ('empty', 'multi'):
                torch.testing.assert_close(targets(*args, False), targets(*args, True),
                                           rtol=0, atol=0, equal_nan=True)
            if case != 'nonfinite':
                torch.testing.assert_close(compare_loss(*args, False), compare_loss(*args, True),
                                           rtol=0, atol=0, equal_nan=True)

    def test_adamw_step_and_resume(self):
        from r50_speed import GroupedAdamW
        def make(cls):
            params = [torch.nn.Parameter(torch.arange(i + 3, dtype=torch.float32, device=self.device))
                      for i in range(10)]
            opt = cls([dict(params=[p], lr=.001 if i % 3 else .0001) for i, p in enumerate(params)])
            for step in range(4):
                for i, p in enumerate(params):
                    p.grad = torch.sin(p + step) if i != 3 else None
                opt.step()
            return params, opt
        ref, old = make(torch.optim.AdamW)
        fast, new = make(GroupedAdamW)
        torch.testing.assert_close(fast, ref, rtol=0, atol=0)
        torch.testing.assert_close(new.state_dict(), old.state_dict(), rtol=0, atol=0)
        self.assertEqual(len(new.param_groups), len(ref))
        old.load_state_dict(new.state_dict())

    def test_distance(self):
        layer = self.head.transformer.decoder.decoder_layer.self_attn
        boxes = torch.randn(2, 910, 10, device=self.device)
        layer.fast_path = False
        old = layer.calc_bbox_dists(boxes)
        layer.fast_path = True
        torch.testing.assert_close(old, layer.calc_bbox_dists(boxes), rtol=0, atol=0)

    def test_activation_recompute(self):
        layer = SparseBEVSelfAttention(embed_dims=16, num_heads=4, dropout=.1, pc_range=[0]*3+[1]*3)
        layer.to(self.device).train()
        boxes = torch.rand(2, 32, 10, device=self.device)
        mask = torch.zeros(32, 32, dtype=torch.bool, device=self.device)
        mask[2:, :2] = True
        feat = torch.randn(2, 32, 16, device=self.device, requires_grad=True)
        def run(fast):
            layer.use_checkpoint = not fast
            layer.fast_path = fast
            torch.manual_seed(102)
            out = layer(boxes, feat, mask)
            return (out.detach(),) + torch.autograd.grad(out.sum(), (feat,) + tuple(layer.parameters()))
        torch.testing.assert_close(run(False), run(True), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
