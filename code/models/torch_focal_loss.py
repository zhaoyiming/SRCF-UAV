import torch.nn.functional as F
from mmdet.models import LOSSES
from mmdet.models.losses.focal_loss import FocalLoss, py_focal_loss_with_prob, py_sigmoid_focal_loss


@LOSSES.register_module()
class TorchFocalLoss(FocalLoss):
    """Run MMDetection's PyTorch focal loss on GPUs without the MMCV focal loss kernel."""

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        if self.activated:
            loss_fn = py_focal_loss_with_prob
        else:
            # The extra class represents background, with all foreground targets zero.
            num_classes = pred.size(1)
            target = F.one_hot(target, num_classes=num_classes + 1)[:, :num_classes]
            loss_fn = py_sigmoid_focal_loss

        return self.loss_weight * loss_fn(
            pred,
            target,
            weight,
            gamma=self.gamma,
            alpha=self.alpha,
            reduction=reduction_override or self.reduction,
            avg_factor=avg_factor,
        )
