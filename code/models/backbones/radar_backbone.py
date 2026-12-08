import torch
import torch.nn as nn
from mmdet3d.models import BACKBONES


@BACKBONES.register_module()
class PointWiseMLP(nn.Module):
    """
    纯逐点 MLP：将 (B, N, 6) 映射到 (B, N, 256)
    无邻域／注意力操作，速度最快
    """

    def __init__(self, in_dim=6, embed_dim=256, hidden_dims=(64, 128)):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(last, h, bias=False), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            last = h
        layers.append(nn.Linear(last, embed_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        """
        x: (B, N, 6) 6 维原始雷达属性
        -> (B, N, 256)
        """
        B, N, _ = x.shape
        x = x.reshape(B * N, -1)  # BN × 6
        x = self.mlp(x)  # BN × 256
        x = x.view(B, N, -1)  # B × N × 256
        return x
