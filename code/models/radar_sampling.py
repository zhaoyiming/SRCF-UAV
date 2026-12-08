"""Range- and velocity-weighted cross attention from the R50 fusion model."""
import torch
from torch import nn


class RangeAdaptiveRadarAggregation(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (embed_dim // num_heads) ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.sigma = nn.Parameter(torch.tensor(0.15))
        self.sigma_v = nn.Parameter(torch.tensor(0.15))
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, features):
        batch, count, channels = features.shape
        return features.view(batch, count, self.num_heads, channels // self.num_heads).transpose(1, 2)

    def forward(self, features, radar_features, boxes, radar_boxes):
        q = self.split_heads(self.q_proj(features))
        k = self.split_heads(self.k_proj(radar_features))
        v = self.split_heads(self.v_proj(radar_features))
        # xyz is normalized to the sensing volume. Velocity stays in m/s.
        distance = torch.cdist(boxes[..., :3], radar_boxes[..., :3])
        delta_v = torch.cdist(boxes[..., 8:10], radar_boxes[..., 8:10])
        spatial = (distance / 1.732).clamp(0, 1) / self.sigma.abs().clamp_min(1e-3)
        motion = 0.5 * (delta_v / 25.0).clamp(0, 1) / self.sigma_v.abs().clamp_min(1e-3)
        log_gate = ((-spatial - motion).exp() + 1e-6).log().unsqueeze(1)
        attention = self.dropout((q @ k.transpose(-2, -1) * self.scale + log_gate).softmax(-1))
        context = (attention @ v).transpose(1, 2).reshape_as(features)
        return self.norm(features + self.dropout(self.out_proj(context)))
