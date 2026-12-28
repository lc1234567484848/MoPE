import torch
import torch.nn as nn

from ultralytics.nn.modules.block import PSA
from ultralytics.nn.modules.conv import ChannelAttention, SpatialAttention


class SimpleExpert(nn.Module):
    def __init__(self, in_channels, out_channels, expand_ratio=2):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.conv(x)


class SpatialExpert(nn.Module):
    def __init__(self, in_ch, out_ch, expand_ratio=2):
        super().__init__()
        hid = int(in_ch * expand_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, hid, 1, bias=False),
            nn.BatchNorm2d(hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, 3, padding=1, groups=hid, bias=False),
            nn.BatchNorm2d(hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        return self.conv(x)


class MultiScaleExpert(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        hid = int(out_ch / 2)
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, hid, 1, bias=False),
            nn.BatchNorm2d(hid),
            nn.SiLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 5, padding=2, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, hid, 1, bias=False),
            nn.BatchNorm2d(hid),
            nn.SiLU(inplace=True),
        )
        self.conv7 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 7, padding=3, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, hid, 1, bias=False),
            nn.BatchNorm2d(hid),
            nn.SiLU(inplace=True),
        )
        self.project = nn.Sequential(nn.Conv2d(hid * 3, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        x3 = self.conv3(x)
        x5 = self.conv5(x)
        x7 = self.conv7(x)
        x_cat = torch.cat([x3, x5, x7], dim=1)
        return x + self.project(x_cat)


class CBAMExpert(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True)
        )
        self.channel_attention = ChannelAttention(out_ch)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        feat = self.conv(x)
        attn = self.channel_attention(feat)
        attn = self.spatial_attention(attn)
        return feat + attn


class PSAExpert(nn.Module):
    def __init__(self, in_ch, out_ch, e=0.5):
        super().__init__()
        assert in_ch == out_ch
        self.psa = PSA(in_ch, out_ch, e)

    def forward(self, x):
        x = x + self.psa(x)
        return x
