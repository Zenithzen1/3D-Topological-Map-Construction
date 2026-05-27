from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import RegularizationConfig


class ConvGnReLU(nn.Module):
    # GroupNorm. BN unstable at 2x2 spatial on small batches
    _NUM_GROUPS = 4

    def __init__(self, in_ch: int, out_ch: int, k: int = 3,
                 stride: int = 1, padding: int | None = None) -> None:
        super().__init__()
        if padding is None:
            padding = k // 2
        ng = min(self._NUM_GROUPS, out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride, padding, bias=False),
            nn.GroupNorm(ng, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpConvGnReLU(nn.Module):
    _NUM_GROUPS = 4

    def __init__(self, in_ch: int, out_ch: int, k: int = 3) -> None:
        super().__init__()
        ng = min(self._NUM_GROUPS, out_ch)
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, k, stride=2,
                               padding=k // 2, output_padding=1, bias=False),
            nn.GroupNorm(ng, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvGRU(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int,
                 kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        pad = kernel_size // 2
        self.gate_conv = nn.Conv2d(
            in_channels + hidden_channels, 2 * hidden_channels,
            kernel_size, padding=pad,
        )
        self.cand_conv = nn.Conv2d(
            in_channels + hidden_channels, hidden_channels,
            kernel_size, padding=pad,
        )

    def forward(
        self, x: torch.Tensor, h_prev: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if h_prev is None:
            h_prev = torch.zeros(
                x.size(0), self.hidden_channels, x.size(2), x.size(3),
                device=x.device, dtype=x.dtype,
            )
        combined = torch.cat([x, h_prev], dim=1)
        gates = torch.sigmoid(self.gate_conv(combined))
        z, r = gates.chunk(2, dim=1)
        cand_input = torch.cat([x, r * h_prev], dim=1)
        h_cand = torch.tanh(self.cand_conv(cand_input))
        h_new = (1.0 - z) * h_prev + z * h_cand
        return h_new


class RED(nn.Module):
    def __init__(
        self,
        in_channels: int,
        cfg: RegularizationConfig | None = None,
    ) -> None:
        super().__init__()
        if cfg is None:
            cfg = RegularizationConfig()
        proj = cfg.proj_channels
        e1, e2 = cfg.enc_channels
        k = cfg.gru_kernel_size
        self.input_proj = ConvGnReLU(in_channels, proj, 3, stride=1)
        self.enc1_conv = ConvGnReLU(proj, e1, 3, stride=2)
        self.enc1_gru  = ConvGRU(e1, e1, k)
        self.enc2_conv = ConvGnReLU(e1, e2, 3, stride=2)
        self.enc2_gru  = ConvGRU(e2, e2, k)
        self.dec1_up   = UpConvGnReLU(e2, e1, 3)
        self.dec1_gru  = ConvGRU(e1, e1, k)
        self.dec2_up   = UpConvGnReLU(e1, proj, 3)
        self.dec2_gru  = ConvGRU(proj, proj, k)
        self.output_conv = nn.Conv2d(proj, 1, 3, padding=1)

    def forward(
        self,
        cost_map: torch.Tensor,
        states: List[Optional[torch.Tensor]],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        s1, s2, s3, s4 = states
        x0 = self.input_proj(cost_map)
        e1 = self.enc1_conv(x0)
        s1 = self.enc1_gru(e1, s1)
        e2 = self.enc2_conv(s1)
        s2 = self.enc2_gru(e2, s2)
        # transposed conv can overshoot by 1 if H wasn't a clean power of 2. crop to skip
        d1 = self.dec1_up(s2)
        d1 = d1[:, :, : s1.shape[2], : s1.shape[3]]
        d1 = d1 + s1
        s3 = self.dec1_gru(d1, s3)
        d2 = self.dec2_up(s3)
        d2 = d2[:, :, : x0.shape[2], : x0.shape[3]]
        d2 = d2 + x0
        s4 = self.dec2_gru(d2, s4)
        reg_map = self.output_conv(s4)
        return reg_map, [s1, s2, s3, s4]


class StageRegularization(nn.Module):
    def __init__(self, in_channels: int,
                 cfg: RegularizationConfig | None = None) -> None:
        super().__init__()
        self.red = RED(in_channels, cfg)

    def forward(self, cost_volume: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = cost_volume.shape
        states: List[Optional[torch.Tensor]] = [None, None, None, None]
        reg_maps: List[torch.Tensor] = []
        for d in range(D):
            cost_map = cost_volume[:, :, d, :, :]
            reg_map, states = self.red(cost_map, states)
            reg_maps.append(reg_map)
        return torch.stack(reg_maps, dim=2)


class PyramidRegularization(nn.Module):
    def __init__(
        self,
        stage_channels: List[int],
        cfg: RegularizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.stages = nn.ModuleList([
            StageRegularization(ch, cfg) for ch in stage_channels
        ])

    def forward_stage(
        self, stage_idx: int, cost_volume: torch.Tensor
    ) -> torch.Tensor:
        return self.stages[stage_idx](cost_volume)
