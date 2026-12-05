from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, mid_ch: Optional[int] = None) -> None:
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, padding_mode="replicate", bias=False),
            nn.PReLU(num_parameters=mid_ch),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, padding_mode="replicate", bias=False),
            nn.PReLU(num_parameters=out_ch),
        )
        # Match each convolution's gain to its following PReLU's initial slope.
        for index in (0, 2):
            nn.init.kaiming_uniform_(
                self.net[index].weight,
                a=self.net[index + 1].init,
                mode="fan_in",
                nonlinearity="leaky_relu",
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HaarDWT(nn.Module):
    """Orthonormal 2D Haar discrete wavelet transform: (B, C, H, W) -> (B, 4C, H/2, W/2).

    Outputs [LL, LH, HL, HH] concatenated along the channel dimension.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-2) % 2 != 0 or x.size(-1) % 2 != 0:
            x = F.pad(x, [0, x.size(-1) % 2, 0, x.size(-2) % 2], mode="replicate")
        x00 = x[..., 0::2, 0::2]
        x01 = x[..., 0::2, 1::2]
        x10 = x[..., 1::2, 0::2]
        x11 = x[..., 1::2, 1::2]
        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return torch.cat([ll, lh, hl, hh], dim=1)


class HaarIDWT(nn.Module):
    """Orthonormal inverse 2D Haar DWT: (B, 4C, H, W) -> (B, C, 2H, 2W)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh = x.chunk(4, dim=1)
        x00 = 0.5 * (ll + lh + hl + hh)
        x01 = 0.5 * (ll - lh + hl - hh)
        x10 = 0.5 * (ll + lh - hl - hh)
        x11 = 0.5 * (ll - lh - hl + hh)
        b, c, h, w = ll.shape
        stacked = torch.stack((x00, x01, x10, x11), dim=2).reshape(b, 4 * c, h, w)
        return F.pixel_shuffle(stacked, 2)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_haar: bool = True) -> None:
        super().__init__()
        if use_haar:
            self.net = nn.Sequential(HaarDWT(), DoubleConv(4 * in_ch, out_ch))
        else:
            self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bilinear: bool = True, use_haar: bool = True) -> None:
        super().__init__()
        if use_haar:
            self.up = nn.Sequential(
                nn.Conv2d(in_ch, 2 * in_ch, 1, bias=False),
                HaarIDWT(),
            )
            self.conv = DoubleConv(in_ch, out_ch)
        elif bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, in_ch // 2)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Crop or pad if odd spatial sizes made the shapes differ.
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        if diff_y < 0:
            x1 = x1[:, :, :x2.size(2), :]
            diff_y = 0
        if diff_x < 0:
            x1 = x1[:, :, :, :x2.size(3)]
            diff_x = 0
        if diff_y > 0 or diff_x > 0:
            x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                            diff_y // 2, diff_y - diff_y // 2], mode="replicate")
        return self.conv(torch.cat([x2, x1], dim=1))


class SpectralSpatialBlock(nn.Module):
    """Parallel spatial 3x3 conv + global 2D FFT 1x1 conv with residual skip."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate", bias=False),
            nn.PReLU(num_parameters=channels),
        )
        self.spectral = nn.Sequential(
            nn.Conv2d(2 * channels, 2 * channels, 1, bias=False),
            nn.PReLU(num_parameters=2 * channels),
            nn.Conv2d(2 * channels, 2 * channels, 1, bias=False),
        )
        nn.init.kaiming_uniform_(
            self.spatial[0].weight, a=self.spatial[1].init,
            mode="fan_in", nonlinearity="leaky_relu",
        )
        nn.init.kaiming_uniform_(
            self.spectral[0].weight, a=self.spectral[1].init,
            mode="fan_in", nonlinearity="leaky_relu",
        )
        self.fuse = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.fuse.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        y_spatial = self.spatial(x)

        freq = torch.fft.rfft2(x, norm="ortho")
        freq_ri = torch.cat([freq.real, freq.imag], dim=1)
        freq_ri = self.spectral(freq_ri)
        real, imag = freq_ri.chunk(2, dim=1)
        y_spectral = torch.fft.irfft2(torch.complex(real, imag), s=(h, w), norm="ortho")

        return x + self.fuse(y_spatial + y_spectral)


class UNet(nn.Module):
    """Image-to-image U-Net with Haar DWT/IDWT multi-scale decomposition,
    per-channel PReLU, edge replication padding, and optional 2D FFT spectral-spatial blocks.

    Used as the hallucination network T_theta.

    Attributes:
        in_channels: Number of input channels (3 for RGB, 2 for complex MRI).
        out_channels: Number of output channels.
        base_channels: Feature channels at the first level (doubled per level).
        bilinear: Bilinear upsampling (True) or transposed convolutions (used when use_haar=False).
        use_fft: Include SpectralSpatialBlock (global 2D FFT + spatial residual).
        use_haar: Use lossless 2D Haar DWT/IDWT instead of MaxPool2d / ConvTranspose2d.
        fft_all_levels: When use_fft is True, place a SpectralSpatialBlock at every
            encoder and decoder level (default True); if False, only at input and bottleneck.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 64,
        bilinear: bool = False,
        use_fft: bool = True,
        use_haar: bool = True,
        fft_all_levels: bool = True,
    ) -> None:
        super().__init__()
        c = base_channels
        factor = 2 if (bilinear and not use_haar) else 1
        self.use_fft = use_fft
        self.use_haar = use_haar
        self.fft_all_levels = fft_all_levels
        self.inc = DoubleConv(in_channels, c)
        self.down1 = Down(c, 2 * c, use_haar=use_haar)
        self.down2 = Down(2 * c, 4 * c, use_haar=use_haar)
        self.down3 = Down(4 * c, 8 * c, use_haar=use_haar)
        self.down4 = Down(8 * c, 16 * c // factor, use_haar=use_haar)
        if use_fft:
            self.fft_in = SpectralSpatialBlock(c)
            self.fft_bottleneck = SpectralSpatialBlock(16 * c // factor)
            if fft_all_levels:
                self.fft_down1 = SpectralSpatialBlock(2 * c)
                self.fft_down2 = SpectralSpatialBlock(4 * c)
                self.fft_down3 = SpectralSpatialBlock(8 * c)
                self.fft_up1 = SpectralSpatialBlock(8 * c // factor)
                self.fft_up2 = SpectralSpatialBlock(4 * c // factor)
                self.fft_up3 = SpectralSpatialBlock(2 * c // factor)
                self.fft_up4 = SpectralSpatialBlock(c)
        self.up1 = Up(16 * c, 8 * c // factor, bilinear, use_haar=use_haar)
        self.up2 = Up(8 * c, 4 * c // factor, bilinear, use_haar=use_haar)
        self.up3 = Up(4 * c, 2 * c // factor, bilinear, use_haar=use_haar)
        self.up4 = Up(2 * c, c, bilinear, use_haar=use_haar)
        self.outc = nn.Conv2d(c, out_channels, 1, bias=False)
        nn.init.zeros_(self.outc.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        if self.use_fft:
            x1 = self.fft_in(x1)
        x2 = self.down1(x1)
        if self.use_fft and self.fft_all_levels:
            x2 = self.fft_down1(x2)
        x3 = self.down2(x2)
        if self.use_fft and self.fft_all_levels:
            x3 = self.fft_down2(x3)
        x4 = self.down3(x3)
        if self.use_fft and self.fft_all_levels:
            x4 = self.fft_down3(x4)
        x5 = self.down4(x4)
        if self.use_fft:
            x5 = self.fft_bottleneck(x5)
        x = self.up1(x5, x4)
        if self.use_fft and self.fft_all_levels:
            x = self.fft_up1(x)
        x = self.up2(x, x3)
        if self.use_fft and self.fft_all_levels:
            x = self.fft_up2(x)
        x = self.up3(x, x2)
        if self.use_fft and self.fft_all_levels:
            x = self.fft_up3(x)
        x = self.up4(x, x1)
        if self.use_fft and self.fft_all_levels:
            x = self.fft_up4(x)
        return self.outc(x)
