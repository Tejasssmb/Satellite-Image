"""
Siamese U-Net Architecture for Satellite Image Change Detection.
Features weight-sharing dual encoder branches, multiscale absolute feature differencing,
and a skip-connected decoder producing pixel-wise change probabilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    """Downscaling with MaxPool then DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = self.pool(x)
        return self.conv(x)


class UpBlock(nn.Module):
    """Upscaling then DoubleConv with skip connection difference features"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Pad x1 if shapes differ slightly due to odd resolutions
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        if diff_y != 0 or diff_x != 0:
            x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                            diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class SiameseUNet(nn.Module):
    """
    Siamese U-Net for Optical Satellite Image Change Detection.
    Takes two temporal images (T1, T2) and outputs a change probability map [0, 1].
    """
    def __init__(self, in_channels=3, num_classes=1, base_filters=32):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Shared Encoder
        self.inc = DoubleConv(in_channels, base_filters)               # 32
        self.down1 = DownBlock(base_filters, base_filters * 2)        # 64
        self.down2 = DownBlock(base_filters * 2, base_filters * 4)    # 128
        self.down3 = DownBlock(base_filters * 4, base_filters * 8)    # 256
        self.down4 = DownBlock(base_filters * 8, base_filters * 16)   # 512

        # Decoder with multiscale difference skip connections
        self.up1 = UpBlock(base_filters * 16, base_filters * 8)       # 512 -> 256
        self.up2 = UpBlock(base_filters * 8, base_filters * 4)        # 256 -> 128
        self.up3 = UpBlock(base_filters * 4, base_filters * 2)        # 128 -> 64
        self.up4 = UpBlock(base_filters * 2, base_filters)            # 64 -> 32
        self.outc = nn.Conv2d(base_filters, num_classes, kernel_size=1)

    def forward_encoder(self, x):
        """Pass one temporal scene through the shared feature encoder."""
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5

    def forward(self, x_a, x_b):
        """
        Dual input forward pass:
        x_a: Before scene tensor [B, 3, H, W]
        x_b: After scene tensor [B, 3, H, W]
        returns: Change probability tensor [B, 1, H, W]
        """
        # Shared encoding
        x1_a, x2_a, x3_a, x4_a, x5_a = self.forward_encoder(x_a)
        x1_b, x2_b, x3_b, x4_b, x5_b = self.forward_encoder(x_b)

        # Multiscale feature difference
        diff5 = torch.abs(x5_a - x5_b)
        diff4 = torch.abs(x4_a - x4_b)
        diff3 = torch.abs(x3_a - x3_b)
        diff2 = torch.abs(x2_a - x2_b)
        diff1 = torch.abs(x1_a - x1_b)

        # Decoding with difference skips
        d4 = self.up1(diff5, diff4)
        d3 = self.up2(d4, diff3)
        d2 = self.up3(d3, diff2)
        d1 = self.up4(d2, diff1)

        logits = self.outc(d1)
        probs = torch.sigmoid(logits)
        return probs


def count_parameters(model):
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = SiameseUNet()
    x1 = torch.randn(2, 3, 256, 256)
    x2 = torch.randn(2, 3, 256, 256)
    out = net(x1, x2)
    print("SiameseUNet created successfully!")
    print(f"Parameters: {count_parameters(net):,}")
    print(f"Input shapes: {x1.shape}, {x2.shape}")
    print(f"Output shape: {out.shape}, range: [{out.min().item():.3f}, {out.max().item():.3f}]")
