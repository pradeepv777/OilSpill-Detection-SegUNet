import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device():
    """Gets the best available device for PyTorch."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return torch.device("mps")
    if hasattr(torch.backends, "directml") and torch.backends.directml.is_available():
        return torch.device("directml")
    return torch.device("cpu")


class SegNet(nn.Module):
    def __init__(self, num_classes=1, in_channels=1):
        super(SegNet, self).__init__()

        self.enc1 = self.conv_block(in_channels, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        self.enc5 = self.conv_block(512, 512)

        self.pool = nn.MaxPool2d(2, 2, return_indices=True)

        self.dec5 = self.conv_block(512, 512)
        self.dec4 = self.conv_block(512, 256)
        self.dec3 = self.conv_block(256, 128)
        self.dec2 = self.conv_block(128, 64)
        self.dec1 = nn.Conv2d(64, num_classes, kernel_size=1) # produces Seg Mask

    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), #for padding
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1, idx1 = self.pool(self.enc1(x))
        x2, idx2 = self.pool(self.enc2(x1))
        x3, idx3 = self.pool(self.enc3(x2))
        x4, idx4 = self.pool(self.enc4(x3))
        x5, idx5 = self.pool(self.enc5(x4))

        x = F.max_unpool2d(x5, idx5, kernel_size=2)
        x = self.dec5(x)
        x = F.max_unpool2d(x, idx4, kernel_size=2)
        x = self.dec4(x)
        x = F.max_unpool2d(x, idx3, kernel_size=2)
        x = self.dec3(x)
        x = F.max_unpool2d(x, idx2, kernel_size=2)
        x = self.dec2(x)
        x = F.max_unpool2d(x, idx1, kernel_size=2)
        x = self.dec1(x)
        return x


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=1, features=(64, 128, 256, 512)):
        super(UNet, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        prev_channels = in_channels
        for feature in features:
            self.downs.append(DoubleConv(prev_channels, feature))
            prev_channels = feature
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skip_connections[idx // 2]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
            x = torch.cat((skip, x), dim=1)
            x = self.ups[idx + 1](x)
        return self.final_conv(x)


class SegUNet(nn.Module):
    """Encoder-decoder combining SegNet max-unpooling indices with U-Net skip connections."""
    def __init__(self, in_channels=1, num_classes=1):
        super(SegUNet, self).__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.enc5 = DoubleConv(512, 512)

        self.pool = nn.MaxPool2d(2, 2, return_indices=True)
        self.bottleneck = DoubleConv(512, 512)

        self.dec5 = DoubleConv(512 + 512, 512)
        self.dec4 = DoubleConv(512 + 512, 256)
        self.dec3 = DoubleConv(256 + 256, 128)
        self.dec2 = DoubleConv(128 + 128, 64)
        self.dec1 = DoubleConv(64 + 64, 64)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        s1 = self.enc1(x)
        p1, idx1 = self.pool(s1)
        s2 = self.enc2(p1)
        p2, idx2 = self.pool(s2)
        s3 = self.enc3(p2)
        p3, idx3 = self.pool(s3)
        s4 = self.enc4(p3)
        p4, idx4 = self.pool(s4)
        s5 = self.enc5(p4)
        p5, idx5 = self.pool(s5)
        p5 = self.bottleneck(p5)

        x = self.dec5(torch.cat((F.max_unpool2d(p5, idx5, kernel_size=2, output_size=s5.size()), s5), dim=1))
        x = self.dec4(torch.cat((F.max_unpool2d(x, idx4, kernel_size=2, output_size=s4.size()), s4), dim=1))
        x = self.dec3(torch.cat((F.max_unpool2d(x, idx3, kernel_size=2, output_size=s3.size()), s3), dim=1))
        x = self.dec2(torch.cat((F.max_unpool2d(x, idx2, kernel_size=2, output_size=s2.size()), s2), dim=1))
        x = self.dec1(torch.cat((F.max_unpool2d(x, idx1, kernel_size=2, output_size=s1.size()), s1), dim=1))
        return self.final_conv(x)


MODELS = {"segnet": SegNet, "unet": UNet, "segunet": SegUNet}
