from torch import nn
import torch.nn.functional as F
import torch


class MultiScaleConv(nn.Module):
    """Multi-scale convolution combining kernels of different sizes.

    Processes input through parallel convolutions with kernels of sizes 3×3, 5×5,
    and 7×7, then concatenates results.

    Args:
        in_ch (_type_): Number of input channels.
        out_ch (_type_): Number of output channels for each convolution kernel. Total output channels = 3 * out_channels after concatenation.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv3 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(in_ch, out_ch, 5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(in_ch, out_ch, 7, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(out_ch * 3)

    def forward(self, x):
        f3 = F.relu(self.conv3(x))
        f5 = F.relu(self.conv5(x))
        f7 = F.relu(self.conv7(x))
        feat = torch.cat([f3, f5, f7], dim=1)
        feat = self.bn(feat)

        return self.drop(feat)
