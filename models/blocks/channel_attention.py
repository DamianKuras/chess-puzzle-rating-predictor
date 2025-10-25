from torch import nn


class ChannelAttention(nn.Module):
    """Channel attention module using global average pooling.

    Args:
        channels (_type_):  Number of input/output channels.
        reduction (int, optional): Reduction ratio for the bottleneck FC layer. Defaults to 16.
    """
    def __init__(self, channels, reduction=16):

        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = x * y
        return out
