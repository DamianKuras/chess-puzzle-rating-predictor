from torch import nn


class SEBlock(nn.Module):
    """Squeeze and Excitation block.

    Args:
        channels (_type_): Number of input channels.
        reduction (int, optional): Reduction ratio. Defaults to 16.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)
