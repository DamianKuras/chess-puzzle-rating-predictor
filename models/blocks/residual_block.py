from torch import nn


class ResidualBlock(nn.Module):
    """Residual block with two convolutions and skip connection

    Args:
        channels (_type_): Number of input/output channels.
        kernel_size (tuple, optional): Kernel size for both convolutions. Must be odd for symmetric padding. Defaults to (3, 3).
        norm_type (str, optional): Type of normalization layer. . Defaults to "batch".
        num_groups (int, optional): Number of groups for GroupNorm. Only used if norm_type='group'. Defaults to 32.

    Raises:
        ValueError: If norm_type is not 'batch' or 'group'.
    """

    def __init__(
        self,
        channels,
        kernel_size=(3, 3),
        norm_type="batch",
        num_groups=32,
    ):

        super(ResidualBlock, self).__init__()
        self.kernel_size = kernel_size

        self.conv1 = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size[0] // 2,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size[0] // 2,
            bias=False,
        )
        if norm_type == "batch":
            self.norm1 = nn.BatchNorm2d(channels)
            self.norm2 = nn.BatchNorm2d(channels)
        elif norm_type == "group":
            # Ensure num_groups divides channels.
            assert (
                channels % num_groups == 0
            ), "channels must be divisible by num_groups"
            self.norm1 = nn.GroupNorm(num_groups, channels)
            self.norm2 = nn.GroupNorm(num_groups, channels)
        else:
            raise ValueError(f"Unsupported norm_type: {norm_type}")
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x 
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out
