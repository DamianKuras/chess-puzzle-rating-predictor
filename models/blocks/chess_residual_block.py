from torch import nn
import torch.nn.functional as F
import torch.nn as nn
import torch


def make_mask(mask_list) -> torch.Tensor:
    """Convert a 2D Python list into a 1×1×H×W Tensor mask for masked convolutions.

    Args:
        mask_list (_type_): Binary 2D list representing chess piece movement mask.

    Returns:
        torch.Tensor: Mask tensor of shape (1, 1, H, W).
    """
    m = torch.tensor(mask_list, dtype=torch.float32)
    return m.unsqueeze(0).unsqueeze(0)


rook_mask = make_mask(
    [
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ]
)

bishop_mask = make_mask(
    [
        [1, 0, 0, 0, 1],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1],
    ]
)

knight_mask = make_mask(
    [
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1],
        [0, 0, 1, 0, 0],
        [1, 0, 0, 0, 1],
        [0, 1, 0, 1, 0],
    ]
)

# Both sides pawn attacks
pawn_mask = make_mask(
    [
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ]
)
king_mask = make_mask(
    [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]
)


class MaskedConv2d(nn.Conv2d):
    """Convolution layer with fixed binary mask applied to kernel weights.

    Args:
        mask (torch.Tensor): Binary mask of shape (1, 1, kernel_h, kernel_w).
    """

    def __init__(self, *args, mask: torch.Tensor, **kwargs):

        super().__init__(*args, **kwargs)
        self.register_buffer("mask", mask)

    def forward(self, x):
        w = self.weight * self.mask
        return F.conv2d(
            x,
            w,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class ChessResidualBlock(nn.Module):
    """Residual block using chess piece-movement masks.

    Args:
        channels (_type_): Number of input/output channels.
        mask_type (str, optional): Chess piece type to apply mask for. Options: 'rook', 'bishop', 'knight', 'pawn', 'king'.
        kernel_size (int, optional):  Size of convolution kernels. Must be odd for symmetric padding. Defaults to 5.

    Raises:
        ValueError: If mask_type is not in {'rook', 'bishop', 'knight', 'pawn', 'king'}
    """

    def __init__(
        self,
        channels,
        mask_type: str,
        kernel_size=5,
    ):

        super().__init__()
        padding = kernel_size // 2

        if mask_type == "rook":
            mask = rook_mask
        elif mask_type == "bishop":
            mask = bishop_mask
        elif mask_type == "knight":
            mask = knight_mask
        elif mask_type == "pawn":
            mask = pawn_mask
        elif mask_type == "king":
            mask = king_mask
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")

        ConvLayer = MaskedConv2d if mask is not None else nn.Conv2d

        conv_kwargs = dict(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        if mask is not None:
            conv_kwargs["mask"] = mask

        self.conv1 = ConvLayer(**conv_kwargs)
        self.norm1 = nn.BatchNorm2d(channels)

        self.conv2 = ConvLayer(**conv_kwargs)
        self.norm2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = out + residual
        return self.relu(out)
