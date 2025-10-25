from torch import nn


class FiLMLayer(nn.Module):
    """Feature-wise linear modulation layer.

    Applies learned affine transformations (scaling and shifting) to feature maps
    conditioned on an auxiliary input signal.

    Args:
        feature_dim (_type_):  Number of channels in the feature maps to be modulated.
        condition_dim (_type_): Dimension of the conditioning input signal.
    """

    def __init__(self, feature_dim, condition_dim, dropout=0.0):

        super(FiLMLayer, self).__init__()

        self.gamma_network = nn.Linear(condition_dim, feature_dim)
        self.beta_network = nn.Linear(condition_dim, feature_dim)

        # Initialize gamma to 1 and beta to 0 for identity transformation initially.
        nn.init.ones_(self.gamma_network.weight)
        nn.init.zeros_(self.gamma_network.bias)
        nn.init.zeros_(self.beta_network.weight)
        nn.init.zeros_(self.beta_network.bias)

    def forward(self, feature_maps, conditioning_input):
        batch_size, channels, height, width = feature_maps.shape

        # Generate modulation parameters
        gamma = self.gamma_network(conditioning_input)
        beta = self.beta_network(conditioning_input)

        # Reshape
        gamma = gamma.view(batch_size, channels, 1, 1)
        beta = beta.view(batch_size, channels, 1, 1)

        # Apply feature-wise linear modulation
        out = gamma * feature_maps + beta
        return out
