import numpy as np
from sklearn.base import TransformerMixin
from sklearn.preprocessing import StandardScaler


class NDStandardScaler(TransformerMixin):
    def __init__(self, **kwargs):
        # Initialize internal StandardScaler.
        self._scaler = StandardScaler(copy=True, **kwargs)
        self._orig_shape = None

    def fit(self, X, **kwargs):
        X = np.array(X)
        # Record multi-dimensional shape for future reshaping.
        if X.ndim > 1:
            self._orig_shape = X.shape[1:]
        X_flat = self._flatten(X)
        self._scaler.fit(X_flat, **kwargs)
        return self

    def partial_fit(self, X, **kwargs):
        """
        Incrementally update mean and variance on batches of data.
        """
        X = np.array(X)
        # On first batch, capture original shape
        if self._orig_shape is None and X.ndim > 1:
            self._orig_shape = X.shape[1:]
        X_flat = self._flatten(X)
        # Delegate to internal scaler’s partial_fit.
        self._scaler.partial_fit(X_flat, **kwargs)
        return self

    def transform(self, X, **kwargs):
        X = np.array(X)
        X_flat = self._flatten(X)
        X_scaled = self._scaler.transform(X_flat, **kwargs)
        return self._reshape(X_scaled)

    def _flatten(self, X):
        # Collapse higher dimensions to 2D for scaler.
        if X.ndim > 2:
            n_features = np.prod(self._orig_shape)
            X = X.reshape(-1, n_features)
        return X

    def _reshape(self, X):
        # Restore original ND shape.
        if X.ndim == 2 and self._orig_shape is not None:
            return X.reshape(-1, *self._orig_shape)
        return X
