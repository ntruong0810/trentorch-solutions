import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Return the elementwise sigmoid for any input shape."""
    bounded = np.clip(np.asarray(z, dtype=float), -500.0, 500.0)
    probabilities = 1.0 / (1.0 + np.exp(-bounded))
    return np.minimum(probabilities, np.nextafter(1.0, 0.0))
