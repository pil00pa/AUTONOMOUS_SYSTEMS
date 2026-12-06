import numpy as np
from collections.abc import Callable


class Sensor:
    def __init__(
        self,
        H: Callable[[np.ndarray], np.ndarray],
        R: np.ndarray,
    ) -> None:
        self.H = H  # Observation function
        self.R = R  # Measurement noise covariance

    def measure(self, state: np.ndarray) -> np.ndarray:
        """Return the observed state with added measurement noise."""
        noise = np.random.multivariate_normal(np.zeros(self.R.shape[0]), self.R)
        return self.H(state) + noise
    