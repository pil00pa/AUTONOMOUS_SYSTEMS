import numpy as np


class Dynamics:
    def __init__(self, state: np.ndarray, dt: float = 0.1) -> None:
        self.dt = dt
        self.state = state

    def update(self) -> None:
        """Update self.state by one time step."""
        raise NotImplementedError

    def observe(self) -> np.ndarray:
        return self.state
    