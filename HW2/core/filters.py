from typing import Any


class Filter:
    def __init__(self, belief: Any = None) -> None:
        self.belief: Any = belief  # State distribution (format depends on the filter)

    def predict(self) -> None:
        """Predict self.belief for the next time step."""
        raise NotImplementedError

    def update(self) -> None:
        """Update self.belief using a new sensor observation."""
        raise NotImplementedError
    