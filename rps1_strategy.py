"""Opening recommendations and risk-limited opponent modelling for RPS-1."""

import numpy as np


def sample_opening(rng):
    """Sample uniformly from RP, RS, PS, with a random physical hand order."""
    pair = ("RP", "RS", "PS")[rng.integers(3)]
    return tuple(pair if rng.integers(2) == 0 else pair[::-1])


def bounded_response(matrix, equilibrium, forecast, budget=0.05):
    """Maximise forecast payoff while guaranteeing at least the Nash value minus budget."""
    if not 0 <= budget <= 2:
        raise ValueError("The payoff budget must be between 0 and 2.")
    matrix = np.asarray(matrix, dtype=float)
    equilibrium = np.asarray(equilibrium, dtype=float)
    floor = float((equilibrium @ matrix).min() - budget)
    first, second = matrix
    lower, upper = 0.0, 1.0
    for offset, slope in zip(second, first - second):
        if slope > 0:
            lower = max(lower, (floor - offset) / slope)
        elif slope < 0:
            upper = min(upper, (floor - offset) / slope)
    gain = float((first - second) @ forecast)
    if abs(gain) < 1e-12:
        return equilibrium.copy()
    keep_first = float(np.clip(upper if gain > 0 else lower, 0, 1))
    return np.array([keep_first, 1 - keep_first])


class OpponentModel:
    """Track preferred side and the opponent's pure maximin action using past rounds.

    Models are scored on each outcome before learning it. Decayed scores and
    counts let the model fall back to Nash when observed behaviour changes.
    Opponent hands are always ordered by their position from the camera's view.
    """

    def __init__(self, budget=0.05, min_observations=12, decay=0.97):
        if not 0 <= budget <= 2 or min_observations < 1 or not 0 < decay <= 1:
            raise ValueError("Invalid opponent model settings.")
        self.budget = budget
        self.min_observations = min_observations
        self.decay = decay
        self.counts = np.zeros((2, 2), dtype=float)
        self.brier_gain = np.zeros(2, dtype=float)
        self.observations = 0

    @staticmethod
    def safe_index(matrix):
        payoffs = -matrix.T
        return max(range(2), key=lambda index: (payoffs[index].min(), payoffs[index].sum()))

    def forecasts(self, matrix):
        rates = (self.counts[:, 0] + 2) / (self.counts.sum(axis=1) + 4)
        safe = rates[1] if self.safe_index(matrix) == 0 else 1 - rates[1]
        return np.array([rates[0], safe])

    def choose(self, matrix, equilibrium):
        if self.observations < self.min_observations:
            return equilibrium, "Nash"
        forecasts = self.forecasts(matrix)
        chosen = int(np.argmax(self.brier_gain))
        minimum_gain = 0.02 * self.counts[chosen].sum()
        if self.brier_gain[chosen] <= minimum_gain:
            return equilibrium, "Nash"
        forecast = np.array([forecasts[chosen], 1 - forecasts[chosen]])
        response = bounded_response(matrix, equilibrium, forecast, self.budget)
        return response, "Bounded opponent model"

    def observe(self, matrix, opponent_equilibrium, kept_index):
        if kept_index not in (0, 1):
            raise ValueError("The opponent's hand index must be 0 or 1.")
        if np.allclose(matrix[:, 0], matrix[:, 1]):
            return
        outcome = float(kept_index == 0)
        baseline = (opponent_equilibrium[0] - outcome) ** 2
        self.brier_gain = self.decay * self.brier_gain + baseline - (self.forecasts(matrix) - outcome) ** 2
        self.counts *= self.decay
        self.counts[0, kept_index] += 1
        self.counts[1, int(kept_index != self.safe_index(matrix))] += 1
        self.observations += 1
