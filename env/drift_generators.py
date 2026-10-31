import numpy as np
from typing import Optional


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Project a non-negative vector onto the probability simplex."""
    v = np.maximum(v, 1e-4)
    return v / np.sum(v)


class PreferenceDriftGenerator:
    """Base class for preference weight drift over time."""
    def __init__(self, initial_weights: Optional[np.ndarray] = None, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        if initial_weights is None:
            raw = self.rng.dirichlet(np.ones(3))
            self.current_weights = project_to_simplex(raw).astype(np.float32)
        else:
            self.current_weights = project_to_simplex(initial_weights).astype(np.float32)
        self.step_idx = 0

    def reset(self, initial_weights: Optional[np.ndarray] = None):
        self.step_idx = 0
        if initial_weights is None:
            raw = self.rng.dirichlet(np.ones(3))
            self.current_weights = project_to_simplex(raw).astype(np.float32)
        else:
            self.current_weights = project_to_simplex(initial_weights).astype(np.float32)
        return self.current_weights.copy()

    def step(self, **kwargs) -> np.ndarray:
        raise NotImplementedError


class RandomWalkDrift(PreferenceDriftGenerator):
    """Smooth Brownian motion on the log-odds of the simplex."""
    def __init__(self, initial_weights: Optional[np.ndarray] = None, step_std: float = 0.08, seed: int = 42):
        super().__init__(initial_weights, seed)
        self.step_std = step_std

    def step(self, **kwargs) -> np.ndarray:
        self.step_idx += 1
        noise = self.rng.normal(0.0, self.step_std, size=3)
        new_w = self.current_weights + noise
        self.current_weights = project_to_simplex(new_w).astype(np.float32)
        return self.current_weights.copy()


class SuddenJumpDrift(PreferenceDriftGenerator):
    """Stable weights punctuated by abrupt switches."""
    def __init__(self, initial_weights: Optional[np.ndarray] = None, jump_prob: float = 0.15, seed: int = 42):
        super().__init__(initial_weights, seed)
        self.jump_prob = jump_prob

    def step(self, **kwargs) -> np.ndarray:
        self.step_idx += 1
        if self.rng.uniform(0.0, 1.0) < self.jump_prob:
            # Jump to a random new preference corner or mixture
            raw = self.rng.dirichlet(np.array([0.5, 0.5, 0.5]))
            self.current_weights = project_to_simplex(raw).astype(np.float32)
        return self.current_weights.copy()


class BatteryDrivenDrift(PreferenceDriftGenerator):
    """Energy weight rises monotonically as battery depletes."""
    def __init__(self, initial_weights: Optional[np.ndarray] = None, initial_battery: float = 100.0, seed: int = 42):
        super().__init__(initial_weights, seed)
        self.initial_battery = initial_battery
        self.battery = initial_battery

    def reset(self, initial_weights: Optional[np.ndarray] = None):
        self.battery = self.initial_battery
        return super().reset(initial_weights)

    def step(self, energy_spent: float = 2.0, **kwargs) -> np.ndarray:
        self.step_idx += 1
        self.battery = max(0.0, self.battery - energy_spent)
        depletion_factor = 1.0 - (self.battery / self.initial_battery)  # 0 to 1

        # Energy is index 1
        w_energy = 0.2 + 0.65 * depletion_factor  # scales from 0.2 up to 0.85
        rem = 1.0 - w_energy
        w_time = rem * 0.6
        w_risk = rem * 0.4

        self.current_weights = np.array([w_time, w_energy, w_risk], dtype=np.float32)
        return self.current_weights.copy()


class PeriodicOscillationDrift(PreferenceDriftGenerator):
    """
    Held-out test drift: smooth sinusoidal oscillation between time and energy focus.
    Never seen during meta-controller RL training.
    """
    def __init__(self, initial_weights: Optional[np.ndarray] = None, period: int = 12, seed: int = 42):
        super().__init__(initial_weights, seed)
        self.period = period

    def step(self, **kwargs) -> np.ndarray:
        self.step_idx += 1
        phase = 2.0 * np.pi * (self.step_idx / self.period)
        w_time = 0.15 + 0.55 * (np.cos(phase)**2)
        w_energy = 0.15 + 0.55 * (np.sin(phase)**2)
        w_risk = 0.15

        raw = np.array([w_time, w_energy, w_risk], dtype=np.float32)
        self.current_weights = project_to_simplex(raw).astype(np.float32)
        return self.current_weights.copy()


class RiskAverseDrift(PreferenceDriftGenerator):
    """
    Held-out test drift: Safety and risk avoidance weight surges upward to 0.85.
    Never seen during meta-controller RL training.
    """
    def __init__(self, initial_weights: Optional[np.ndarray] = None, seed: int = 42):
        super().__init__(initial_weights, seed)

    def reset(self, initial_weights: Optional[np.ndarray] = None):
        self.step_idx = 0
        self.current_weights = np.array([0.45, 0.35, 0.20], dtype=np.float32)
        return self.current_weights.copy()

    def step(self, **kwargs) -> np.ndarray:
        self.step_idx += 1
        factor = min(1.0, self.step_idx / 25.0)
        w_risk = 0.20 + 0.65 * factor
        rem = 1.0 - w_risk
        w_time = rem * 0.5
        w_energy = rem * 0.5
        self.current_weights = np.array([w_time, w_energy, w_risk], dtype=np.float32)
        return self.current_weights.copy()


class StaticBalancedDrift(PreferenceDriftGenerator):
    """Stationary baseline: Constant balanced trade-off weights [0.333, 0.333, 0.334]."""
    def __init__(self, initial_weights: Optional[np.ndarray] = None, seed: int = 42):
        super().__init__(initial_weights, seed)
        self.current_weights = np.array([0.333, 0.333, 0.334], dtype=np.float32)

    def reset(self, initial_weights: Optional[np.ndarray] = None):
        self.step_idx = 0
        self.current_weights = np.array([0.333, 0.333, 0.334], dtype=np.float32)
        return self.current_weights.copy()

    def step(self, **kwargs) -> np.ndarray:
        self.step_idx += 1
        return self.current_weights.copy()
