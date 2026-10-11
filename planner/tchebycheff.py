import numpy as np
from typing import List, Tuple, Optional


def augmented_tchebycheff(
    cost: np.ndarray,
    w: np.ndarray,
    z_ideal: np.ndarray,
    z_nadir: np.ndarray,
    rho: float = 0.01
) -> float:
    """
    Augmented Weighted-Tchebycheff scalarization:
    S_w(c) = max_i w_i * (c_i - z_i*) / (z_i^nadir - z_i*) + rho * sum_i w_i * (c_i - z_i*) / (z_i^nadir - z_i*)
    """
    denom = np.maximum(1e-4, z_nadir - z_ideal)
    normalized = (cost - z_ideal) / denom
    weighted = w * normalized
    return float(np.max(weighted) + rho * np.sum(weighted))


def select_best_plan(
    plans: List[dict],
    w: np.ndarray,
    z_ideal: np.ndarray,
    z_nadir: np.ndarray,
    rho: float = 0.01
) -> Tuple[Optional[dict], float]:
    """Selects the plan that minimizes the Augmented Weighted-Tchebycheff score."""
    if not plans:
        return None, float('inf')
        
    best_score = float('inf')
    best_plan = None
    
    for plan in plans:
        score = augmented_tchebycheff(plan['f_cost'], w, z_ideal, z_nadir, rho)
        if score < best_score:
            best_score = score
            best_plan = plan
            
    return best_plan, best_score
