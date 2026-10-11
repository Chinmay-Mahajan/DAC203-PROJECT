import numpy as np
from typing import Dict, List, Any
from ..env.grid_world import GridGraph
from ..env.drift_generators import RandomWalkDrift, SuddenJumpDrift
from ..env.oracle import TrueCostOracle
from ..models.world_model import EnsembleWorldModel
from ..models.critic import ModelBasedDijkstraCritic
from .baselines import run_episode, make_fixed_h_policy


def run_cache_reuse_ablation(
    graphs: List[GridGraph],
    world_model: EnsembleWorldModel,
    critic: ModelBasedDijkstraCritic,
    H: int = 4
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates the impact of Pareto plan caching and reuse during steady movement.
    """
    oracles = [TrueCostOracle(g) for g in graphs]
    drift = RandomWalkDrift(seed=42)
    policy = make_fixed_h_policy(H)

    results = {}
    for reuse_flag in [True, False]:
        name = "Cache_Reuse_Enabled" if reuse_flag else "Cache_Reuse_Disabled"
        regrets = []
        expansions = []
        for g_idx, graph in enumerate(graphs):
            drift.reset()
            ep = run_episode(
                graph=graph,
                oracle=oracles[g_idx],
                drift_gen=drift,
                policy_fn=policy,
                world_model=world_model,
                critic=critic,
                max_steps=35,
                reuse_cache=reuse_flag
            )
            regrets.append(ep['total_regret'])
            expansions.append(ep['total_expansions'])

        results[name] = {
            'mean_regret': float(np.mean(regrets)),
            'std_regret': float(np.std(regrets)),
            'mean_expansions': float(np.mean(expansions))
        }

    return results
