import numpy as np
from typing import Dict, List, Any, Optional
from ..env.grid_world import GridGraph
from ..env.drift_generators import (
    PreferenceDriftGenerator,
    RandomWalkDrift,
    SuddenJumpDrift,
    BatteryDrivenDrift,
    PeriodicOscillationDrift
)
from ..env.oracle import TrueCostOracle
from ..models.world_model import EnsembleWorldModel
from ..models.critic import ModelBasedDijkstraCritic
from .baselines import (
    run_episode,
    make_fixed_h_policy,
    make_iterative_deepening_policy,
    make_dqn_policy
)


def run_benchmark(
    graphs: List[GridGraph],
    world_model: EnsembleWorldModel,
    critic: ModelBasedDijkstraCritic,
    dqn_agent: Optional[Any] = None,
    num_episodes_per_graph: int = 2,
    verbose: bool = True
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluates key search policies across test graphs on seen and unseen drift suites.
    Uses clear, readable policy names without cryptic letter codes.
    """
    oracles = [TrueCostOracle(g) for g in graphs]

    drift_suites = {
        "Seen_Drift (RandomWalk & Battery & Jumps)": [
            RandomWalkDrift(seed=101),
            BatteryDrivenDrift(seed=102),
            SuddenJumpDrift(seed=103, jump_prob=0.25)
        ],
        "Unseen_Drift (Periodic Oscillation)": [
            PeriodicOscillationDrift(seed=201, period=10),
            PeriodicOscillationDrift(seed=202, period=16)
        ]
    }

    policies = {
        "Greedy_1Step_Lookahead": make_fixed_h_policy(1),
        "Fixed_Lookahead_Depth_2": make_fixed_h_policy(2),
        "Fixed_Lookahead_Depth_4": make_fixed_h_policy(4),
        "Fixed_Lookahead_Depth_8": make_fixed_h_policy(8),
        "Full_Goal_Search": make_fixed_h_policy(999),
        "Iterative_Deepening": make_iterative_deepening_policy(),
    }

    if dqn_agent is not None:
        policies["Adaptive_RL_MetaController"] = make_dqn_policy(dqn_agent)

    results = {}

    for drift_suite_name, drift_list in drift_suites.items():
        if verbose:
            print(f"\n--- Benchmarking: {drift_suite_name} ---")
        suite_results = {}

        for pol_name, pol_fn in policies.items():
            all_regrets = []
            all_expansions = []
            all_switches = []
            all_steps = []
            goals_reached = 0
            total_runs = 0

            for g_idx, graph in enumerate(graphs):
                oracle = oracles[g_idx]
                for drift_gen in drift_list:
                    for ep in range(num_episodes_per_graph):
                        drift_gen.reset()
                        ep_res = run_episode(
                            graph=graph,
                            oracle=oracle,
                            drift_gen=drift_gen,
                            policy_fn=pol_fn,
                            world_model=world_model,
                            critic=critic,
                            max_steps=40
                        )
                        all_regrets.append(ep_res['total_regret'])
                        all_expansions.append(ep_res['total_expansions'])
                        all_switches.append(ep_res['action_switches'])
                        all_steps.append(ep_res['steps'])
                        if ep_res['goal_reached']:
                            goals_reached += 1
                        total_runs += 1

            stats = {
                'regret_mean': float(np.mean(all_regrets)),
                'regret_std': float(np.std(all_regrets)),
                'expansions_mean': float(np.mean(all_expansions)),
                'expansions_std': float(np.std(all_expansions)),
                'switches_mean': float(np.mean(all_switches)),
                'steps_mean': float(np.mean(all_steps)),
                'success_rate': float(goals_reached / total_runs) * 100.0,
                'num_runs': total_runs
            }
            suite_results[pol_name] = stats
            if verbose:
                print(f"[{pol_name:30s}] Regret: {stats['regret_mean']:6.2f} +/- {stats['regret_std']:5.2f} | "
                      f"Expansions: {stats['expansions_mean']:6.1f} | Success: {stats['success_rate']:5.1f}%")

        results[drift_suite_name] = suite_results

    return results
