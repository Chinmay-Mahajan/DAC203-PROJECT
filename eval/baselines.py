import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from ..env.grid_world import GridGraph, COST_DIM
from ..env.drift_generators import PreferenceDriftGenerator
from ..env.oracle import TrueCostOracle
from ..planner.truncated_moa import TruncatedMOASearch
from ..planner.tchebycheff import select_best_plan, augmented_tchebycheff
from ..rl.meta_controller_env import ACTION_MENU


def run_episode(
    graph: GridGraph,
    oracle: TrueCostOracle,
    drift_gen: PreferenceDriftGenerator,
    policy_fn: Any,
    world_model: Any,
    critic: Any,
    max_steps: int = 40,
    reuse_cache: bool = True
) -> Dict[str, Any]:
    """
    Simulates a full episode under a policy.
    policy_fn takes (state_dict) and returns (H, epsilon) or action_name.
    """
    planner = TruncatedMOASearch()
    curr_node = graph.start
    curr_w = drift_gen.reset()
    prev_w = curr_w.copy()
    w_last_deep = curr_w.copy()

    total_regret = 0.0
    total_expansions = 0
    step_regrets = []
    actions_taken = []
    path = [curr_node]
    h_values = []
    step_idx = 0
    last_expansions = 0
    steps_since_deep = 0
    cached_plans = []
    first_actions_history = []
    action_switches = 0
    # Explicitly precompute cost-to-go at all nodes before search begins
    critic.precompute(graph, world_model)

    while curr_node != graph.goal and step_idx < max_steps:
        # Context for policy
        context = {
            'node': curr_node,
            'weights': curr_w,
            'prev_weights': prev_w,
            'w_last_deep': w_last_deep,
            'step': step_idx,
            'dist_to_goal': graph.manhattan_dist(curr_node, graph.goal),
            'last_expansions': last_expansions,
            'steps_since_deep': steps_since_deep,
            'cached_plans': cached_plans,
            'graph': graph,
            'world_model': world_model,
            'critic': critic,
            'planner': planner
        }

        H, eps = policy_fn(context)
        h_values.append(H)

        if H >= 4:
            w_last_deep = curr_w.copy()
            steps_since_deep = 0
        else:
            steps_since_deep += 1

        # Search or reuse
        plans, expansions = planner.search(
            graph=graph,
            root=curr_node,
            H=H,
            world_model=world_model,
            critic=critic,
            epsilon=eps
        )
        total_expansions += expansions
        last_expansions = expansions
        cached_plans = plans

        # Select plan
        best_plan, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
        if best_plan is not None and best_plan['first_action'] != -1:
            chosen_action = best_plan['first_action']
        else:
            chosen_action = oracle.get_oracle_best_action(curr_node, curr_w)

        # Track action switches (chatter)
        if first_actions_history and chosen_action != first_actions_history[-1]:
            action_switches += 1
        first_actions_history.append(chosen_action)

        # Compute Regret
        regret, _, _ = oracle.get_action_regret(curr_node, chosen_action, curr_w)
        total_regret += regret
        step_regrets.append(regret)
        actions_taken.append(chosen_action)

        # Step forward
        next_node, true_cost = graph.get_step_cost(curr_node, chosen_action)
        curr_node = next_node
        path.append(curr_node)
        step_idx += 1

        # Preference drift
        prev_w = curr_w.copy()
        curr_w = drift_gen.step(energy_spent=float(true_cost[1]))

    return {
        'total_regret': float(total_regret),
        'mean_step_regret': float(np.mean(step_regrets)) if step_regrets else 0.0,
        'total_expansions': int(total_expansions),
        'steps': step_idx,
        'goal_reached': (curr_node == graph.goal),
        'action_switches': action_switches,
        'path': path,
        'mean_H': float(np.mean(h_values)) if h_values else 0.0
    }


def make_fixed_h_policy(H: int, eps: float = 0.05):
    """Fixed lookahead depth policy."""
    return lambda ctx: (H, eps)


def make_iterative_deepening_policy(eps: float = 0.05):
    """
    Iterative deepening stability policy:
    Deepen search from H=1 -> H=2 -> H=4 until top first action stabilizes.
    """
    def policy(ctx):
        graph = ctx['graph']
        node = ctx['node']
        wm = ctx['world_model']
        critic = ctx['critic']
        w = ctx['weights']
        planner = ctx['planner']

        depths = [1, 2, 4, 8]
        last_best_act = None
        for d in depths:
            plans, _ = planner.search(graph, node, H=d, world_model=wm, critic=critic, epsilon=eps)
            best_p, _ = select_best_plan(plans, w, np.zeros(3), np.ones(3))
            act = best_p['first_action'] if best_p else 0
            if act == last_best_act:
                return (d, eps)
            last_best_act = act
        return (depths[-1], eps)

    return policy


def build_meta_state(ctx: dict, state_tracker: dict, scale_invariant: bool = True) -> np.ndarray:
    """Builds 11-dimensional state vector (scale-invariant or legacy)."""
    w = ctx['weights']
    prev_w = ctx['prev_weights']
    w_deep = ctx['w_last_deep']
    node = ctx['node']
    graph = ctx['graph']
    wm = ctx['world_model']

    drift_deep = float(np.linalg.norm(w - w_deep))
    drift_step = float(np.linalg.norm(w - prev_w))

    out_edges = graph.get_neighbors(node)
    if out_edges:
        uncs = [wm.predict(graph.get_edge_features(node, v))[1] for v, _ in out_edges]
        local_unc = float(np.mean(uncs))
    else:
        local_unc = 0.0

    norm_since_deep = min(1.0, float(ctx['steps_since_deep']) / 10.0)
    has_cache = float(len(ctx['cached_plans']) > 0)

    dist_to_goal = graph.manhattan_dist(node, graph.goal)
    if dist_to_goal < state_tracker['best_dist']:
        state_tracker['best_dist'] = dist_to_goal
        state_tracker['stagnant_steps'] = 0
    else:
        state_tracker['stagnant_steps'] += 1

    if scale_invariant:
        local_goal_dist = min(1.0, float(dist_to_goal) / 8.0)
        local_stagnation = min(1.0, float(state_tracker['stagnant_steps']) / 5.0)
        norm_exp = min(1.0, float(ctx['last_expansions']) / 80.0)
        state = np.array([
            w[0], w[1], w[2],
            drift_deep,
            drift_step,
            local_goal_dist,
            local_stagnation,
            local_unc,
            norm_exp,
            norm_since_deep,
            has_cache
        ], dtype=np.float32)
    else:
        dist = float(dist_to_goal) / max(1.0, float(graph.height + graph.width))
        max_est_steps = max(40.0, float(graph.height + graph.width) * 1.25)
        step_prog = min(1.0, float(ctx['step']) / max_est_steps)
        norm_exp = min(1.0, float(ctx['last_expansions']) / 100.0)
        state = np.array([
            w[0], w[1], w[2],
            drift_deep,
            drift_step,
            dist,
            step_prog,
            local_unc,
            norm_exp,
            norm_since_deep,
            has_cache
        ], dtype=np.float32)

    return state


def make_dqn_policy(agent, eps: float = 0.05, scale_invariant: bool = True):
    """Double DQN Meta-controller policy."""
    state_tracker = {'best_dist': float('inf'), 'stagnant_steps': 0}

    def policy(ctx):
        state = build_meta_state(ctx, state_tracker, scale_invariant=scale_invariant)
        action_idx = agent.select_action(state, epsilon=0.0)
        H_val, eps_val = ACTION_MENU[action_idx]
        return (H_val, eps_val)

    return policy


def make_ppo_policy(agent, scale_invariant: bool = True):
    """PPO Meta-controller policy."""
    state_tracker = {'best_dist': float('inf'), 'stagnant_steps': 0}

    def policy(ctx):
        state = build_meta_state(ctx, state_tracker, scale_invariant=scale_invariant)
        action_idx, _, _ = agent.select_action(state, deterministic=True)
        H_val, eps_val = ACTION_MENU[action_idx]
        return (H_val, eps_val)

    return policy

