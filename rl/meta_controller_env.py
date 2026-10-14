import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from ..env.grid_world import GridGraph, COST_DIM
from ..env.drift_generators import PreferenceDriftGenerator, RandomWalkDrift
from ..env.oracle import TrueCostOracle
from ..planner.truncated_moa import TruncatedMOASearch
from ..planner.tchebycheff import select_best_plan

# Discrete Action Menu: (H, epsilon)
ACTION_MENU = [
    (0, 0.05),    # 0: Cache reuse / Critic greedy (0 compute)
    (1, 0.05),    # 1: 1-step lookahead
    (2, 0.05),    # 2: 2-step lookahead
    (4, 0.05),    # 3: 4-step lookahead
    (4, 0.02),    # 4: 4-step fine lookahead
    (8, 0.05),    # 5: 8-step deep lookahead
    (8, 0.02),    # 6: 8-step fine deep lookahead
    (999, 0.05),  # 7: Full search to goal
]
NUM_META_ACTIONS = len(ACTION_MENU)
META_STATE_DIM = 11


class MetaControllerEnv:
    """
    RL Environment for meta-controller learning depth H and tolerance epsilon.
    Agent acts at each step along the path to goal.
    """
    def __init__(
        self,
        graphs: List[GridGraph],
        drift_generators: List[PreferenceDriftGenerator],
        world_model: Any,
        critic: Any,
        compute_penalty_lambda: float = 0.02,
        ref_expansions: float = 100.0,
        max_steps_per_episode: int = 40,
        scale_invariant: bool = True
    ):
        self.graphs = graphs
        self.drift_generators = drift_generators
        self.world_model = world_model
        self.critic = critic
        self.compute_penalty_lambda = compute_penalty_lambda
        self.ref_expansions = ref_expansions
        self.max_steps_per_episode = max_steps_per_episode
        self.scale_invariant = scale_invariant

        # Cache oracles per graph
        self.oracles = [TrueCostOracle(g) for g in graphs]
        self.planner = TruncatedMOASearch()

        self.current_graph_idx = 0
        self.current_drift_idx = 0
        self.current_node = (0, 0)
        self.current_step = 0
        self.best_dist_to_goal = 0
        self.stagnant_steps = 0
        self.current_weights = np.array([0.33, 0.33, 0.34], dtype=np.float32)
        self.prev_weights = self.current_weights.copy()
        self.weights_at_last_deep_search = self.current_weights.copy()
        
        self.last_expansions = 0
        self.steps_since_deep_search = 0
        self.cached_plans: List[dict] = []

    def reset(self, graph_idx: Optional[int] = None, drift_idx: Optional[int] = None) -> np.ndarray:
        if graph_idx is None:
            self.current_graph_idx = np.random.randint(len(self.graphs))
        else:
            self.current_graph_idx = graph_idx

        if drift_idx is None:
            self.current_drift_idx = np.random.randint(len(self.drift_generators))
        else:
            self.current_drift_idx = drift_idx

        graph = self.graphs[self.current_graph_idx]
        drift_gen = self.drift_generators[self.current_drift_idx]

        self.current_node = graph.start
        self.current_step = 0
        self.best_dist_to_goal = graph.manhattan_dist(self.current_node, graph.goal)
        self.stagnant_steps = 0
        self.current_weights = drift_gen.reset()
        self.prev_weights = self.current_weights.copy()
        self.weights_at_last_deep_search = self.current_weights.copy()

        self.last_expansions = 0
        self.steps_since_deep_search = 0
        self.cached_plans = []
        self.planner = TruncatedMOASearch()

        return self._get_state()

    def _get_state(self) -> np.ndarray:
        graph = self.graphs[self.current_graph_idx]
        
        # 1. Current weights (3)
        w = self.current_weights
        
        # 2. Weight drift since last deep search (1)
        drift_deep = float(np.linalg.norm(w - self.weights_at_last_deep_search))
        
        # 3. Step-to-step weight drift (1)
        drift_step = float(np.linalg.norm(w - self.prev_weights))
        
        # 6. Local world-model uncertainty around current node (1)
        # Average uncertainty of outgoing edges
        out_edges = graph.get_neighbors(self.current_node)
        if out_edges:
            uncs = []
            for v, _ in out_edges:
                feat = graph.get_edge_features(self.current_node, v)
                _, unc = self.world_model.predict(feat)
                uncs.append(unc)
            local_unc = float(np.mean(uncs))
        else:
            local_unc = 0.0
            
        # 8. Normalized steps since last deep search (1)
        norm_since_deep = min(1.0, float(self.steps_since_deep_search) / 10.0)
        has_cache = float(len(self.cached_plans) > 0)

        if self.scale_invariant:
            # Scale-invariant localized features:
            # 4. Local goal proximity: Is goal within reach of local lookahead horizon H <= 8?
            local_goal_dist = min(1.0, float(graph.manhattan_dist(self.current_node, graph.goal)) / 8.0)
            
            # 5. Local stagnation: measures if agent is stuck in local basin or making steady forward progress
            local_stagnation = min(1.0, float(self.stagnant_steps) / 5.0)
            
            # 7. Local expansions normalized against local lookahead bound (80)
            norm_exp = min(1.0, float(self.last_expansions) / 80.0)
            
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
            # Legacy scale-dependent features
            dist = float(graph.manhattan_dist(self.current_node, graph.goal)) / max(1.0, float(graph.height + graph.width))
            step_prog = float(self.current_step) / float(self.max_steps_per_episode)
            norm_exp = min(1.0, float(self.last_expansions) / self.ref_expansions)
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

    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Takes meta-action: selects (H, epsilon) for search.
        Executes search, picks best plan, steps in environment, observes reward.
        """
        H, eps = ACTION_MENU[action_idx]
        graph = self.graphs[self.current_graph_idx]
        oracle = self.oracles[self.current_graph_idx]
        drift_gen = self.drift_generators[self.current_drift_idx]

        # Search inside world model
        if H >= 4:
            self.weights_at_last_deep_search = self.current_weights.copy()
            self.steps_since_deep_search = 0
        else:
            self.steps_since_deep_search += 1

        pareto_plans, expansions = self.planner.search(
            graph=graph,
            root=self.current_node,
            H=H,
            world_model=self.world_model,
            critic=self.critic,
            epsilon=eps
        )
        self.last_expansions = expansions
        self.cached_plans = pareto_plans

        # Select best plan under current preferences
        best_plan, _ = select_best_plan(
            pareto_plans,
            self.current_weights,
            oracle.z_ideal,
            oracle.z_nadir
        )

        if best_plan is not None and best_plan['first_action'] != -1:
            chosen_action = best_plan['first_action']
        else:
            # Fallback to oracle best or action 0
            chosen_action = oracle.get_oracle_best_action(self.current_node, self.current_weights)

        # Evaluate Action Regret using Oracle
        regret, chosen_score, oracle_score = oracle.get_action_regret(
            self.current_node,
            chosen_action,
            self.current_weights
        )

        # Transition in environment
        next_node, true_cost = graph.get_step_cost(self.current_node, chosen_action)
        
        # Online memory recording
        feat = graph.get_edge_features(self.current_node, next_node) if next_node != self.current_node else None
        if feat is not None:
            self.world_model.record_observation(feat, true_cost)

        self.current_node = next_node
        self.current_step += 1

        dist_now = graph.manhattan_dist(self.current_node, graph.goal)
        if dist_now < self.best_dist_to_goal:
            self.best_dist_to_goal = dist_now
            self.stagnant_steps = 0
        else:
            self.stagnant_steps += 1

        # Check termination
        done = (self.current_node == graph.goal) or (self.current_step >= self.max_steps_per_episode)

        # Compute RL reward: -regret - lambda * (expansions / ref_expansions)
        compute_cost = self.compute_penalty_lambda * (float(expansions) / self.ref_expansions)
        reward = - float(regret) - compute_cost

        # Update preference drift for next step
        self.prev_weights = self.current_weights.copy()
        self.current_weights = drift_gen.step(energy_spent=float(true_cost[1]))

        next_state = self._get_state()
        info = {
            'regret': float(regret),
            'expansions': expansions,
            'chosen_action': chosen_action,
            'H': H,
            'epsilon': eps,
            'node': self.current_node,
            'goal_reached': (self.current_node == graph.goal),
            'true_cost': true_cost
        }

        return next_state, reward, done, info
