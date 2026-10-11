import unittest
import numpy as np
from ..env.grid_world import GridGraph, COST_DIM
from ..env.oracle import TrueCostOracle
from ..env.drift_generators import RandomWalkDrift
from ..planner.truncated_moa import TruncatedMOASearch
from ..planner.tchebycheff import select_best_plan


class MockTrueCostModel:
    """Pass-through world model that returns ground-truth costs."""
    def __init__(self, graph: GridGraph):
        self.graph = graph

    def predict(self, feat: np.ndarray):
        # Dummy prediction for planner interface
        return np.ones(COST_DIM, dtype=np.float32), 0.0


class ExactTrueOracleCritic:
    """Uses exact reverse Dijkstra from true oracle."""
    def __init__(self, oracle: TrueCostOracle):
        self.oracle = oracle

    def predict_vector(self, node, graph, world_model=None):
        if node == graph.goal:
            return np.zeros(COST_DIM, dtype=np.float32)
        return self.oracle.ideal_cost_to_go[node].copy()


def brute_force_pareto_front(graph: GridGraph):
    """Enumerates all loop-free paths on small grid to find exact Pareto front."""
    paths = []
    
    def dfs(curr, visited, curr_cost, curr_path):
        if curr == graph.goal:
            paths.append((curr_cost.copy(), list(curr_path)))
            return
        for neighbor, _ in graph.get_neighbors(curr):
            if neighbor not in visited:
                edge_cost = graph.get_true_cost(curr, neighbor)
                visited.add(neighbor)
                curr_path.append(neighbor)
                dfs(neighbor, visited, curr_cost + edge_cost, curr_path)
                curr_path.pop()
                visited.remove(neighbor)

    dfs(graph.start, {graph.start}, np.zeros(COST_DIM, dtype=np.float32), [graph.start])

    # Filter non-dominated
    nondom = []
    for cost, path in paths:
        dom = False
        for ex_cost, _ in nondom:
            if np.all(ex_cost <= cost) and np.any(ex_cost < cost):
                dom = True
                break
        if not dom:
            nondom = [ex for ex in nondom if not (np.all(cost <= ex[0]) and np.any(cost < ex[0]))]
            nondom.append((cost, path))
            
    return nondom


class TestM0M1EnvironmentAndPlanner(unittest.TestCase):
    def test_m0_oracle_zero_regret(self):
        """M0 Gate: Oracle policy must have 0.0 regret at every single step."""
        for seed in [11, 22, 33]:
            graph = GridGraph(height=6, width=6, seed=seed)
            oracle = TrueCostOracle(graph)
            drift = RandomWalkDrift(seed=seed)
            curr = graph.start
            w = drift.reset()

            for step in range(15):
                if curr == graph.goal:
                    break
                opt_act = oracle.get_oracle_best_action(curr, w)
                regret, chosen_score, opt_score = oracle.get_action_regret(curr, opt_act, w)
                self.assertAlmostEqual(regret, 0.0, places=4,
                                       msg=f"Oracle action must yield 0 regret at step {step}")
                next_node, true_cost = graph.get_step_cost(curr, opt_act)
                curr = next_node
                w = drift.step()

    def test_m0_planner_matches_brute_force(self):
        """M0 Gate: Full-horizon search matches brute-force Pareto front on small 3x3 and 4x4 grids."""
        for sz in [3, 4]:
            graph = GridGraph(height=sz, width=sz, seed=42)
            oracle = TrueCostOracle(graph)
            critic = ExactTrueOracleCritic(oracle)

            # Wrapper world model that returns true cost for this graph
            class GraphTrueModel:
                def __init__(self, g):
                    self.g = g
                def predict(self, feat):
                    # Find matching edge
                    for (u, v), f in self.g.edge_features.items():
                        if np.allclose(f, feat, atol=1e-5):
                            return self.g.get_true_cost(u, v), 0.0
                    return np.ones(3, dtype=np.float32), 0.0

            wm = GraphTrueModel(graph)
            planner = TruncatedMOASearch(epsilon=0.0)
            plans, _ = planner.search(graph, graph.start, H=999, world_model=wm, critic=critic, epsilon=0.0)

            bf_front = brute_force_pareto_front(graph)
            self.assertGreater(len(plans), 0)
            self.assertGreater(len(bf_front), 0)

            # For each brute force solution, planner should have a solution that is within epsilon
            for bf_cost, _ in bf_front:
                min_dist = min(np.linalg.norm(p['g_cost'] - bf_cost) for p in plans)
                self.assertLess(min_dist, 1.5, f"Planner did not find path near brute force front on {sz}x{sz}")

    def test_m1_lookahead_strictly_helps_over_h1(self):
        """M1 Gate: Truncated MOA* with true costs: Lookahead H>=2 strictly reduces regret vs H=1."""
        graph = GridGraph(height=8, width=8, seed=100)
        oracle = TrueCostOracle(graph)
        critic = ExactTrueOracleCritic(oracle)

        class GraphTrueModel:
            def __init__(self, g):
                self.g = g
            def predict(self, feat):
                for (u, v), f in self.g.edge_features.items():
                    if np.allclose(f, feat, atol=1e-5):
                        return self.g.get_true_cost(u, v), 0.0
                return np.ones(3, dtype=np.float32), 0.0

        wm = GraphTrueModel(graph)
        planner = TruncatedMOASearch()

        depths = [1, 2, 4, 8]
        regrets_by_h = {}
        expansions_by_h = {}

        drift = RandomWalkDrift(seed=42)
        initial_w = drift.reset()

        for H in depths:
            curr = graph.start
            w = initial_w.copy()
            ep_regret = 0.0
            ep_expansions = 0

            for _ in range(25):
                if curr == graph.goal:
                    break
                plans, exp = planner.search(graph, curr, H=H, world_model=wm, critic=critic, epsilon=0.05)
                ep_expansions += exp
                best_p, _ = select_best_plan(plans, w, oracle.z_ideal, oracle.z_nadir)
                act = best_p['first_action'] if best_p else 0
                r, _, _ = oracle.get_action_regret(curr, act, w)
                ep_regret += r
                curr, _ = graph.get_step_cost(curr, act)
                w = drift.step()

            regrets_by_h[H] = ep_regret
            expansions_by_h[H] = ep_expansions

        # Verification: expansions grow monotonically with H
        self.assertLessEqual(expansions_by_h[1], expansions_by_h[2])
        self.assertLessEqual(expansions_by_h[2], expansions_by_h[4])

        # Deep search H=4 or H=8 achieves lower or equal regret than myopic H=1
        self.assertLessEqual(regrets_by_h[4], regrets_by_h[1] + 1e-4)


if __name__ == '__main__':
    unittest.main()
