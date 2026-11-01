import heapq
import numpy as np
from typing import Dict, Tuple, Optional, List
from ..env.grid_world import GridGraph, COST_DIM, ACTION_DELTAS


class ModelBasedDijkstraCritic:
    """
    Model-Based Precomputed Cost-to-Go Critic.
    Before the search begins, it precomputes the remaining cost-to-go for all nodes
    using backward Dijkstra on the edge costs predicted by the World Model.
    During depth-limited search, leaf nodes retrieve cost-to-go via instant O(1) table lookup.
    """
    def __init__(self):
        # Cache of precomputed cost-to-go tables per (graph_id, goal)
        self.cached_tables: Dict[Tuple[int, Tuple[int, int]], Dict[Tuple[int, int], np.ndarray]] = {}

    def precompute(self, graph: GridGraph, world_model) -> Dict[Tuple[int, int], np.ndarray]:
        """
        Explicitly precomputes cost-to-go at all nodes before search begins:
        1. Predicts edge costs across the map using the World Model.
        2. Solves backward Dijkstra from the goal for each objective (time, energy, risk).
        3. Stores an O(1) lookup table: node -> [min_time, min_energy, min_risk].
        """
        cache_key = (graph.seed, graph.goal)
        if cache_key in self.cached_tables:
            return self.cached_tables[cache_key]

        dists = {obj: {} for obj in range(COST_DIM)}
        
        wall_cells = getattr(graph, 'wall_cells', set())
        for obj in range(COST_DIM):
            pq = [(0.0, graph.goal)]
            dists[obj][graph.goal] = 0.0
            
            while pq:
                d, curr = heapq.heappop(pq)
                if d > dists[obj][curr]:
                    continue
                if curr in wall_cells:
                    continue
                
                r, c = curr
                for action, (dr, dc) in ACTION_DELTAS.items():
                    u = (r - dr, c - dc)
                    if 0 <= u[0] < graph.height and 0 <= u[1] < graph.width:
                        if u in wall_cells:
                            continue
                        # Edge (u, curr) in forward direction
                        feat = graph.get_edge_features(u, curr)
                        pred_cost, _ = world_model.predict(feat)
                        cost_val = float(pred_cost[obj])
                        new_d = d + cost_val
                        if u not in dists[obj] or new_d < dists[obj][u]:
                            dists[obj][u] = new_d
                            heapq.heappush(pq, (new_d, u))
                            
        table = {}
        for r in range(graph.height):
            for c in range(graph.width):
                node = (r, c)
                table[node] = np.array([
                    dists[0].get(node, 999.0),
                    dists[1].get(node, 999.0),
                    dists[2].get(node, 999.0)
                ], dtype=np.float32)

        self.cached_tables[cache_key] = table
        return table

    def compute_table(self, graph: GridGraph, world_model) -> Dict[Tuple[int, int], np.ndarray]:
        """Alias for precompute."""
        return self.precompute(graph, world_model)

    def predict_vector(
        self,
        node: Tuple[int, int],
        graph: GridGraph,
        world_model=None
    ) -> np.ndarray:
        """
        O(1) Leaf evaluation: returns precomputed cost-to-go vector for node.
        If node is the goal, cost-to-go is strictly [0, 0, 0].
        """
        if node == graph.goal:
            return np.zeros(COST_DIM, dtype=np.float32)
            
        cache_key = (graph.seed, graph.goal)
        if cache_key in self.cached_tables:
            table = self.cached_tables[cache_key]
        else:
            table = self.precompute(graph, world_model)
            
        return table.get(node, np.ones(COST_DIM, dtype=np.float32) * 50.0).copy()
