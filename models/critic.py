import heapq
import numpy as np
from typing import Dict, Tuple, Optional, List
from ..env.grid_world import GridGraph, COST_DIM, ACTION_DELTAS


class ModelBasedDijkstraCritic:
    """
    Model-Based Heuristic Critic (Core Keep Component).
    Runs backward Dijkstra on the World Model's predicted edge costs to provide
    ideal point cost-to-go lower bound vectors for multi-objective search.
    """
    def __init__(self):
        # Cache per (graph_id, goal)
        self.cached_tables: Dict[Tuple[int, Tuple[int, int]], Dict[Tuple[int, int], np.ndarray]] = {}

    def compute_table(self, graph: GridGraph, world_model) -> Dict[Tuple[int, int], np.ndarray]:
        """Runs backward Dijkstra from goal on world model's predicted costs."""
        cache_key = (graph.seed, graph.goal)
        if cache_key in self.cached_tables:
            return self.cached_tables[cache_key]

        dists = {obj: {} for obj in range(COST_DIM)}
        
        for obj in range(COST_DIM):
            pq = [(0.0, graph.goal)]
            dists[obj][graph.goal] = 0.0
            
            while pq:
                d, curr = heapq.heappop(pq)
                if d > dists[obj][curr]:
                    continue
                
                r, c = curr
                for action, (dr, dc) in ACTION_DELTAS.items():
                    u = (r - dr, c - dc)
                    if 0 <= u[0] < graph.height and 0 <= u[1] < graph.width:
                        # Edge is (u, curr)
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

    def predict_vector(
        self,
        node: Tuple[int, int],
        graph: GridGraph,
        world_model
    ) -> np.ndarray:
        if node == graph.goal:
            return np.zeros(COST_DIM, dtype=np.float32)
        table = self.compute_table(graph, world_model)
        return table.get(node, np.ones(COST_DIM, dtype=np.float32) * 50.0).copy()
