import heapq
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from ..env.grid_world import GridGraph, COST_DIM, ACTION_DELTAS
from .tchebycheff import select_best_plan, augmented_tchebycheff


class SearchLabel:
    """Represents a search path in truncated MOA*."""
    __slots__ = ('node', 'depth', 'g_cost', 'f_cost', 'uncertainty', 'first_action', 'path', 'key')

    def __init__(
        self,
        node: Tuple[int, int],
        depth: int,
        g_cost: np.ndarray,
        f_cost: np.ndarray,
        uncertainty: float,
        first_action: int,
        path: List[Tuple[int, int]],
        key: float
    ):
        self.node = node
        self.depth = depth
        self.g_cost = g_cost
        self.f_cost = f_cost
        self.uncertainty = uncertainty
        self.first_action = first_action
        self.path = path
        self.key = key

    def __lt__(self, other: 'SearchLabel') -> bool:
        return self.key < other.key


class TruncatedMOASearch:
    """
    Truncated MOA* search in the World Model with depth limit H and epsilon-dominance.
    """
    def __init__(self, epsilon: float = 0.05, max_expansions: int = 2500):
        self.epsilon = epsilon
        self.max_expansions = max_expansions
        self.last_pareto_plans: List[dict] = []
        self.last_search_root: Optional[Tuple[int, int]] = None

    def search(
        self,
        graph: GridGraph,
        root: Tuple[int, int],
        H: int,
        world_model: Any,
        critic: Any,
        epsilon: Optional[float] = None,
        cached_edge_costs: Optional[Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[np.ndarray, float]]] = None
    ) -> Tuple[List[dict], int]:
        """
        Executes truncated multi-objective search up to depth H.
        Returns:
            pareto_plans: list of dicts describing candidate plans
            expansions: number of nodes expanded
        """
        eps = epsilon if epsilon is not None else self.epsilon
        
        # If at goal, trivial plan
        if root == graph.goal:
            plan = {
                'first_action': 0,
                'leaf_node': root,
                'path': [root],
                'g_cost': np.zeros(COST_DIM, dtype=np.float32),
                'f_cost': np.zeros(COST_DIM, dtype=np.float32),
                'uncertainty': 0.0,
                'depth': 0
            }
            self.last_pareto_plans = [plan]
            self.last_search_root = root
            return [plan], 0

        # Handle H = 0: Critic-greedy evaluation of 1-step actions
        if H == 0:
            # Fallback 1: check if we have cached plans from last search that pass through root
            if self.last_pareto_plans and self.last_search_root == root:
                return self.last_pareto_plans, 0
                
            # Fallback 2: 1-step critic evaluation
            greedy_plans = []
            wall_cells = getattr(graph, 'wall_cells', set())
            for action, (dr, dc) in ACTION_DELTAS.items():
                nr, nc = root[0] + dr, root[1] + dc
                if 0 <= nr < graph.height and 0 <= nc < graph.width:
                    v = (nr, nc)
                    if v in wall_cells:
                        continue  # impassable barrier wall
                    feat = graph.get_edge_features(root, v)
                    pred_c, unc = world_model.predict(feat)
                    crit_v = critic.predict_vector(v, graph, world_model) if v != graph.goal else np.zeros(COST_DIM, dtype=np.float32)
                    total_f = pred_c + crit_v
                    greedy_plans.append({
                        'first_action': action,
                        'leaf_node': v,
                        'path': [root, v],
                        'g_cost': pred_c,
                        'f_cost': total_f,
                        'uncertainty': unc,
                        'depth': 1
                    })
            self.last_pareto_plans = greedy_plans
            self.last_search_root = root
            return greedy_plans, 1

        # Cache edge costs if not provided
        edge_cost_cache = cached_edge_costs if cached_edge_costs is not None else {}

        # Frontier priority queue and node labels
        # node_labels maps node -> list of (g_cost, depth, label)
        node_labels: Dict[Tuple[int, int], List[Tuple[np.ndarray, int]]] = {}
        pq: List[SearchLabel] = []
        
        # Root initialization
        root_crit = critic.predict_vector(root, graph, world_model)
        root_label = SearchLabel(
            node=root,
            depth=0,
            g_cost=np.zeros(COST_DIM, dtype=np.float32),
            f_cost=root_crit.copy(),
            uncertainty=0.0,
            first_action=-1,
            path=[root],
            key=float(np.sum(root_crit))
        )
        heapq.heappush(pq, root_label)
        node_labels[root] = [(root_label.g_cost, 0)]
        
        leaf_plans: List[dict] = []
        expansions = 0
        
        while pq and expansions < self.max_expansions:
            curr = heapq.heappop(pq)
            u = curr.node
            
            # Dominance check at pop time:
            # Has another label reached u with <= cost and <= depth?
            dominated = False
            for ex_g, ex_d in node_labels.get(u, []):
                if ex_d <= curr.depth and np.all(ex_g <= (1.0 + eps) * curr.g_cost) and (ex_d < curr.depth or np.any(ex_g < curr.g_cost)):
                    dominated = True
                    break
            if dominated:
                continue

            # Check if leaf reached:
            # 1. At goal node
            # 2. Or reached depth limit H (H < 9999 means depth limited)
            if u == graph.goal or curr.depth >= H:
                leaf_crit = critic.predict_vector(u, graph, world_model) if u != graph.goal else np.zeros(COST_DIM, dtype=np.float32)
                f_cost = curr.g_cost + leaf_crit
                leaf_plans.append({
                    'first_action': curr.first_action,
                    'leaf_node': u,
                    'path': curr.path,
                    'g_cost': curr.g_cost,
                    'f_cost': f_cost,
                    'uncertainty': curr.uncertainty,
                    'depth': curr.depth
                })
                continue
                
            # Expand node
            expansions += 1
            
            for v, action in graph.get_neighbors(u):
                if v in curr.path:
                    continue  # loop avoidance
                    
                # Predict edge cost and uncertainty
                edge_key = (u, v)
                if edge_key not in edge_cost_cache:
                    feat = graph.get_edge_features(u, v)
                    pred_c, unc = world_model.predict(feat)
                    edge_cost_cache[edge_key] = (pred_c, unc)
                edge_c, edge_unc = edge_cost_cache[edge_key]
                
                new_g = curr.g_cost + edge_c
                new_d = curr.depth + 1
                new_first_act = curr.first_action if curr.first_action != -1 else action
                new_path = curr.path + [v]
                new_unc = curr.uncertainty + edge_unc
                
                # Check dominance at v:
                # Sound depth-aware epsilon-dominance:
                # Existing label dominates new if ex_d <= new_d AND ex_g <= (1+eps)*new_g
                dom = False
                for ex_g, ex_d in node_labels.get(v, []):
                    if ex_d <= new_d and np.all(ex_g <= (1.0 + eps) * new_g):
                        dom = True
                        break
                if dom:
                    continue
                    
                # Filter any existing labels at v dominated by new label
                filtered_labels = []
                for ex_g, ex_d in node_labels.get(v, []):
                    if new_d <= ex_d and np.all(new_g <= (1.0 + eps) * ex_g):
                        continue  # ex is dominated by new
                    filtered_labels.append((ex_g, ex_d))
                filtered_labels.append((new_g, new_d))
                node_labels[v] = filtered_labels
                
                # Heuristic lower bound for ordering
                h_v = critic.predict_vector(v, graph, world_model) if v != graph.goal else np.zeros(COST_DIM, dtype=np.float32)
                f_est = new_g + h_v
                key_val = float(np.sum(f_est))
                
                child_label = SearchLabel(
                    node=v,
                    depth=new_d,
                    g_cost=new_g,
                    f_cost=f_est,
                    uncertainty=new_unc,
                    first_action=new_first_act,
                    path=new_path,
                    key=key_val
                )
                heapq.heappush(pq, child_label)
                
        # If no leaf reached (e.g. timeout), evaluate remaining items in pq as leaves
        if not leaf_plans and pq:
            while pq:
                item = heapq.heappop(pq)
                if item.first_action != -1:
                    leaf_crit = critic.predict_vector(item.node, graph, world_model) if item.node != graph.goal else np.zeros(COST_DIM, dtype=np.float32)
                    leaf_plans.append({
                        'first_action': item.first_action,
                        'leaf_node': item.node,
                        'path': item.path,
                        'g_cost': item.g_cost,
                        'f_cost': item.g_cost + leaf_crit,
                        'uncertainty': item.uncertainty,
                        'depth': item.depth
                    })

        # Filter leaf plans to retain only the non-dominated Pareto frontier
        pareto_plans = self._filter_nondominated_plans(leaf_plans, eps)
        self.last_pareto_plans = pareto_plans
        self.last_search_root = root
        return pareto_plans, expansions

    def _filter_nondominated_plans(self, plans: List[dict], eps: float) -> List[dict]:
        """Filters plans by Pareto dominance on f_cost."""
        if not plans:
            return []
            
        nondom = []
        for p in plans:
            c = p['f_cost']
            dominated = False
            for other in nondom:
                oc = other['f_cost']
                if np.all(oc <= (1.0 + eps) * c) and np.any(oc < c):
                    dominated = True
                    break
            if not dominated:
                # Remove any existing plans dominated by p
                nondom = [ex for ex in nondom if not (np.all(c <= (1.0 + eps) * ex['f_cost']) and np.any(c < ex['f_cost']))]
                nondom.append(p)
                
        return nondom
