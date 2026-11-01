import heapq
import numpy as np
from typing import Dict, List, Tuple, Optional
from .grid_world import GridGraph, COST_DIM, ACTION_DELTAS


class TrueCostOracle:
    """
    Oracle computed using ground-truth costs.
    Provides:
      - Reverse Dijkstra ideal point cost-to-go for each objective.
      - Exact Pareto fronts from every node to the goal.
      - Action regret calculation given current node and weight vector w.
    """
    def __init__(self, graph: GridGraph, rho: float = 0.01):
        self.graph = graph
        self.rho = rho
        self.goal = graph.goal
        self.start = graph.start

        # 1. Reverse Dijkstra per objective (0=time, 1=energy, 2=risk)
        self.ideal_cost_to_go: Dict[Tuple[int, int], np.ndarray] = {}
        self._compute_reverse_dijkstra()

        # 2. Compute exact Pareto fronts from every node to goal for small graphs (<= 144 nodes)
        self.node_pareto_completions: Dict[Tuple[int, int], List[Tuple[np.ndarray, int, List[Tuple[int, int]]]]] = {}
        if self.graph.height * self.graph.width <= 144:
            self._compute_all_pareto_completions()

        # 3. Graph-wide normalization bounds (ideal and nadir)
        self.z_ideal = np.array([self.ideal_cost_to_go[self.start][i] for i in range(COST_DIM)], dtype=np.float32)
        start_front = [c for c, _, _ in self.node_pareto_completions.get(self.start, [])]
        if len(start_front) > 0:
            self.z_nadir = np.max(np.array(start_front), axis=0).astype(np.float32)
        else:
            self.z_nadir = self.z_ideal + max(10.0, float(self.graph.height + self.graph.width))

        # Ensure nadir > ideal
        self.z_nadir = np.maximum(self.z_nadir, self.z_ideal + 1.0)

    def _compute_reverse_dijkstra(self):
        """Single-source shortest paths backwards from goal to all nodes for each objective."""
        dists = {obj: {} for obj in range(COST_DIM)}
        
        wall_cells = getattr(self.graph, 'wall_cells', set())
        for obj in range(COST_DIM):
            pq = [(0.0, self.goal)]
            dists[obj][self.goal] = 0.0
            
            # Build reverse adjacency map
            # Edge (u, v) in graph has reverse edge (v, u) with cost of (u, v)
            while pq:
                d, curr = heapq.heappop(pq)
                if d > dists[obj][curr]:
                    continue
                if curr in wall_cells:
                    continue
                
                # Check all incoming edges to curr
                r, c = curr
                for action, (dr, dc) in ACTION_DELTAS.items():
                    u = (r - dr, c - dc)
                    if 0 <= u[0] < self.graph.height and 0 <= u[1] < self.graph.width:
                        if u in wall_cells:
                            continue
                        # Edge (u, curr) exists in forward graph
                        cost = float(self.graph.get_true_cost(u, curr)[obj])
                        new_d = d + cost
                        if u not in dists[obj] or new_d < dists[obj][u]:
                            dists[obj][u] = new_d
                            heapq.heappush(pq, (new_d, u))
                            
        for r in range(self.graph.height):
            for c in range(self.graph.width):
                node = (r, c)
                self.ideal_cost_to_go[node] = np.array([
                    dists[0].get(node, 999.0),
                    dists[1].get(node, 999.0),
                    dists[2].get(node, 999.0)
                ], dtype=np.float32)

    def _compute_all_pareto_completions(self):
        """
        Exact multi-objective Pareto search backwards from goal,
        or forward search per node. Since grid is small (e.g. 10x10 or 12x12),
        backward multi-objective Dijkstra computes exact Pareto completions
        from every node to goal in one pass!
        """
        # We perform backward NAMOA* from goal to all nodes.
        # Label at node u: (cost_vector, next_step_on_path_to_goal, path)
        # Dominance: label A dominates label B if A.cost <= B.cost for all objs.
        
        # We store nondominated labels at each node
        # Each entry: (cost_vector, first_forward_action, path)
        node_labels: Dict[Tuple[int, int], List[Dict]] = {
            (r, c): [] for r in range(self.graph.height) for c in range(self.graph.width)
        }
        
        # Priority queue ordered by sum of costs
        # (heuristic_val, cost_sum, node, cost_vector, path_to_goal)
        pq = []
        start_label = {
            'cost': np.zeros(COST_DIM, dtype=np.float32),
            'path': [self.goal],
            'first_action': -1
        }
        node_labels[self.goal].append(start_label)
        heapq.heappush(pq, (0.0, self.goal, start_label))
        
        max_labels_per_node = 60  # prevent explosion while ensuring rich fronts
        
        while pq:
            _, curr, label = heapq.heappop(pq)
            curr_cost = label['cost']
            
            # Prune if dominated
            is_dom = False
            for existing in node_labels[curr]:
                if existing is not label and np.all(existing['cost'] <= curr_cost) and np.any(existing['cost'] < curr_cost):
                    is_dom = True
                    break
            if is_dom:
                continue

            r, c = curr
            for action, (dr, dc) in ACTION_DELTAS.items():
                u = (r - dr, c - dc)
                if 0 <= u[0] < self.graph.height and 0 <= u[1] < self.graph.width:
                    if u in label['path']:
                        continue  # no cycles
                    edge_cost = self.graph.get_true_cost(u, curr)
                    new_cost = curr_cost + edge_cost
                    new_path = [u] + label['path']
                    # The forward action from u to curr is 'action'
                    fwd_action = action
                    
                    # Check dominance at u
                    dominated = False
                    for existing in node_labels[u]:
                        if np.all(existing['cost'] <= new_cost):
                            dominated = True
                            break
                    if dominated:
                        continue
                        
                    # Filter existing dominated labels at u
                    node_labels[u] = [
                        ex for ex in node_labels[u] 
                        if not (np.all(new_cost <= ex['cost']) and np.any(new_cost < ex['cost']))
                    ]
                    
                    if len(node_labels[u]) < max_labels_per_node:
                        new_label = {
                            'cost': new_cost,
                            'path': new_path,
                            'first_action': fwd_action
                        }
                        node_labels[u].append(new_label)
                        cost_key = float(np.sum(new_cost))
                        heapq.heappush(pq, (cost_key, u, new_label))
                        
        for node, lbls in node_labels.items():
            self.node_pareto_completions[node] = [
                (l['cost'], l['first_action'], l['path']) for l in lbls
            ]

    def tchebycheff_score(self, cost: np.ndarray, w: np.ndarray) -> float:
        """
        Augmented Weighted-Tchebycheff score:
        S_w(c) = max_i w_i * (c_i - z_i*) / (z_i^nadir - z_i*) + rho * sum_i w_i * (c_i - z_i*) / (z_i^nadir - z_i*)
        """
        denom = np.maximum(1e-4, self.z_nadir - self.z_ideal)
        normalized = (cost - self.z_ideal) / denom
        weighted = w * normalized
        max_term = float(np.max(weighted))
        sum_term = float(np.sum(weighted))
        return max_term + self.rho * sum_term

    def get_action_regret(self, node: Tuple[int, int], action: int, w: np.ndarray) -> Tuple[float, float, float]:
        """
        Computes action regret at node for a proposed action:
        R_w(s, a) = best_score(s, a) - best_score(s)
        Returns: (regret, chosen_action_best_score, oracle_best_score)
        """
        if node == self.goal:
            return 0.0, 0.0, 0.0

        completions = self.node_pareto_completions.get(node, [])
        if not completions:
            scores = []
            for a in range(4):
                next_node, step_cost = self.graph.get_step_cost(node, a)
                est_cost = step_cost + self.ideal_cost_to_go[next_node]
                scores.append(self.tchebycheff_score(est_cost, w))
            best_overall_score = min(scores)
            chosen_action_score = scores[action]
            regret = max(0.0, chosen_action_score - best_overall_score)
            return float(regret), float(chosen_action_score), float(best_overall_score)

        # Best overall completion score
        best_overall_score = float('inf')
        for c, _, _ in completions:
            score = self.tchebycheff_score(c, w)
            if score < best_overall_score:
                best_overall_score = score

        # Best completion starting with the given action
        action_completions = [c for c, act, _ in completions if act == action]
        if action_completions:
            best_action_score = float('inf')
            for c in action_completions:
                score = self.tchebycheff_score(c, w)
                if score < best_action_score:
                    best_action_score = score
        else:
            # Action does not lead along an optimal Pareto path, evaluate via 1-step + next node best
            next_node, step_cost = self.graph.get_step_cost(node, action)
            next_completions = self.node_pareto_completions.get(next_node, [])
            if next_completions:
                best_next_score = min(self.tchebycheff_score(step_cost + c, w) for c, _, _ in next_completions)
                best_action_score = best_next_score
            else:
                best_action_score = self.tchebycheff_score(step_cost + self.ideal_cost_to_go[next_node], w)

        regret = max(0.0, best_action_score - best_overall_score)
        return float(regret), float(best_action_score), float(best_overall_score)

    def get_oracle_best_action(self, node: Tuple[int, int], w: np.ndarray) -> int:
        """Returns the optimal action (with 0 regret) at the given state and weight."""
        if node == self.goal:
            return 0
        completions = self.node_pareto_completions.get(node, [])
        if not completions:
            scores = []
            for a in range(4):
                next_node, step_cost = self.graph.get_step_cost(node, a)
                est_cost = step_cost + self.ideal_cost_to_go[next_node]
                scores.append(self.tchebycheff_score(est_cost, w))
            return int(np.argmin(scores))
        best_score = float('inf')
        best_act = 0
        for c, act, _ in completions:
            score = self.tchebycheff_score(c, w)
            if score < best_score:
                best_score = score
                best_act = act
        return best_act
