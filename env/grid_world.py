import numpy as np
from typing import Dict, Tuple, List, Optional

ACTION_DELTAS = {
    0: (-1, 0),  # Up
    1: (1, 0),   # Down
    2: (0, -1),  # Left
    3: (0, 1),   # Right
}
ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}

NUM_ACTIONS = 4
FEATURE_DIM = 7  # 4 one-hot terrain + elevation + hazard_ind + slope
COST_DIM = 3     # [time, energy, risk]


def hidden_cost_function(features: np.ndarray, noise_std: float = 0.15, rng: Optional[np.random.RandomState] = None) -> np.ndarray:
    """
    Ground-truth hidden cost function: c = f(features) + noise
    features: [highway, rough, marsh, hazard_zone, elev, hazard_ind, slope]
    returns: [time, energy, risk]
    """
    highway, rough, marsh, hazard_zone, elev, hazard_ind, slope = features

    # Conflicting objectives:
    # Time: rough is slow (3.0), marsh (2.0), highway (1.0), hazard zone is fast (0.8)
    base_time = 1.0 * highway + 3.0 * rough + 2.0 * marsh + 0.8 * hazard_zone + 1.5 * slope

    # Energy: marsh is heavy (5.0), rough is tiring (3.5), highway is moderate (1.5), hazard is low (1.0)
    base_energy = 1.5 * highway + 3.5 * rough + 5.0 * marsh + 1.0 * hazard_zone + 2.5 * slope

    # Risk: hazard zone is dangerous (4.0), hazard indicator adds extra risk (3.0), rough (0.5), marsh (0.3), highway (0.2)
    base_risk = 0.2 * highway + 0.5 * rough + 0.3 * marsh + 4.0 * hazard_zone + 3.0 * hazard_ind

    cost = np.array([base_time, base_energy, base_risk], dtype=np.float32)

    if noise_std > 0.0:
        if rng is None:
            noise = np.random.normal(0.0, noise_std, size=3).astype(np.float32)
        else:
            noise = rng.normal(0.0, noise_std, size=3).astype(np.float32)
        cost = np.maximum(0.1, cost + noise)
    else:
        cost = np.maximum(0.1, cost)

    return cost


class GridGraph:
    """
    2D Grid Graph environment with visible features and hidden true edge costs.
    """
    def __init__(
        self,
        height: int = 10,
        width: int = 10,
        start: Tuple[int, int] = (0, 0),
        goal: Optional[Tuple[int, int]] = None,
        seed: int = 42,
        noise_std: float = 0.15
    ):
        self.height = height
        self.width = width
        self.start = start
        self.goal = goal if goal is not None else (height - 1, width - 1)
        self.seed = seed
        self.noise_std = noise_std
        self.rng = np.random.RandomState(seed)

        # Generate cell features:
        # Terrain classes: 0=Highway (35%), 1=Rough (30%), 2=Marsh (20%), 3=Hazard (15%) 
        #  prob of the terrain types. , we test on a similar env . as this training env.
        p_terrain = [0.35, 0.30, 0.20, 0.15]
        self.terrain_map = self.rng.choice(4, size=(height, width), p=p_terrain)
        self.elevation_map = self.rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)
        self.hazard_map = self.rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)

        # Build edges, visible features, and hidden true costs
        self.edges: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], int]]] = {}
        self.edge_features: Dict[Tuple[Tuple[int, int], Tuple[int, int]], np.ndarray] = {}
        self.true_costs: Dict[Tuple[Tuple[int, int], Tuple[int, int]], np.ndarray] = {}
        self.deterministic_costs: Dict[Tuple[Tuple[int, int], Tuple[int, int]], np.ndarray] = {}

        self._build_graph()

    def _build_graph(self):
        for r in range(self.height):
            for c in range(self.width):
                u = (r, c)
                self.edges[u] = []
                for action, (dr, dc) in ACTION_DELTAS.items():
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.height and 0 <= nc < self.width:
                        v = (nr, nc)
                        self.edges[u].append((v, action))

                        # Build edge feature vector
                        t_class = self.terrain_map[nr, nc]
                        one_hot = np.zeros(4, dtype=np.float32)
                        one_hot[t_class] = 1.0

                        elev_v = self.elevation_map[nr, nc]
                        hazard_v = self.hazard_map[nr, nc]
                        slope = max(0.0, elev_v - self.elevation_map[r, c])

                        feat = np.array([
                            one_hot[0], one_hot[1], one_hot[2], one_hot[3],
                            elev_v, hazard_v, slope
                        ], dtype=np.float32)

                        self.edge_features[(u, v)] = feat
                        self.deterministic_costs[(u, v)] = hidden_cost_function(feat, noise_std=0.0)
                        self.true_costs[(u, v)] = hidden_cost_function(feat, noise_std=self.noise_std, rng=self.rng)

    def get_neighbors(self, u: Tuple[int, int]) -> List[Tuple[Tuple[int, int], int]]:
        """Returns list of (neighbor_node, action_id)"""
        return self.edges.get(u, [])

    def get_edge_features(self, u: Tuple[int, int], v: Tuple[int, int]) -> np.ndarray:
        return self.edge_features[(u, v)]

    def get_true_cost(self, u: Tuple[int, int], v: Tuple[int, int]) -> np.ndarray:
        return self.true_costs[(u, v)]

    def get_step_cost(self, u: Tuple[int, int], action: int) -> Tuple[Tuple[int, int], np.ndarray]:
        dr, dc = ACTION_DELTAS[action]
        nr, nc = u[0] + dr, u[1] + dc
        if 0 <= nr < self.height and 0 <= nc < self.width:
            v = (nr, nc)
            return v, self.get_true_cost(u, v)
        else:
            # Invalid move (hit wall): stay at u with large penalty
            return u, np.array([5.0, 5.0, 5.0], dtype=np.float32)

    def manhattan_dist(self, u: Tuple[int, int], v: Tuple[int, int]) -> int:
        return abs(u[0] - v[0]) + abs(u[1] - v[1])

    def euclidean_dist(self, u: Tuple[int, int], v: Tuple[int, int]) -> float:
        return float(np.sqrt((u[0] - v[0])**2 + (u[1] - v[1])**2))


class DeceptiveUTrapGridGraph(GridGraph):
    """
    Grid graph featuring an unmodeled U-shaped cul-de-sac trap:
    - Bottom wall at row 25, cols 12 to 35 (24 cells wide)
    - Left wall at col 12, rows 21 to 25 (depth 4 cells)
    - Right wall at col 35, rows 21 to 25 (depth 4 cells)
    - Cul-de-sac mouth opens North at row 20
    """
    def __init__(self, height: int = 60, width: int = 60, seed: int = 777):
        super().__init__(height=height, width=width, start=(0, 0), goal=(height - 1, width - 1), seed=seed)
        self.wall_cells = set()
        self.r_bottom = 25
        self.r_top = 21
        self.c_left = 12
        self.c_right = 35

        # Bottom wall
        for c in range(self.c_left, self.c_right + 1):
            self.wall_cells.add((self.r_bottom, c))
        # Left wall
        for r in range(self.r_top, self.r_bottom + 1):
            self.wall_cells.add((r, self.c_left))
        # Right wall
        for r in range(self.r_top, self.r_bottom + 1):
            self.wall_cells.add((r, self.c_right))

        # Filter out edges leading into impassable wall cells
        for u in list(self.edges.keys()):
            self.edges[u] = [(v, a) for (v, a) in self.edges[u] if v not in self.wall_cells]
        for w in self.wall_cells:
            self.edges[w] = []

    def get_step_cost(self, u: Tuple[int, int], action: int) -> Tuple[Tuple[int, int], np.ndarray]:
        dr, dc = ACTION_DELTAS[action]
        nr, nc = u[0] + dr, u[1] + dc
        v = (nr, nc)
        if 0 <= nr < self.height and 0 <= nc < self.width and v not in self.wall_cells:
            return v, self.get_true_cost(u, v)
        else:
            # Hit impassable wall: remain in place with penalty cost
            return u, np.array([5.0, 5.0, 5.0], dtype=np.float32)

