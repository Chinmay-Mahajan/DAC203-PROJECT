import unittest
import numpy as np
from ..env.grid_world import GridGraph, COST_DIM
from ..env.oracle import TrueCostOracle
from ..models.world_model import EnsembleWorldModel
from ..models.critic import ModelBasedDijkstraCritic


class TestM3Critic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_graphs = [GridGraph(height=8, width=8, seed=100 + i) for i in range(5)]
        cls.test_graphs = [GridGraph(height=8, width=8, seed=600 + i) for i in range(3)]

        X_tr = []
        Y_tr = []
        for g in cls.train_graphs:
            for (u, v), f in g.edge_features.items():
                X_tr.append(f)
                Y_tr.append(g.get_true_cost(u, v))
        cls.wm = EnsembleWorldModel(num_models=3, hidden_dim=32, lr=2e-3)
        cls.wm.fit(np.array(X_tr, dtype=np.float32), np.array(Y_tr, dtype=np.float32), epochs=25, batch_size=64)

        cls.critic = ModelBasedDijkstraCritic()

    def test_m3_critic_admissibility_and_accuracy(self):
        """
        M3 Gate: Model-Based Dijkstra Critic produces consistent and accurate
        cost-to-go lower bounds on predicted world model costs.
        """
        errors = []
        for g in self.test_graphs:
            oracle = TrueCostOracle(g)
            # Check goal node value is exactly 0
            goal_v = self.critic.predict_vector(g.goal, g, self.wm)
            np.testing.assert_allclose(goal_v, np.zeros(COST_DIM, dtype=np.float32))

            for r in range(g.height):
                for c in range(g.width):
                    node = (r, c)
                    pred_v = self.critic.predict_vector(node, g, self.wm)
                    true_v = oracle.ideal_cost_to_go[node]
                    errors.append(np.abs(pred_v - true_v))

                    # Consistency / Triangle inequality check on predicted costs:
                    # h(u) <= c_pred(u, v) + h(v) + epsilon
                    for v, _ in g.get_neighbors(node):
                        edge_feat = g.get_edge_features(node, v)
                        edge_pred, _ = self.wm.predict(edge_feat)
                        succ_v = self.critic.predict_vector(v, g, self.wm)
                        self.assertTrue(np.all(pred_v <= edge_pred + succ_v + 1e-3),
                                        "Heuristic must satisfy triangle inequality on predicted costs")

        mae = float(np.mean(errors))
        print(f"\n[M3 Evaluation] Model-Based Dijkstra Critic Test MAE: {mae:.4f}")
        self.assertLess(mae, 1.5, "Model-based Dijkstra critic must achieve low error on held-out graphs")


if __name__ == '__main__':
    unittest.main()
