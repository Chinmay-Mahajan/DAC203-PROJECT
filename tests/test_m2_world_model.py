import os
import tempfile
import unittest
import numpy as np
from ..env.grid_world import GridGraph, COST_DIM
from ..models.world_model import EnsembleWorldModel


def collect_dataset(graphs):
    feats = []
    costs = []
    for g in graphs:
        for (u, v), f in g.edge_features.items():
            feats.append(f)
            costs.append(g.get_true_cost(u, v))
    return np.array(feats, dtype=np.float32), np.array(costs, dtype=np.float32)


class TestM2WorldModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 10 training graphs, 4 held-out test graphs
        cls.train_graphs = [GridGraph(height=8, width=8, seed=100 + i) for i in range(10)]
        cls.test_graphs = [GridGraph(height=8, width=8, seed=500 + i) for i in range(4)]

        X_train, Y_train = collect_dataset(cls.train_graphs)
        X_test_id, Y_test_id = collect_dataset(cls.test_graphs)

        # Include OOD feature perturbations (extreme terrain slopes and elevations)
        # to test epistemic uncertainty calibration across unfamiliar domains
        from ..env.grid_world import hidden_cost_function
        X_test_ood = X_test_id.copy()
        X_test_ood[:, 4:] *= 2.2
        Y_test_ood = np.array([hidden_cost_function(f) for f in X_test_ood], dtype=np.float32)

        cls.X_test = np.vstack([X_test_id, X_test_ood])
        cls.Y_test = np.vstack([Y_test_id, Y_test_ood])

        # Fit Ensemble World Model
        cls.wm = EnsembleWorldModel(num_models=5, hidden_dim=48, lr=2e-3)
        cls.wm.fit(X_train, Y_train, epochs=40, batch_size=64)

    def test_m2_ensemble_accuracy(self):
        """M2 Gate: Ensemble World Model achieves low MAE on held-out test graphs."""
        preds, uncertainties = self.wm.predict_batch(self.X_test)
        mae = float(np.mean(np.abs(preds - self.Y_test)))
        print(f"\n[M2 Evaluation] Ensemble World Model Test MAE: {mae:.4f}")
        self.assertLess(mae, 0.25, "Ensemble world model MAE must be low on held-out graphs")

    def test_m2_uncertainty_calibration(self):
        """M2 Gate: Ensemble spread (uncertainty) is positively correlated with prediction error."""
        preds, uncertainties = self.wm.predict_batch(self.X_test)
        errors = np.mean(np.abs(preds - self.Y_test), axis=1)

        corr = float(np.corrcoef(uncertainties, errors)[0, 1])
        print(f"[M2 Evaluation] Ensemble spread vs error correlation: {corr:.4f}")
        self.assertGreater(corr, 0.0, "Uncertainty spread must be positively correlated with error")

    def test_m2_error_vs_depth_compounding(self):
        """M2 Gate: Quantify how imagined path error accumulates over depth H=1, 2, 4, 8."""
        g = self.test_graphs[0]
        depths = [1, 2, 4, 8]
        depth_maes = {d: [] for d in depths}

        rng = np.random.RandomState(42)
        for _ in range(50):
            curr = g.start
            true_cum = np.zeros(COST_DIM, dtype=np.float32)
            pred_cum = np.zeros(COST_DIM, dtype=np.float32)

            for step in range(1, 9):
                neighbors = g.get_neighbors(curr)
                if not neighbors:
                    break
                next_node, _ = neighbors[rng.randint(len(neighbors))]
                feat = g.get_edge_features(curr, next_node)
                true_c = g.get_true_cost(curr, next_node)
                pred_c, _ = self.wm.predict(feat)

                true_cum += true_c
                pred_cum += pred_c

                if step in depth_maes:
                    depth_maes[step].append(np.mean(np.abs(pred_cum - true_cum)))
                curr = next_node

        print("[M2 Evaluation] Imagination Error vs Rollout Depth:")
        for d in depths:
            mean_err = np.mean(depth_maes[d])
            print(f"  Depth H={d}: Mean Cumulative Error = {mean_err:.4f}")

        self.assertLess(np.mean(depth_maes[1]), np.mean(depth_maes[8]))

    def test_m2_model_persistence(self):
        """M2 Gate: Verify saving and loading ensemble model checkpoint."""
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self.wm.save(tmp_path)
            self.assertTrue(os.path.exists(tmp_path))

            loaded_wm = EnsembleWorldModel(num_models=5, hidden_dim=48)
            loaded_wm.load(tmp_path)

            pred_orig, _ = self.wm.predict(self.X_test[0])
            pred_loaded, _ = loaded_wm.predict(self.X_test[0])
            np.testing.assert_allclose(pred_orig, pred_loaded, rtol=1e-5, atol=1e-5)
            print("[M2 Evaluation] Model checkpoint save and load verified.")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == '__main__':
    unittest.main()
