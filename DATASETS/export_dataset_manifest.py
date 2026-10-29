#!/usr/bin/env python3
"""
DATASET MANIFEST & EXPORT UTILITY
Inspects, verifies, and prints statistical profiles for all training and testing graphs.
"""

import os
import sys
import json
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, COST_DIM, FEATURE_DIM


def compute_graph_stats(graph: GridGraph, name: str) -> dict:
    X, Y = [], []
    for (u, v), feat in graph.edge_features.items():
        X.append(feat)
        Y.append(graph.get_true_cost(u, v))
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)

    return {
        "dataset_name": name,
        "grid_dimensions": f"{graph.height}x{graph.width}",
        "num_nodes": graph.height * graph.width,
        "num_directed_edges": len(X),
        "random_seed": graph.seed,
        "feature_dim": FEATURE_DIM,
        "cost_dim": COST_DIM,
        "noise_std": graph.noise_std,
        "terrain_class_counts": {
            "Highway": int(np.sum(X[:, 0])),
            "Rough": int(np.sum(X[:, 1])),
            "Marsh": int(np.sum(X[:, 2])),
            "Hazard": int(np.sum(X[:, 3]))
        },
        "target_costs_mean": [float(f"{v:.4f}") for v in np.mean(Y, axis=0)],
        "target_costs_std": [float(f"{v:.4f}") for v in np.std(Y, axis=0)],
        "target_costs_min": [float(f"{v:.4f}") for v in np.min(Y, axis=0)],
        "target_costs_max": [float(f"{v:.4f}") for v in np.max(Y, axis=0)]
    }


def main():
    print("=" * 80)
    print("GENERATING DATASET MANIFEST ACROSS BENCHMARK ENVIRONMENTS")
    print("=" * 80)

    graphs_to_profile = [
        ("WM_TRAIN_MAP_1", GridGraph(height=72, width=72, seed=101)),
        ("WM_TRAIN_MAP_2", GridGraph(height=72, width=72, seed=102)),
        ("WM_TEST_MAP_5K", GridGraph(height=72, width=72, seed=201)),
        ("RL_TEST_MAP_6.4K", GridGraph(height=80, width=80, seed=305))
    ]

    manifest = []
    for name, g in graphs_to_profile:
        stats = compute_graph_stats(g, name)
        manifest.append(stats)
        print(f"\n--- {stats['dataset_name']} ({stats['grid_dimensions']}) ---")
        print(f"  Nodes: {stats['num_nodes']:,} | Directed Edges: {stats['num_directed_edges']:,} | Seed: {stats['random_seed']}")
        print(f"  Terrain Distribution: {stats['terrain_class_counts']}")
        print(f"  Mean Costs [Time, Energy, Risk]: {stats['target_costs_mean']}")
        print(f"  Cost Range [Min -> Max]        : {stats['target_costs_min']} -> {stats['target_costs_max']}")

    manifest_path = os.path.join(CURRENT_DIR, "dataset_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[SUCCESS] Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
