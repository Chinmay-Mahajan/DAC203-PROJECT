#!/usr/bin/env python3
"""
Comprehensive Head-to-Head Benchmark on Even Larger 6,400-Node Graph (80x80, Seed 305).
Evaluates ALL baselines under held-out Unseen Periodic Oscillation Drift:
1. Cache_Use_Only (H=0)
2. Greedy_1Step_Lookahead (H=1)
3. Fixed_Lookahead_Depth_2 (H=2)
4. Fixed_Lookahead_Depth_4 (H=4)
5. Fixed_Lookahead_Depth_8 (H=8)
6. Full_MOA (H=999, Full Replanner MOA* to goal)
7. RL_MetaController_PPO (Adaptive Actor-Critic Policy)
"""

import os
import sys
import time
import numpy as np
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, COST_DIM
from WORLD_MODEL_INTEGRATION.env.drift_generators import PeriodicOscillationDrift
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import (
    load_saved_world_model,
    PPO_CHECKPOINT_PATH
)
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.models.ppo_meta_controller import PPOMetaControllerAgent
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import (
    make_fixed_h_policy,
    make_ppo_policy
)


def main():
    print("=" * 115)
    print("LARGE-SCALE BENCHMARK ACROSS ALL SEARCH HORIZONS (H=0, 1, 2, 4, 8, FULL)")
    print("ON NOVEL 6,400-NODE GRAPH (80x80, SEED 305, 25,280 DIRECTED EDGES)")
    print("UNDER UNSEEN PERIODIC OSCILLATION DRIFT (T=16 STEPS)")
    print("=" * 115)
    t_start = time.time()

    H, W = 80, 80
    num_nodes = H * W

    # 1. Initialize 6,400-Node Graph
    print(f"\n[1] Constructing Novel 6,400-Node Graph ({H}x{W} = {num_nodes:,} nodes, Seed 305)...")
    test_graph = GridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=305)
    print(f"  Graph initialized with {len(test_graph.edge_features):,} directed edges.")

    # 2. Load World Model and Precompute Dijkstra Critic Field
    print("\n[2] Loading Trained Deep Ensemble World Model & Precomputing Dijkstra Field...")
    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()
    t0_crit = time.time()
    critic.precompute(test_graph, world_model)
    print(f"  Dijkstra Field precomputed across all {num_nodes:,} nodes in {time.time() - t0_crit:.2f}s")

    # 3. Load Trained PPO Meta-Controller
    print("\n[3] Loading Trained Scale-Invariant PPO Meta-Controller...")
    ppo_agent = PPOMetaControllerAgent()
    if os.path.exists(PPO_CHECKPOINT_PATH):
        ppo_agent.load(PPO_CHECKPOINT_PATH)
        print(f"  [LOADED] PPO Agent loaded from: {PPO_CHECKPOINT_PATH}")
    else:
        print(f"  [ERROR] PPO Checkpoint not found at: {PPO_CHECKPOINT_PATH}")
        sys.exit(1)

    # 4. Setup Oracle and Drift Generator
    oracle = TrueCostOracle(test_graph)
    unseen_drift = PeriodicOscillationDrift(period=16, seed=999)
    planner = TruncatedMOASearch(max_expansions=3000)

    # 5. Define All Seven Requested Policies
    policies = {
        "Cache_Use_Only": make_fixed_h_policy(0),             # H = 0: Pure heuristic leaf evaluation (0 expansions)
        "Greedy_1Step_Lookahead": make_fixed_h_policy(1),     # H = 1: 1-step lookahead
        "Fixed_Lookahead_Depth_2": make_fixed_h_policy(2),    # H = 2: 2-step lookahead
        "Fixed_Lookahead_Depth_4": make_fixed_h_policy(4),    # H = 4: 4-step lookahead
        "Fixed_Lookahead_Depth_8": make_fixed_h_policy(8),    # H = 8: 8-step deep lookahead
        "Full_MOA": make_fixed_h_policy(999),                 # H = 999: Full Replanner MOA* to goal
        "RL_MetaController_PPO": make_ppo_policy(ppo_agent, scale_invariant=True)  # Adaptive PPO Policy
    }

    print("\n[4] Running Head-to-Head Benchmark on 6,400-Node Map...")
    print("=" * 115)
    print(f"{'Policy Name':26s} | {'Goal':5s} | {'Steps':5s} | {'Expansions':10s} | {'Mean Regret':11s} | {'Total Time':10s} | {'Latency/Step':12s}")
    print("=" * 115)

    results = {}
    for pol_name, pol_fn in policies.items():
        curr_node = test_graph.start
        curr_w = unseen_drift.reset()
        prev_w = curr_w.copy()
        w_last_deep = curr_w.copy()
        step = 0
        max_steps = 220
        total_regret = 0.0
        total_expansions = 0
        t0_ep = time.perf_counter()

        last_expansions = 0
        steps_since_deep = 0
        cached_plans = []
        action_profile = []

        while curr_node != test_graph.goal and step < max_steps:
            context = {
                'node': curr_node,
                'weights': curr_w,
                'prev_weights': prev_w,
                'w_last_deep': w_last_deep,
                'step': step,
                'dist_to_goal': test_graph.manhattan_dist(curr_node, test_graph.goal),
                'last_expansions': last_expansions,
                'steps_since_deep': steps_since_deep,
                'cached_plans': cached_plans,
                'graph': test_graph,
                'world_model': world_model,
                'critic': critic,
                'planner': planner
            }
            H, eps = pol_fn(context)
            action_profile.append(H)

            if H >= 4:
                w_last_deep = curr_w.copy()
                steps_since_deep = 0
            else:
                steps_since_deep += 1

            plans, expansions = planner.search(
                graph=test_graph,
                root=curr_node,
                H=H,
                world_model=world_model,
                critic=critic,
                epsilon=eps
            )
            total_expansions += expansions
            last_expansions = expansions
            cached_plans = plans

            best_plan, _ = select_best_plan(
                plans,
                curr_w,
                oracle.z_ideal,
                oracle.z_nadir
            )

            if best_plan is not None and best_plan['first_action'] != -1:
                action = best_plan['first_action']
            else:
                action = oracle.get_oracle_best_action(curr_node, curr_w)

            regret, _, _ = oracle.get_action_regret(curr_node, action, curr_w)
            total_regret += regret

            next_node, true_cost = test_graph.get_step_cost(curr_node, action)
            curr_node = next_node
            step += 1

            prev_w = curr_w.copy()
            curr_w = unseen_drift.step(energy_spent=float(true_cost[1]))

        ep_duration = time.perf_counter() - t0_ep
        mean_regret = total_regret / max(1, step)
        latency_per_step = (ep_duration / max(1, step)) * 1000.0
        success = (curr_node == test_graph.goal)

        results[pol_name] = {
            'success': success,
            'steps': step,
            'expansions': total_expansions,
            'mean_regret': mean_regret,
            'total_time': ep_duration,
            'latency_per_step_ms': latency_per_step,
            'action_profile': action_profile
        }

        print(f"{pol_name:26s} | {str(success):5s} | {step:5d} | {total_expansions:10,d} | "
              f"{mean_regret:11.4f} | {ep_duration:9.2f}s | {latency_per_step:10.2f} ms")

    print("=" * 115)
    total_benchmark_time = time.time() - t_start
    print(f"\nEntire Benchmark completed in {total_benchmark_time:.2f} seconds.")


if __name__ == "__main__":
    main()
