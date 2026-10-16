#!/usr/bin/env python3
"""
Train & Test PPO Meta-Controller directly on Complex Non-Linear Physics Environment.
Verifies whether an agent trained in non-linear terrain learns to activate depth H=4
around sigmoidal hazard cliffs and avoid the shallow-search trap.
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

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, COST_DIM, FEATURE_DIM, ACTION_DELTAS
from WORLD_MODEL_INTEGRATION.env.drift_generators import (
    RandomWalkDrift,
    BatteryDrivenDrift,
    SuddenJumpDrift,
    PeriodicOscillationDrift
)
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models.world_model import EnsembleWorldModel
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.models.ppo_meta_controller import PPOMetaControllerAgent
from WORLD_MODEL_INTEGRATION.rl.meta_controller_env import MetaControllerEnv, ACTION_MENU
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import (
    make_fixed_h_policy,
    make_ppo_policy
)

PPO_NONLINEAR_PATH = os.path.join(CURRENT_DIR, "models", "ppo_meta_controller_nonlinear.pt")
WM_NONLINEAR_PATH = os.path.join(CURRENT_DIR, "models", "world_model_ensemble_nonlinear.pt")


def complex_nonlinear_cost_function(features: np.ndarray, noise_std: float = 0.15, rng=None) -> np.ndarray:
    """
    Complex, strongly non-linear ground truth physics:
    1. Time: Exponential incline drag + coupled rough/elevation interaction.
    2. Energy: Quadratic/cubic slope power consumption + marsh/slope sinkage slip.
    3. Risk: Sharp sigmoidal phase-transition cliff (barrier effect) + elevation harmonics.
    """
    highway, rough, marsh, hazard_zone, elev, hazard_ind, slope = features

    # 1. Non-Linear Time:
    time_slope_drag = np.exp(2.8 * slope) - 1.0
    time_coupled = 3.5 * rough * np.sqrt(elev + 0.05) + 2.5 * marsh * (1.0 + 3.0 * (slope ** 1.5))
    base_time = 1.0 * highway + 0.8 * hazard_zone + time_coupled + time_slope_drag

    # 2. Non-Linear Energy:
    incline_energy = 5.0 * (slope ** 2.2)
    marsh_slip_energy = 7.5 * marsh * (slope ** 1.5)
    base_energy = 1.2 * highway + 3.0 * rough + 4.5 * marsh + 0.9 * hazard_zone + incline_energy + marsh_slip_energy

    # 3. Non-Linear Risk:
    risk_cliff = 5.5 / (1.0 + np.exp(-12.0 * (hazard_ind - 0.5)))
    hazard_elevation_risk = 3.5 * hazard_zone * (1.0 + np.sin(np.pi * elev))
    base_risk = 0.15 * highway + 0.4 * rough + 0.3 * marsh + hazard_elevation_risk + risk_cliff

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


class ComplexNonlinearGridGraph(GridGraph):
    """GridGraph overridden with the complex, non-linear latent physics."""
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
                        self.deterministic_costs[(u, v)] = complex_nonlinear_cost_function(feat, noise_std=0.0)
                        self.true_costs[(u, v)] = complex_nonlinear_cost_function(feat, noise_std=self.noise_std, rng=self.rng)


def main():
    print("=" * 95)
    print("TRAINING & EVALUATING PPO META-CONTROLLER DIRECTLY ON COMPLEX NON-LINEAR PHYSICS")
    print("5,184-NODE MAPS (72x72) WITH EXPONENTIAL DRAG & SIGMOIDAL HAZARD CLIFFS")
    print("=" * 95)
    t_start = time.time()

    H, W = 72, 72
    num_nodes = H * W

    # 1. Initialize Graphs
    print(f"\n[1] Initializing Complex Non-Linear Graphs ({H}x{W} = {num_nodes:,} nodes)...")
    train_graphs = [
        ComplexNonlinearGridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=101),
        ComplexNonlinearGridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=102)
    ]
    test_graph = ComplexNonlinearGridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=201)

    # 2. Train or Load World Model for Non-Linear Physics
    ensemble_wm = EnsembleWorldModel(num_models=5, hidden_dim=48, lr=2e-3)
    if os.path.exists(WM_NONLINEAR_PATH) and "--retrain-wm" not in sys.argv:
        ensemble_wm.load(WM_NONLINEAR_PATH)
        print(f"\n[2] Loaded trained Non-Linear World Model from: {WM_NONLINEAR_PATH}")
    else:
        print("\n[2] Training Deep Ensemble World Model on 40,896 Non-Linear Transitions (40 epochs)...")
        X_train, Y_train = [], []
        for g in train_graphs:
            for (u, v), feat in g.edge_features.items():
                X_train.append(feat)
                Y_train.append(g.get_true_cost(u, v))
        X_train = np.array(X_train, dtype=np.float32)
        Y_train = np.array(Y_train, dtype=np.float32)

        t0_wm = time.time()
        ensemble_wm.fit(X_train, Y_train, epochs=40, batch_size=128)
        ensemble_wm.save(WM_NONLINEAR_PATH)
        print(f"  [SAVED] World Model trained and saved in {time.time() - t0_wm:.2f}s to {WM_NONLINEAR_PATH}")

    # 3. Precompute Model-Based Dijkstra Field
    print("\n[3] Precomputing Model-Based Dijkstra Field on Complex Graphs...")
    critic = ModelBasedDijkstraCritic()
    for g in train_graphs:
        critic.precompute(g, ensemble_wm)
    critic.precompute(test_graph, ensemble_wm)
    print("  Dijkstra fields precomputed successfully!")

    # 4. Train PPO Meta-Controller directly on Complex Non-Linear Environment
    print("\n[4] Training PPO Meta-Controller on Complex Non-Linear Environment (40 Episodes)...")
    drift_gens = [
        RandomWalkDrift(seed=301),
        BatteryDrivenDrift(seed=302),
        SuddenJumpDrift(seed=303, jump_prob=0.25)
    ]

    env = MetaControllerEnv(
        graphs=train_graphs,
        drift_generators=drift_gens,
        world_model=ensemble_wm,
        critic=critic,
        compute_penalty_lambda=0.015,
        ref_expansions=150.0,
        max_steps_per_episode=160,
        scale_invariant=True
    )

    ppo_agent = PPOMetaControllerAgent(
        lr=5e-4,
        gamma=0.95,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.03,  # Slight exploration boost to discover H=4 detour utility
        ppo_epochs=4,
        batch_size=64
    )

    t0_ppo = time.time()
    num_episodes = 40

    for ep in range(num_episodes):
        state = env.reset()
        done = False
        ep_rew = 0.0
        ep_exp = 0
        step_count = 0
        action_counts = {i: 0 for i in range(len(ACTION_MENU))}

        while not done:
            action, log_prob, value = ppo_agent.select_action(state, deterministic=False)
            action_counts[action] += 1
            next_state, reward, done, info = env.step(action)
            ppo_agent.buffer.add(state, action, reward, done, log_prob, value)
            state = next_state
            ep_rew += reward
            ep_exp += info['expansions']
            step_count += 1

        _, _, last_val = ppo_agent.select_action(state, deterministic=True)
        train_stats = ppo_agent.update(last_val=last_val if not done else 0.0)

        if (ep + 1) % 10 == 0 or ep == num_episodes - 1:
            loss_val = train_stats.get('loss', 0.0)
            h_dist = f"H0:{action_counts[0]} H1:{action_counts[1]} H2:{action_counts[2]} H4:{action_counts[3]+action_counts[4]} H8:{action_counts[5]+action_counts[6]}"
            print(f"  PPO Episode {ep+1:2d}/{num_episodes} | Steps: {step_count:3d} | "
                  f"Expansions: {ep_exp:5d} | Reward: {ep_rew:6.2f} | Loss: {loss_val:.4f} | {h_dist}")

    t_ppo = time.time() - t0_ppo
    ppo_agent.save(PPO_NONLINEAR_PATH)
    print(f"  [SAVED] Non-Linear PPO Agent saved to: {PPO_NONLINEAR_PATH} (in {t_ppo:.2f}s)")

    # 5. Head-to-Head Evaluation on Held-Out Complex 5k+ Graph
    print("\n[5] Running Head-to-Head Benchmark on Held-Out 5,184-Node Complex Graph (Seed 201)...")
    oracle = TrueCostOracle(test_graph)
    unseen_drift = PeriodicOscillationDrift(period=16, seed=999)
    planner = TruncatedMOASearch(max_expansions=3000)

    # Load previously trained linear PPO agent to compare directly
    old_ppo_agent = PPOMetaControllerAgent()
    old_ppo_path = os.path.join(CURRENT_DIR, "models", "ppo_meta_controller.pt")
    if os.path.exists(old_ppo_path):
        old_ppo_agent.load(old_ppo_path)

    policies = {
        "Greedy_1Step_Lookahead": make_fixed_h_policy(1),
        "Fixed_Lookahead_Depth_2": make_fixed_h_policy(2),
        "Fixed_Lookahead_Depth_4": make_fixed_h_policy(4),
        "Linear_Trained_PPO": make_ppo_policy(old_ppo_agent, scale_invariant=True),
        "Nonlinear_Trained_PPO": make_ppo_policy(ppo_agent, scale_invariant=True)
    }

    print("\n" + "=" * 115)
    print(f"{'Policy Name':30s} | {'Goal':5s} | {'Steps':5s} | {'Expansions':10s} | {'Mean Regret':11s} | {'Total Time':10s} | {'Latency/Step':12s}")
    print("=" * 115)

    for pol_name, pol_fn in policies.items():
        curr_node = test_graph.start
        curr_w = unseen_drift.reset()
        prev_w = curr_w.copy()
        w_last_deep = curr_w.copy()
        step = 0
        max_steps = 180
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
                'world_model': ensemble_wm,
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
                world_model=ensemble_wm,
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

        h_summary = f"(H4: {action_profile.count(4)}, H2: {action_profile.count(2)}, H1: {action_profile.count(1)}, H0: {action_profile.count(0)})"
        print(f"{pol_name:30s} | {str(success):5s} | {step:5d} | {total_expansions:10,d} | "
              f"{mean_regret:11.4f} | {ep_duration:9.2f}s | {latency_per_step:10.2f} ms")
        if pol_name == "Nonlinear_Trained_PPO":
            print(f"  --> Depth Choice Breakdown: {h_summary}")

    print("=" * 115)
    total_time = time.time() - t_start
    print(f"\nExecution completed in {total_time:.2f} seconds.")


if __name__ == "__main__":
    main()
