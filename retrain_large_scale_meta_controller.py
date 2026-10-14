#!/usr/bin/env python3
"""
Retrain Double DQN Meta-Controller on Large Graphs (5,000+ Nodes).
Trains the meta-controller across 72x72 grids (5,184 nodes) to learn scale-aware depth control,
saves the checkpoint to models/dqn_meta_controller.pt, and evaluates on a held-out 5k+ graph.
"""

import os
import sys
import time
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, COST_DIM
from WORLD_MODEL_INTEGRATION.env.drift_generators import (
    RandomWalkDrift,
    SuddenJumpDrift,
    BatteryDrivenDrift,
    PeriodicOscillationDrift
)
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import (
    load_saved_world_model,
    DQN_CHECKPOINT_PATH
)
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.rl.meta_controller_env import MetaControllerEnv, ACTION_MENU
from WORLD_MODEL_INTEGRATION.rl.dqn_meta_controller import DoubleDQNAgent
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import (
    make_fixed_h_policy,
    make_iterative_deepening_policy,
    make_dqn_policy
)


def main():
    print("=" * 80)
    print("RETRAINING RL META-CONTROLLER ON LARGE-SCALE GRAPHS (5,184 NODES)")
    print("=" * 80)
    start_time = time.time()

    H, W = 72, 72
    num_nodes = H * W
    print(f"\n[Stage 1] Initializing Large Training & Held-Out Graphs ({H}x{W} = {num_nodes:,} nodes)...")
    train_graphs = [
        GridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=101),
        GridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=102)
    ]
    test_graph = GridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=201)

    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()

    print("  Precomputing Model-Based Dijkstra cost-to-go for training graphs...")
    for g in train_graphs:
        critic.precompute(g, world_model)
    critic.precompute(test_graph, world_model)
    print("  Precomputation complete!")

    # Setup Environment
    drift_gens = [
        RandomWalkDrift(seed=301),
        BatteryDrivenDrift(seed=302),
        SuddenJumpDrift(seed=303, jump_prob=0.25)
    ]

    env = MetaControllerEnv(
        graphs=train_graphs,
        drift_generators=drift_gens,
        world_model=world_model,
        critic=critic,
        compute_penalty_lambda=0.03,
        ref_expansions=150.0,
        max_steps_per_episode=160
    )

    # Initialize Fresh Agent for Large Graphs
    agent = DoubleDQNAgent(lr=1e-3, gamma=0.95, buffer_capacity=15000)

    print("\n[Stage 2] Training Double DQN Meta-Controller for 50 Episodes on 5k+ Maps...")
    t0_train = time.time()
    num_episodes = 50
    epsilon = 0.6
    episode_rewards = []
    episode_expansions = []

    for ep in range(num_episodes):
        state = env.reset()
        done = False
        ep_rew = 0.0
        ep_exp = 0
        step_count = 0

        while not done:
            action = agent.select_action(state, epsilon=epsilon)
            next_state, reward, done, info = env.step(action)
            agent.replay_buffer.push(state, action, reward, next_state, done)
            agent.update(batch_size=64)
            state = next_state
            ep_rew += reward
            ep_exp += info['expansions']
            step_count += 1

        agent.update_target(tau=0.08)
        epsilon = max(0.05, epsilon * 0.93)
        episode_rewards.append(ep_rew)
        episode_expansions.append(ep_exp)

        if (ep + 1) % 10 == 0 or ep == num_episodes - 1:
            print(f"  Episode {ep+1:2d}/{num_episodes} | Steps: {step_count:3d} | "
                  f"Expansions: {ep_exp:5d} | Total Reward: {ep_rew:6.2f} | Epsilon: {epsilon:.3f}")

    train_time = time.time() - t0_train
    print(f"\n  Training completed in {train_time:.2f}s.")

    # Save newly retrained agent
    agent.save(DQN_CHECKPOINT_PATH)
    print(f"  [SAVED] Retrained Meta-Controller saved to: {DQN_CHECKPOINT_PATH}")

    # -------------------------------------------------------------
    # STAGE 3: EVALUATION ON HELD-OUT 5K+ GRAPH WITH UNSEEN DRIFT
    # -------------------------------------------------------------
    print(f"\n[Stage 3] Evaluating Retrained Policy on Held-Out 5,184-Node Graph (Seed 201)...")
    oracle = TrueCostOracle(test_graph)
    unseen_drift = PeriodicOscillationDrift(period=16, seed=999)
    planner = TruncatedMOASearch()

    policies_to_compare = {
        "Greedy_1Step_Lookahead": make_fixed_h_policy(1),
        "Fixed_Lookahead_Depth_2": make_fixed_h_policy(2),
        "Fixed_Lookahead_Depth_4": make_fixed_h_policy(4),
        "Fixed_Lookahead_Depth_8": make_fixed_h_policy(8),
        "Iterative_Deepening": make_iterative_deepening_policy(),
        "Retrained_RL_MetaController": make_dqn_policy(agent)
    }

    eval_results = {}
    print("\n--- Benchmark on Held-Out 5,184-Node Graph under Unseen Periodic Drift ---")

    for pol_name, pol_fn in policies_to_compare.items():
        curr_node = test_graph.start
        curr_w = unseen_drift.reset()
        prev_w = curr_w.copy()
        w_last_deep = curr_w.copy()
        step = 0
        max_steps = 180
        total_regret = 0.0
        total_expansions = 0
        path = [curr_node]
        t0_ep = time.perf_counter()

        last_expansions = 0
        steps_since_deep = 0
        cached_plans = []
        action_switches = 0
        last_action = None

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
            if H >= 4:
                w_last_deep = curr_w.copy()
                steps_since_deep = 0
            else:
                steps_since_deep += 1

            plans, exp = planner.search(test_graph, curr_node, H=H, world_model=world_model, critic=critic, epsilon=eps)
            total_expansions += exp
            last_expansions = exp
            cached_plans = plans

            bp, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
            act = bp['first_action'] if bp else 0

            if last_action is not None and act != last_action:
                action_switches += 1
            last_action = act

            reg, _, _ = oracle.get_action_regret(curr_node, act, curr_w)
            total_regret += reg

            next_node, true_cost = test_graph.get_step_cost(curr_node, act)
            curr_node = next_node
            path.append(curr_node)
            step += 1

            prev_w = curr_w.copy()
            curr_w = unseen_drift.step(energy_spent=float(true_cost[1]))

        ep_time_s = time.perf_counter() - t0_ep
        eval_results[pol_name] = {
            'goal_reached': (curr_node == test_graph.goal),
            'steps': step,
            'expansions': total_expansions,
            'total_regret': total_regret,
            'mean_regret': total_regret / max(1, step),
            'action_switches': action_switches,
            'runtime_s': ep_time_s,
            'ms_per_step': (ep_time_s / max(1, step)) * 1000.0
        }

        print(f"[{pol_name:28s}] Goal: {str(curr_node == test_graph.goal):5s} | "
              f"Steps: {step:3d} | Expansions: {total_expansions:5d} | "
              f"Regret: {total_regret:6.4f} | Time: {ep_time_s:5.2f}s ({eval_results[pol_name]['ms_per_step']:.2f} ms/step)")

    print("\n" + "=" * 80)
    print(f"RETRAINING AND EVALUATION COMPLETE IN {time.time() - start_time:.2f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
